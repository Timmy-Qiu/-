"""Generate answer files from independent input manifests and cached query-only evidence."""
import argparse,hashlib,json,os,sqlite3,time
from pathlib import Path
import torch
from transformers import AutoTokenizer,BitsAndBytesConfig,Qwen3_5ForConditionalGeneration,LogitsProcessor,LogitsProcessorList
from peft import PeftModel
from prepare import SYS
from pack import W,digest
from retrieve import search
from cail import redact
from laws import sha
class FirstToken(LogitsProcessor):
    def __init__(self):self.t=None
    def __call__(self,ids,scores):
        if self.t is None:torch.cuda.synchronize();self.t=time.perf_counter()
        return scores
def run():
    a=argparse.ArgumentParser();a.add_argument('--scale',required=True);a.add_argument('--parent',default='base');a.add_argument('--split',choices=['dev','test'],default='dev');a.add_argument('--conditions',default='closed,laws');a.add_argument('--selected-retriever',action='store_true');a.add_argument('--limit',type=int,default=0);a.add_argument('--locked',action='store_true');a.add_argument('--stage',default='base');args=a.parse_args()
    if args.split=='test':
        assert args.locked; lock=json.loads((W/'configs/final_lock.json').read_text());path=W/'splits/locked_test_inputs.jsonl'
        assert digest(path)==lock['input_hash'] and args.limit==0
        assert [args.scale,args.stage,args.conditions] in lock['combinations']
        rows=[json.loads(l) for l in path.open()]
    else:
        path=W/'splits/stard_development.jsonl';rows=[json.loads(l) for l in path.open() if json.loads(l)['split']=='dev']
        rows=[dict(id=r['id'],question=r['question'],task='citation',group_id=r['group_id'],source='stard') for r in rows]
    if args.limit:rows=rows[:args.limit]
    base=next((W.parent/args.scale/'models').glob('Qwen*'));tok=AutoTokenizer.from_pretrained(base,local_files_only=True);tok.padding_side='left'
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    m=Qwen3_5ForConditionalGeneration.from_pretrained(base,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    if args.parent!='base':m=PeftModel.from_pretrained(m,args.parent,is_trainable=False)
    m.eval();model_hash=digest(W/f'manifests/{args.scale}.weights.json') if args.parent=='base' else digest(Path(args.parent)/'adapter_model.safetensors')
    selection=None
    if args.split=='test':
        assert lock['model_hashes'][args.scale+'/'+args.stage]==model_hash
        assert lock['code']['generate.py']==digest(Path(__file__))
        selection=json.loads((W/'results/retriever_selection.json').read_text())
        assert lock['retriever_selection_hash']==digest(W/'results/retriever_selection.json')
    if args.split=='dev' and args.selected_retriever:
        selection=json.loads((W/'results/retriever_selection.json').read_text())
    with torch.inference_mode():
        x=tok('法律条文',return_tensors='pt').to('cuda');m.generate(**x,max_new_tokens=1,do_sample=False)
    for cond in args.conditions.split(','):
        db=None;index_hash='closed';index_meta='bm25_word' if cond=='laws' else 'bm25_cases'
        if cond!='closed':
            if selection:index_meta='bm25_archive' if cond=='laws' else 'bm25_all_cases'
            index_hash=json.loads((W/f'manifests/{index_meta}.json').read_text())['index_sha256']
            file='laws_word_bm25.sqlite' if cond=='laws' else 'laws_cases_bm25.sqlite'
            if selection:file='laws_all_bm25.sqlite' if cond=='laws' else 'laws_all_cases_bm25.sqlite'
            db=sqlite3.connect(f'file:{W}/indexes/{file}?mode=ro',uri=True)
        run_id=sha(json.dumps([digest(path),[r['id'] for r in rows],model_hash,index_hash,digest(Path(__file__)),SYS,args.split,args.stage,selection]))
        out=W/'results'/args.split/args.scale/args.stage/cond/run_id[:16];out.mkdir(parents=True,exist_ok=True)
        from prediction_resume import verified_ids
        fp=out/'predictions.jsonl';done=verified_ids(fp,{r['id'] for r in rows},model_hash)
        for r in rows:
            if r['id'] in done:continue
            question=r['question'];task=r['task'];maximum=768 if task in ('cases','summary') else 256 if task=='cail' else 96
            evidence=[];latency=0.
            if db and selection:
                corpus='laws' if cond=='laws' else 'laws_cases'
                key=Path(selection['cache'][corpus])/(sha(question)+'.json')
                saved=json.loads(key.read_text())
                evidence=saved['hits'][selection['method']][:selection['k']]
                latency=saved['seconds'][selection['method']]
            elif db:
                cache=W/'cache/retrieval'/index_hash[:16];cache.mkdir(exist_ok=True,parents=True)
                key=cache/(sha('bm25-k3/v1/'+question)+'.json')
                if key.exists():h=json.loads(key.read_text())
                else:
                    t=time.perf_counter();hits=search(db,question,3);h=dict(hits=hits,seconds=time.perf_counter()-t)
                    tmp=key.with_suffix(f'.{os.getpid()}.part');tmp.write_text(json.dumps(h,ensure_ascii=False));tmp.replace(key)
                evidence=h['hits'];latency=h['seconds']
            if r['source']=='stard':question+='\n请只输出最相关的一个引用，格式为《法名》第X条。'
            if r['source']=='CMMLU':question+='\n只输出正确选项字母。'
            def render(question_text,block):
                q=(('资料：\n'+block+'\n\n') if block else '')+'问题：'+question_text
                return tok.apply_chat_template([dict(role='system',content=SYS),dict(role='user',content=q)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            cap=4096-maximum
            # Respect prompt first; long documents are explicitly flagged.
            qids=tok.encode(question,add_special_tokens=False)
            truncated=False
            if len(tok.encode(render(question,'')))>cap:
                qlimit=cap-128;half=qlimit//2
                question=tok.decode(qids[:half])+'\n[中段省略]\n'+tok.decode(qids[-half:]);truncated=True
            block='';visible=[]
            for hit in evidence:
                addition=hit['name']+'\n'+hit['body'];proposed=(block+'\n'+addition).strip()
                if len(tok.encode(render(question,proposed)))>cap:
                    room=cap-len(tok.encode(render(question,block)))-12
                    if room>=20:
                        block=(block+'\n'+tok.decode(tok.encode(addition,add_special_tokens=False)[:room])).strip();visible.append(hit['chunk_id'])
                    break
                block=proposed;visible.append(hit['chunk_id'])
            x=tok(render(question,block),return_tensors='pt',add_special_tokens=False).to('cuda');assert x.input_ids.shape[1]<=cap
            timer=FirstToken();torch.cuda.synchronize();t=time.perf_counter()
            with torch.inference_mode():
                y=m.generate(**x,do_sample=False,max_new_tokens=maximum,logits_processor=LogitsProcessorList([timer]),pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize();seconds=time.perf_counter()-t;new=y[0,x.input_ids.shape[1]:]
            pred=redact(tok.decode(new,skip_special_tokens=True)).strip()
            obj=dict(id=r['id'],group_id=r['group_id'],task=task,source=r['source'],stage=args.stage,scale=args.scale,condition=cond,prediction=pred,model_hash=model_hash,index_hash=index_hash,visible_evidence=visible,retrieval_seconds=latency,generation_seconds=seconds,first_token_seconds=timer.t-t,input_tokens=x.input_ids.shape[1],output_tokens=len(new),question_truncated=truncated,failure_code=None)
            with fp.open('a') as f:f.write(json.dumps(obj,ensure_ascii=False)+'\n')
        assert len({json.loads(l)['id'] for l in fp.open()})==len(rows)
        tmp=out/'complete.part';tmp.write_text(json.dumps(dict(n=len(rows),sha256=digest(fp),run_id=run_id)));tmp.replace(out/'complete.json')
if __name__=='__main__':run()
