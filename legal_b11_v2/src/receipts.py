"""Use content digests, code and committed upstream products as the skip condition."""
from pathlib import Path
import hashlib,json,os
from pack import W,digest
STAGES={
 'audit':(['audit.py'],[],['manifests/test1.weights.json','manifests/test2.weights.json','manifests/test3.weights.json']),
 'fetch':(['fetch.py','fetch_encoder.py','fetch_cail_official.py','reconcile_cail.py','provenance.py'],[],['manifests/bge-m3.revision','manifests/cail_official_comparison.json','raw/LawBench/release.zip','raw/cmmlu/cmmlu.zip','raw/summary/cail2020_sfzy_big.zip','raw/cases/DATA-MANIFEST.json','raw/bge-m3/pytorch_model.bin']),
 'normalize':(['laws.py','cail.py','word_import.py','word_history.py','alias_map.py','other_sources.py'],['manifests/cail_official_comparison.json'],['processed/cail.jsonl','processed/laws_train.jsonl','processed/laws_dev.jsonl','processed/laws_test.jsonl','processed/laws_index.jsonl','processed/cases_unsplit.jsonl','processed/other_unsplit.jsonl','processed/word_index_supplement.jsonl','processed/word_historical_supplement.jsonl','configs/legal_aliases.json']),
 'split':(['unify.py','laws.py','cail.py','benchmarks.py'],['processed/cail.jsonl','processed/cases_unsplit.jsonl','processed/other_unsplit.jsonl','raw/LawBench/release.zip','raw/cmmlu/cmmlu.zip'],['splits/source_groups.jsonl','splits/benchmark_test_inputs.jsonl','splits/benchmark_test_gold.jsonl','splits/stard_development.jsonl','manifests/groups.json']),
 'prepare':(['rag_manifest.py','prepare.py','abstention.py','pack.py','encode_sft.py','candidates.py','dev_preferences.py'],['splits/source_groups.jsonl','splits/benchmark_test_inputs.jsonl','splits/benchmark_test_gold.jsonl','processed/laws_train.jsonl','processed/laws_dev.jsonl','processed/laws_test.jsonl'],['manifests/freeze.json','manifests/preference_freeze.json','splits/preference_dev.jsonl','manifests/rag_freeze.json','splits/rag_laws.jsonl']),
}
def files(stage,scale):
    code,inputs,outputs=STAGES[stage];ins=[W/'configs/main.yaml',*[W/'src'/p for p in code],*[W/p for p in inputs]]
    outs=[W/p for p in outputs]
    if stage=='audit':
        for s in ['test1','test2','test3']:ins.extend((W.parent/s/'models').glob('Qwen*/*'));ins.append(W.parent/s/'configs/model.json')
    if stage=='fetch':
        for folder in ['cail','fuzi','cases/workspace/cases','cail_official']:
            outs.extend(p for p in (W/'raw'/folder).rglob('*') if p.is_file() and not p.name.startswith('first_stage_train') and p.suffix!='.part')
    if stage=='normalize':
        ins.extend((W.parent/'data').glob('*'));ins.extend((W.parent/'test1/data/disc_law_sft').glob('*.jsonl'));ins.extend((W.parent/'test1/data/chinese_law_and_regulations/data').glob('*.parquet'))
        for folder in ['cail','fuzi','summary','cases']:ins.extend(p for p in (W/'raw'/folder).rglob('*') if p.is_file())
        ins.extend((W.parent/'test1/data/official_laws').rglob('*.docx'))
    if stage=='prepare':
        ins.extend((W.parent/scale/'models').glob('Qwen*/tokenizer*'))
        outs.extend((W/'processed'/scale).glob('*_freeze.json'));outs.extend((W/'processed'/scale).glob('*.npy'))
        outs.extend((W/'processed'/scale).glob('*.jsonl'))
        for manifest in ['freeze','preference_freeze']:
            path=W/f'manifests/{manifest}.json'
            if path.exists():outs.extend(W/'splits'/n for n in json.loads(path.read_text())['files'])
    return sorted(set(ins)),sorted(set(outs))
def snapshot(stage,scale):
    ins,outs=files(stage,scale)
    def summarize(pool):
        h=hashlib.sha256()
        for p in pool:
            if not p.is_file():return None
            h.update(os.fsencode(str(p)));h.update(digest(p).encode())
        return h.hexdigest()
    return dict(stage=stage,scale=scale,input_sha256=summarize(ins),output_sha256=summarize(outs),outputs=len(outs))
def receipt(stage,scale):return W/f'manifests/steps/{stage}-{scale}/complete.json'
def valid(stage,scale):
    p=receipt(stage,scale)
    return p.exists() and json.loads(p.read_text())==snapshot(stage,scale)
def commit(stage,scale):
    value=snapshot(stage,scale);assert value['input_sha256'] and value['output_sha256']
    p=receipt(stage,scale);p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.part');tmp.write_text(json.dumps(value,indent=2));tmp.replace(p)
