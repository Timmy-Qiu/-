from fetch import W,download
import json,requests
repo='BAAI/bge-m3';rev='5617a9f61b028005a4858fdac845db406aefb181'
r=requests.get(f'https://huggingface.co/api/models/{repo}/tree/{rev}',timeout=30);r.raise_for_status();items=r.json()
names={i['path'] for i in items};weights='model.safetensors' if 'model.safetensors' in names else 'pytorch_model.bin'
keep={weights,'config.json','tokenizer_config.json','sentencepiece.bpe.model','tokenizer.json','special_tokens_map.json','README.md'}
for i in items:
    if i['path'] in keep:
        download(f'https://huggingface.co/{repo}/resolve/{rev}/'+i['path'],W/'raw/bge-m3'/i['path'],i.get('lfs',{}).get('oid'))
(W/'manifests/bge-m3.revision').write_text(rev)
