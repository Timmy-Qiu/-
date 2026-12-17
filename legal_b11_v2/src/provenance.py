from pathlib import Path
import collections,hashlib,json,os,zipfile
from pack import W,digest
import pyarrow.parquet as pq
def main():
    src=[
        ('cail','b215fb785407b96bee3a1d157e5ea5ea659f0d72','官方项目公开研究数据，要求引用论文；镜像未声明单独许可','https://huggingface.co/datasets/polinaeterna/cail2018','案情、结构化标签'),
        ('cail_official','EF3EB1C9600502E5D115540CAADC69B8-9615','官方项目公开研究数据，要求引用两篇论文','https://cail.oss-cn-qingdao.aliyuncs.com/CAIL2018_ALL_DATA.zip','核对官方划分、案情和标签'),
        ('fuzi','3dd37a51cefd84a9ce4bef89282e36ba6161d9fe','Apache-2.0；按子来源核验','https://huggingface.co/datasets/SDUIRLab/fuzi-mingcha-v1_0-data','法律指令；缺乏可靠正负标签的检索子集仅留档'),
        ('summary','zenodo-11057826-v1','CC BY 4.0','https://zenodo.org/records/11057826','司法摘要有监督 train'),
        ('LawBench','e30981bb3ff54c41571f222e0b23e92d27375388','依仓库及子来源条款，本地只评测','https://github.com/open-compass/LawBench','评测专用'),
        ('cmmlu','efcc940752ea4a1ea94d2727f11f83858d64fc8e','作者 README 正文 CC BY-NC-SA 4.0','https://huggingface.co/datasets/haonan-li/cmmlu','非法律通用能力评测'),
        ('cases','e625d80181a8fa006e8c474aa57ef1e24a572dc4','保留源使用范围标记，仅本地研究','https://huggingface.co/datasets/wgqq/legalagent-corpus-snapshot','替代 5580 件快照；主案例组内划分'),
        ('word','用户本地导出 2026-12-10','公开法源补充，本地研究','https://flk.npc.gov.cn/','法规索引与历史查表')]
    rows=[r for l in (W/'manifests/sources.jsonl').open() if (r:=json.loads(l)).get('path','').startswith(str(W.parent/'test1/data')) and r.get('source') not in ('STARD','word_history')]
    for source,rev,lic,url,use in src:
        root=W/'raw'/source
        files=sorted(root.glob('*')) if source=='cases' else sorted(root.rglob('*'))
        if source=='word':files=sorted((W.parent/'data').iterdir())
        for p in files:
            if not p.is_file() or p.name.endswith('.part'):continue
            n=None
            if p.suffix=='.parquet':n=pq.ParquetFile(p).metadata.num_rows
            elif p.suffix=='.jsonl' or source=='cail_official' and p.suffix=='.json':
                with p.open('rb') as f:n=sum(1 for _ in f)
            elif source=='summary' and p.suffix=='.zip':
                with zipfile.ZipFile(p) as z:n=sum(1 for _ in z.open('train.json'))
            elif p.name=='DATA-MANIFEST.json':n=sum(i['corpus']=='cases' for i in json.loads(p.read_text())['files'])
            rows.append(dict(source=source,path=str(p),revision=rev,license=lic,url=url,purpose=use,sha256=digest(p),bytes=p.stat().st_size,raw_records=n))
    folder=W.parent/'test1/data/official_laws/2026-12-09/npc'
    for p in sorted(folder.rglob('*.docx')):
        rows.append(dict(source='word_history',path=str(p),revision='NPC 2026-12-09 local snapshot',purpose='旧法规版本交叉核验；新增且无正文冲突者补入索引',url='https://flk.npc.gov.cn/',license='公开法源补充，本地研究',sha256=digest(p),bytes=p.stat().st_size,raw_records=1))
    p=W.parent/'test1/data/stard/release.zip'
    rows.append(dict(source='STARD',path=str(p),revision='1b9b61fbc21e634f57d1215b03dc2ca46c3cae76',url='https://github.com/oneal2000/STARD',license='MIT',purpose='引用检索、经历史排除后的自建留出',sha256=digest(p),bytes=p.stat().st_size))
    target=W/'manifests/sources.jsonl';temp=target.with_suffix('.part');temp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));temp.replace(target)
if __name__=='__main__':main()
