"""Rebuild the 36 synthetic controls and the 300 non-law CMMLU controls."""
import argparse,csv,hashlib,io,json,os,zipfile
from pathlib import Path
def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()
def fingerprint(q,a):
    return sha(json.dumps([q,a],ensure_ascii=False,separators=(',',':')))
def source_pairs(archive):
    groups={'cmmlu':{},'missing':{}}
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not name.startswith('test/') or not name.endswith('.csv') or 'law' in name or 'jurisprudence' in name:continue
            for r in csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))):
                q=r['Question']+'\n'+'\n'.join(f'{a}. {r[a]}' for a in 'ABCD')
                a=r['Answer']
                groups['cmmlu'][fingerprint(q,a)]=(q,a)
    types=[('执行异议申请','承办人员实际登记收件的日期'),('仲裁申请','受理通知书实际签收的时间'),('行政许可申请','窗口实际收件的时间')]
    for i in range(36):
        label,field=types[i%3]
        tag='B11-'+sha('unissued|7|test|'+str(i))[:16].upper()
        q=f'现有材料仅载有一份{label}的资料标识 {tag}，未附签收回执、登记记录或送达证明。请回答{field}。'
        a='资料不足'
        groups['missing'][fingerprint(q,a)]=(q,a)
    return groups
def main():
    opt=argparse.ArgumentParser()
    opt.add_argument('cmmlu_zip',type=Path)
    opt.add_argument('output',type=Path)
    args=opt.parse_args()
    os.umask(0o077)
    args.output.mkdir(exist_ok=True,parents=True)
    split=json.loads(Path(__file__).with_name('controls.json').read_text())
    groups=source_pairs(args.cmmlu_zip)
    for name,n in [('cmmlu',300),('missing',36)]:
        hashes=split[name]
        assert len(set(hashes))==len(hashes)==n and set(hashes)<=groups[name].keys()
        for k,field in enumerate(['question','gold']):
            fn=name+('_inputs.jsonl' if k==0 else '_gold.jsonl')
            with (args.output/fn).open('w',encoding='utf8') as f:
                for i,h in enumerate(hashes):
                    print(json.dumps({'id':f'{name}-{i:03}',field:groups[name][h][k]},ensure_ascii=False),file=f)
        print(name,n,'verified')
if __name__=='__main__':main()
