import collections,csv,datetime,html,json,os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from laws import W
def main():
    now=datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds')
    font='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    font_manager.fontManager.addfont(font);plt.rcParams.update({'font.family':['DejaVu Sans',font_manager.FontProperties(fname=font).get_name()],'axes.unicode_minus':False,'svg.fonttype':'path'})
    laws=json.loads((W/'manifests/laws_split.json').read_text());cail=json.loads((W/'manifests/cail_split.json').read_text())
    table=[['法规',laws['input'],laws['counts']['train'],laws['counts']['dev'],laws['counts']['test']],['CAIL 镜像',sum(cail[k] for k in ('input_train','input_valid','input_test')),sum(v for k,v in cail.items() if k.startswith('train_')),cail['dev_eval'],cail['test_eval']]]
    fields=['来源','原始记录','训练','验证','测试']
    with (W/'results/01_source_counts.csv').open('w') as f:
        wr=csv.writer(f);wr.writerow(fields);wr.writerows(table)
    fig,ax=plt.subplots(figsize=(8,4.3));left=[0,0]
    for j,color in zip(range(2,5),['#27686b','#e2a451','#9d5361']):
        v=[r[j] for r in table];ax.barh([r[0] for r in table],v,left=left,label=fields[j],color=color);left=[a+b for a,b in zip(left,v)]
    ax.set_xlabel('记录数（条）');ax.set_title('法规与 CAIL 去重后的源内划分');ax.legend();fig.tight_layout()
    for ext in ('png','svg','pdf'):fig.savefig(W/f'figures/01_source_counts.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    speed=json.loads((W/'benchmark/speed.json').read_text());run=speed['runs'][0]
    note=f"0.8B 在共享 RTX 6000D 上以长度 2048 完成 3 步 CPT 吞吐试验。两步预热 {run['warmup_seconds']:.1f} 秒，随后一个计时步 {run['tokens_per_second']:.0f} 输入 token/s，峰值分配 {run['peak_allocated_gib']:.2f} GiB。仅按这一步外推，500 万输入 token 计算约需 {5e6/run['tokens_per_second']/3600:.2f} GPU 小时，另计验证、保存、编译和共享干扰。"
    case_count=len(list((W/'raw/cases/workspace/cases').glob('*.md')))
    logs=[]
    for p in sorted((W/'checkpoints').glob('*/*/*/events.jsonl')):
        events=[json.loads(l) for l in p.open()];logs.append((str(p.parent.relative_to(W)),events[-1]['step'],(p.parent/'complete.json').exists()))
    txt='\n'.join(f'- {path}，最近一步 {step}，'+('已完成本阶段' if done else '运行中') for path,step,done in logs) or '正式训练尚无已登记更新。'
    body=f'# 中文法律模型实验进度\n\n更新时间 {now}。\n\n{note}\n\n法规源内训练、验证、测试为 21,984 / 224 / 220 篇，69 篇历史保留法规单列。CAIL 镜像验证集实测 17,131 条。源内去重后数据见底表，跨源排除会进一步改变可用量。\n\nSTARD 自建留出 150 题，LawBench 单选任务与非法律 CMMLU 各 300 题。测试标签独立保存。替代案例快照本地已有 {case_count:,} / 5,580 件。\n\n{txt}\n\n主要能力终点、RAG 增益、成本区间均待预登记盲测与评分。\n'
    (W/'STATUS.md').write_text(body);(W/'reports/progress_zh.md').write_text(body)
    cells=''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in table)
    (W/'reports/dashboard.html').write_text('<!doctype html><html lang=zh><meta charset=utf-8><title>中文法律模型实验进度</title><style>body{max-width:920px;margin:3em auto;font:17px sans-serif;color:#193738}td,th{padding:8px 20px;text-align:right}tr:nth-child(even){background:#edf4f1}</style><h1>中文法律模型实验进度</h1><p>'+html.escape(now)+'</p><p>'+html.escape(note)+'</p><table><tr>'+''.join('<th>'+s+'</th>' for s in fields)+'</tr>'+cells+'</table><p>表中为跨源排除前的源内记录数。</p>'+ (W/'figures/01_source_counts.svg').read_text().split('<svg',1)[0][:0]+'<figure><svg'+(W/'figures/01_source_counts.svg').read_text().split('<svg',1)[1]+'</figure></html>')
if __name__=='__main__':main()
