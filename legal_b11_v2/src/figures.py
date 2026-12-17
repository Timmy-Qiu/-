"""Render empirical tables, publication plots and a self-contained filterable dashboard."""
from training_paths import training_files, stage_name
import base64,collections,csv,html,io,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from laws import W
def main():
    font='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf';font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':['DejaVu Sans',font_manager.FontProperties(fname=font).get_name()],'axes.unicode_minus':False,'svg.fonttype':'path'})
    figs=[];table=[]
    def save(fig,name,rows):
        fig.tight_layout()
        for fmt in ['png','svg','pdf']:fig.savefig(W/f'figures/{name}.{fmt}',dpi=300,bbox_inches='tight')
        plt.close(fig);figs.append(name)
        if rows:
            with (W/f'results/{name}.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    if (W/'figures/01_source_counts.svg').exists():figs.append('01_source_counts')
    counts_path=W/'results/data_counts.csv'
    if counts_path.exists():
        raw=list(csv.DictReader(counts_path.open()))
        totals=collections.defaultdict(lambda:collections.Counter())
        tokens=collections.Counter()
        for r in raw:
            totals[r['source']][r['split']]+=int(r['records']);tokens[r['source']]+=int(r['input_tokens'])
        names=sorted(totals,key=lambda k:sum(totals[k].values()));fig,grid=plt.subplots(2,2,figsize=(13,9));axes=grid.ravel()
        left=np.zeros(len(names))
        for split,color in [('train','#256b6f'),('dev','#da9e45'),('test','#a65160'),('index','#709e77')]:
            v=np.array([totals[k][split] for k in names]);axes[0].barh(names,v,left=left,label=split,color=color);left+=v
        axes[0].set(xlabel='组内保留记录数（条）',title='各来源与划分');axes[0].legend(fontsize=8)
        axes[1].barh(names,[tokens[k]/1e6 for k in names],color='#52768e');axes[1].set(xlabel='输入 token（百万）',title='同一 0.8B tokenizer 的正文计数')
        breakdown=W/'results/sft_token_breakdown.csv'
        if not breakdown.is_file():
            from token_breakdown import main as count_targets
            count_targets()
        supervised=sorted(csv.DictReader(breakdown.open()),key=lambda r:int(r['targets']))
        bars=axes[2].barh([r['source'] for r in supervised],[int(r['targets'])/1e6 for r in supervised],color='#57774b')
        axes[2].bar_label(bars,fmt='%.3f',padding=3,fontsize=8);axes[2].margins(x=.18)
        axes[2].set(xlabel='有效监督 token（百万）',title='混合 SFT 实际答案及结束符')
        laws=json.loads((W/'manifests/laws_split.json').read_text())
        cail=json.loads((W/'manifests/cail_split.json').read_text())
        drops=json.loads((W/'manifests/groups.json').read_text())['exclusions']
        removed={'法规正文重复':laws['duplicates'],'CAIL 完全重复':sum(v for k,v in cail.items() if k.startswith('exact_removed_')),
                 'CAIL 近重复':cail['near_removed'],'归组时保护留出题':drops['removed_protected'],'归组时移除关联记录':drops['removed_related']}
        bars=axes[3].barh(list(removed),list(removed.values()),color='#836961')
        axes[3].bar_label(bars,padding=3,fontsize=8);axes[3].margins(x=.19)
        axes[3].set(xlabel='移除记录数（条）',title='按处理步骤记录的过滤损耗')
        source_rows=[dict(panel='划分与输入',source=r['source'],split=r['split'],task=r['task'],records=r['records'],input_tokens=r['input_tokens'],effective_targets='') for r in raw]
        source_rows.extend(dict(panel='有效监督',source=r['source'],split='train',task='SFT',records=r['accepted'],input_tokens='',effective_targets=r['targets']) for r in supervised)
        source_rows.extend(dict(panel='过滤损耗',source='',split='',task=k,records=v,input_tokens='',effective_targets='') for k,v in removed.items())
        save(fig,'01_all_sources',source_rows)
    curves=[]
    for f in training_files('events.jsonl'):
        parent=json.loads((f.parent/'parent.json').read_text())
        scale,stage=parent['scale'],stage_name(parent)
        finished=(f.parent/'complete.json').is_file()
        for line in f.read_text().splitlines(keepends=True):
            if not line.endswith('\n'):continue
            r=json.loads(line)
            for metric in ('train_nll','dev_nll','margin','reward','kl'):
                if metric in r:
                    curves.append(dict(scale=scale,stage=stage,seed=parent['seed'],recipe=parent.get('recipe',''),
                                       run=f.parent.name,completed=finished,step=r['step'],metric=metric,value=r[metric]))
    if curves:
        labels={'train_nll':'训练 NLL（最近 20 步均值）','dev_nll':'开发集 NLL','margin':'DPO 偏好 margin','reward':'GRPO 平均奖励','kl':'GRPO 平均 KL'}
        sizes={'test1':'27B','test2':'0.8B','test3':'4B'}
        scales=sorted({r['scale'] for r in curves},key=lambda scale:float(sizes[scale][:-1]))
        metrics=[m for m in labels if any(r['metric']==m for r in curves)]
        fig,axes=plt.subplots(len(metrics),len(scales),figsize=(7*len(scales),3.7*len(metrics)),squeeze=False)
        groups=collections.defaultdict(list)
        for r in curves:groups[r['metric'],r['scale'],r['stage'],r['recipe'],r['seed'],r['run']].append(r)
        for i,metric in enumerate(metrics):
            for j,scale in enumerate(scales):
                ax=axes[i,j]
                for (m,k,stage,recipe,seed,run),data in sorted(groups.items()):
                    if (m,k)!=(metric,scale):continue
                    steps=[r['step'] for r in data];values=[r['value'] for r in data]
                    if metric=='train_nll':
                        prefix=np.r_[0,np.cumsum(values)];end=np.arange(1,len(prefix));start=np.maximum(0,end-20)
                        values=(prefix[end]-prefix[start])/(end-start)
                    name=recipe if stage=='disc_sft' or recipe in ('mix500','mix2k') else stage
                    finished=data[0]['completed']
                    suffix='' if finished else '（未完成）'
                    ax.plot(steps,values,label=f'{name} · s{seed}{suffix}',lw=1.25,ls='-' if finished else '--',marker='.' if metric=='dev_nll' or len(data)<4 else None)
                ax.set(title=f'{sizes[scale]} · {labels[metric]}',xlabel='优化器步',ylabel=labels[metric].split('（')[0])
                if ax.lines:ax.legend(fontsize=8,ncol=2)
                else:ax.text(.5,.5,'尚无训练记录',ha='center',transform=ax.transAxes)
        save(fig,'02_training',curves)
    dev=W/'results/dev_pilot_summary.json'
    if dev.exists():
        data=json.loads(dev.read_text());n=data['n'];c=data['conditions'];labels=['闭卷','法规开卷'];v=[c[s]['hits']/n for s in ('closed','laws')]
        fig,ax=plt.subplots(figsize=(6,3.8));bars=ax.bar(labels,v,color=['#476577','#218173']);ax.set(ylim=(0,1),ylabel='严格引用命中率',title=f'0.8B 基座 · 同题开发检查（n={n}）')
        ax.bar_label(bars,labels=[f'{c[s]["hits"]}/{n}' for s in ['closed','laws']],padding=3)
        rows=[dict(scale='0.8B',stage='base',task='STARD 开发检查',condition=s,metric='Hit@1',value=c[s]['hits']/n,n=n) for s in ['closed','laws']]
        save(fig,'03_dev_conditions',rows);table+=rows
        fig,ax=plt.subplots(figsize=(6,2.6));ax.axvline(0,color='#999',lw=1);x=data['delta']*100
        ax.errorbar([x],[0],xerr=[[x-100*data['lo']],[100*data['hi']-x]],fmt='o',color='#218173',capsize=4);ax.set(yticks=[0],yticklabels=['法规开卷 − 闭卷'],xlabel='严格引用命中率变化（百分点）',title=f'同题配对差及 95% 区间 · 开发检查 n={n}')
        save(fig,'05_dev_paired',[dict(n=n,delta=data['delta'],lo=data['lo'],hi=data['hi'],replicates=10000)])
        fig,ax=plt.subplots(figsize=(6,3.6))
        for s,label in zip(['closed','laws'],labels):
            ax.scatter(c[s]['p95'],c[s]['hits']/n,s=65,label=label)
        ax.set(xlabel='端到端 P95（秒）',ylabel='严格引用命中率',ylim=(-.03,1),title=f'0.8B 开发检查的质量与时延（n={n}）');ax.legend()
        save(fig,'08_dev_latency',[dict(condition=s,n=n,p95=c[s]['p95'],hit1=c[s]['hits']/n) for s in c])
    if (W/'results/word_paired_dev.csv').exists():
        r=list(csv.DictReader((W/'results/word_paired_dev.csv').open()));r=[x for x in r if x['metric'].startswith('recall')]
        fig,ax=plt.subplots(figsize=(7,4));ks=[int(x['metric'].split('@')[1]) for x in r]
        for key,lab,fmt in [('before','原法规库','o-'),('after','加入 Word','x--')]:ax.plot(ks,[float(x[key]) for x in r],fmt,label=lab)
        ax.set(xticks=ks,xlabel='检索深度 k',ylabel='平均 Recall@k',title='BM25 法规检索 · 64 道开发题（两线重合）');ax.legend()
        save(fig,'04_word_recall',r)
        for v in r:
            for key in ['before','after']:table.append(dict(scale='检索器',stage='BM25',task='STARD 开发',condition=key,metric=v['metric'],value=float(v[key]),n=64))
    if (W/'results/dev_citation_audit.csv').exists():
        audit=list(csv.DictReader((W/'results/dev_citation_audit.csv').open()))
        counter=collections.Counter((r['scale'],r['condition'],r['failure']) for r in audit)
        labs=sorted({(r['scale'],r['condition']) for r in audit});cats=sorted({r['failure'] for r in audit})
        fig,ax=plt.subplots(figsize=(9,4));left=np.zeros(len(labs))
        for i,cat in enumerate(cats):
            values=np.array([counter[scale,c,cat] for scale,c in labs]);ax.barh(range(len(labs)),values,left=left,label=cat);left+=values
        ax.set(yticks=range(len(labs)),yticklabels=[k+' '+c for k,c in labs],xlabel='题数',title='引用与检索错误归因 · 每个条件 12 道开发题');ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2)
        save(fig,'06_dev_citation_errors',[dict(scale=k,condition=c,category=v,n=n) for (k,c,v),n in sorted(counter.items())])
    if (W/'results/pilot_scales.json').exists():
        points=json.loads((W/'results/pilot_scales.json').read_text())
        for point in points:
            if point['scale']=='test2':continue
            table.append(dict(scale={'test3':'4B','test1':'27B'}[point['scale']],stage='base',task='STARD 开发检查',condition=point['condition'],metric='Hit@1',value=point['hits']/point['n'],n=point['n']))
    if (W/'results/metrics.csv').exists() and (W/'results/paired_delta.csv').exists():
        actual=list(csv.DictReader((W/'results/metrics.csv').open()))
        vals={(r['scale'],r['stage'],r['condition'],r['task'],r['metric']):r for r in actual}
        main=[r for r in actual if (r['task'],r['metric']) in [('stard','strict_hit1'),('cases','citation_micro_f1')] and r['value']]
        if main:
            panels=sorted({(r['scale'],r['task']) for r in main});fig,axs=plt.subplots(len(panels),1,figsize=(11,2.9*len(panels)),squeeze=False)
            for ax,(scale,task) in zip(axs.ravel(),panels):
                data=[r for r in main if (r['scale'],r['task'])==(scale,task)];stages=list(dict.fromkeys(r['stage'] for r in data));x=np.arange(len(stages))
                for j,condition in enumerate(['closed','laws','laws_cases']):
                    stage_values={r['stage']:float(r['value']) for r in data if r['condition']==condition}
                    ax.bar(x+(j-1)*.25,[stage_values.get(stage,np.nan) for stage in stages],.25,label=condition)
                ax.set(xticks=x,xticklabels=stages,ylim=(0,1),title=f'{scale} · {task} · n={data[0]["n"]}',ylabel='严格命中率 / micro-F1');ax.legend(fontsize=8)
            save(fig,'03_final_conditions',main)
        dots=[]
        for (scale,stage,condition,task,metric),r in vals.items():
            if stage=='base' or condition!='closed' or (task,metric)!=('stard','strict_hit1'):continue
            keys=[(scale,stage,'closed','CMMLU','accuracy'),(scale,'base','closed','CMMLU','accuracy'),(scale,'base','closed','stard','strict_hit1')]
            if not all(k in vals and vals[k]['value'] for k in keys):continue
            a,b,c=[vals[k] for k in keys];dots.append(dict(scale=scale,stage=stage,legal=100*(float(r['value'])-float(c['value'])),general=100*(float(a['value'])-float(b['value'])),legal_n=r['n'],general_n=a['n']))
        if dots:
            fig,ax=plt.subplots(figsize=(8,5));ax.axhline(0,lw=.7,color='#999');ax.axvline(0,lw=.7,color='#999')
            for r in dots:
                ax.scatter(r['general'],r['legal']);ax.annotate(r['scale']+' '+r['stage'],(r['general'],r['legal']),fontsize=7)
            ax.set(xlabel='CMMLU 正确率相对基座变化（百分点）',ylabel='STARD 严格命中率变化（百分点）',title='闭卷法律任务收益与通用能力变化');save(fig,'07_general_and_legal',dots)
        deltas=list(csv.DictReader((W/'results/paired_delta.csv').open()));post=[]
        for stage,cond,base,bc in [('cpt_sft','closed','sft','closed'),('grpo','closed','cpt_sft','closed'),('base','laws_cases','base','laws')]:
            post+=next(([r] for r in deltas if (r['scale'],r['stage'],r['condition'],r['baseline'],r['baseline_condition'],r['task'],r['metric'])==('test2',stage,cond,base,bc,'stard','strict_hit1') and r['ci_low']),[])
        if post:
            fig,ax=plt.subplots(figsize=(9,3.8));ax.axvline(0,lw=.9,color='#555')
            for i,r in enumerate(post):
                d,lo,hi=[100*float(r[k]) for k in ['delta','ci_low','ci_high']];ax.plot([lo,hi],[i,i],color='#226d71');ax.plot(d,i,'o',color='#226d71')
            ax.set(yticks=range(len(post)),yticklabels=[r['stage']+' '+r['condition']+' − '+r['baseline']+' '+r['baseline_condition'] for r in post],xlabel='严格引用命中率差（百分点），95% 配对区间',title='海报主图 · 0.8B 的预指定同题对照');save(fig,'09_poster',post)
    if (W/'results/metrics.csv').exists():
        for v in csv.DictReader((W/'results/metrics.csv').open()):
            if v['value']:table.append({k:v[k] for k in ['scale','stage','task','condition','metric','value','n']})
    panel=W/'results/full_dev_panel.csv'
    if panel.exists():
        scales={'test2':'0.8B','test3':'4B','test1':'27B'}
        with panel.open() as stream:
            for row in csv.DictReader(stream):
                table.append(dict(scale=scales[row['scale']],stage=row['stage'],task='STARD 完整开发集',
                    condition=row['condition'],metric='严格引用命中率',value=float(row['strict_hit1']),n=int(row['n'])))
        with (W/'results/full_dev_paired.csv').open() as stream:
            rows=[r for r in csv.DictReader(stream) if r['stage']=='base' and r['condition']=='laws' and r['baseline_condition']=='closed']
        if rows:
            rows.sort(key=lambda r:float(scales[r['scale']][:-1]))
            fig,ax=plt.subplots(figsize=(7,3.5));ax.axvline(0,color='#555',lw=.8)
            for y,r in enumerate(rows):
                lo,hi,d=[100*float(r[k]) for k in ('ci_low','ci_high','delta')]
                ax.plot([lo,hi],[y,y],color='#226d71');ax.plot(d,y,'o',color='#226d71')
            ax.set(yticks=range(len(rows)),yticklabels=[scales[r['scale']] for r in rows],
                   xlabel='法规开卷相对闭卷的命中率差（百分点），95% 配对区间',
                   title=f'STARD 基座对照 · {rows[0]["n"]} 道开发题')
            save(fig,'05_full_dev_rag',rows)
    from retrieval_plots import add
    add(save)
    script="""const data=JSON.parse(document.getElementById('data').textContent);const fields=['scale','stage','task','condition'];const labels=['尺度','阶段','任务','检索条件'];function filter(){let t=document.querySelector('tbody');t.textContent='';for(const r of data){if(fields.some(k=>document.getElementById(k).value&&document.getElementById(k).value!==String(r[k])))continue;const tr=t.insertRow();for(const k of [...fields,'metric','value','n']){tr.insertCell().textContent=k==='value'?Number(r[k]).toFixed(3):r[k]}}}fields.forEach((k,i)=>{let l=document.createElement('label');l.textContent=labels[i]+' ';let s=document.createElement('select');s.id=k;s.add(new Option('全部',''));for(const v of [...new Set(data.map(r=>String(r[k])))])s.add(new Option(v,v));s.onchange=filter;l.append(s);document.querySelector('nav').append(l)});filter();"""
    title='中文法律模型实验仪表盘'
    images=''.join('<figure><img alt="'+name+'" src="data:image/svg+xml;base64,'+base64.b64encode((W/f'figures/{name}.svg').read_bytes()).decode()+'"></figure>' for name in figs)
    body=f'<!doctype html><html lang="zh"><meta charset="utf-8"><title>{title}</title><style>body{{font:16px sans-serif;max-width:1060px;margin:auto;padding:30px;color:#16383a}}nav{{display:flex;flex-wrap:wrap;gap:1em}}td,th{{padding:7px;text-align:left}}table{{border-collapse:collapse}}tr:nth-child(even){{background:#edf5f1}}img{{max-width:100%}}</style><h1>{title}</h1><p>开发检查与正式结果按任务分别展示。数值取自本地逐题记录和训练日志。</p><nav></nav><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in ['尺度','阶段','任务','条件','指标','数值','样本数'])+'</tr></thead><tbody></tbody></table>'+images+'<script type="application/json" id="data">'+json.dumps(table,ensure_ascii=False).replace('<','\\u003c')+'</script><script>'+script+'</script></html>'
    tmp=W/'reports/dashboard.html.part'
    tmp.write_text(body);tmp.replace(W/'reports/dashboard.html')
if __name__=='__main__':main()
