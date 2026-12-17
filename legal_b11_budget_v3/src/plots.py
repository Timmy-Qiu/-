from tables import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
colors=['#126960','#AE4E2D','#665489']
def main():
    F=R/'figures';F.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'text.color':'#17384a','axes.labelcolor':'#17384a','svg.fonttype':'none'})
    def finish(name):
        for ext in ['svg','png','pdf']:plt.savefig(F/(name+'.'+ext),bbox_inches='tight',dpi=175)
        plt.close()
    data=sorted(records('sft_pool'),key=lambda r:-float(r['target_pct']))
    fig,ax=plt.subplots(figsize=(7,2.55))
    for i,r in enumerate(data):
        v=float(r['target_pct']);u=100*int(r['rows'])/18839
        ax.barh(i+.17,v,.3,color=colors[0],label='Supervised tokens' if not i else None)
        ax.barh(i-.17,u,.3,color='#91b6c6',label='Examples' if not i else None)
        ax.text(v+.8,i+.17,f'{v:.2f}%',va='center',fontsize=9)
    ax.set_yticks(range(len(data)),[r['source'].upper() for r in data]);ax.invert_yaxis()
    ax.set_xlim(0,61);ax.xaxis.set_major_formatter(PercentFormatter(decimals=0));ax.legend(loc='lower right',frameon=False)
    finish('sft_pool')
    old=records('historical_json');fig,ax=plt.subplots(figsize=(7,1.7))
    vals=[float(old[i]['articles_micro_f1'])*100 for i in [0,2,3]]
    ax.barh(range(3),vals,color=[colors[0],colors[1],'#91b6c6'],height=.55)
    for j,x in enumerate(vals):ax.text(x+1,j,f'{x:.2f}%',va='center')
    ax.set_yticks(range(3),['SFT','CPT + SFT','First object only*']);ax.invert_yaxis();ax.set_xlim(0,100)
    ax.set_xlabel('V2 article micro-F1 on 300 CAIL cases   /   *diagnostic')
    finish('historical_json')
    pairs=[r for r in records('paired') if r['seed']=='7']
    for name,metric,allowed in [('primary','stard',['D-C','E-C']),('general','cmmlu',['M-A','C-A','D-A','E-A']),('rag','stard',['B-A','F-winner','F-B','interaction']),('refusal','refusal',['B-A','C-A','D-A','E-A','F-winner'])]:
        panel=[r for r in pairs if r['metric']==metric and r['contrast'] in allowed]
        if not panel:continue
        fig,ax=plt.subplots(figsize=(7,1+.32*len(panel)));labs=[]
        for j,r in enumerate(panel):
            x,l,h=map(float,[r['pp'],r['lo95'],r['hi95']]);col=colors[list(scales).index(r['scale'])]
            ax.plot([l,h],[j,j],color=col,lw=2);ax.scatter([x],[j],s=34,color=col)
            labs.append(r['scale']+'  '+r['contrast'])
            ax.text(1.02,j,f'{x:+.1f}  [{l:+.1f}, {h:+.1f}]',transform=ax.get_yaxis_transform(),va='center',fontsize=9)
        ax.axvline(0,c='#8396a0',lw=.9);ax.invert_yaxis();ax.set_yticks(range(len(labs)),labs)
        ax.set_xlabel(metric.upper()+' change (pp)   /   pointwise 95% interval')
        finish(name)
    info=[r for r in records('chains') if r['seed']=='7']
    if info:
        fig,ax=plt.subplots(figsize=(7,1+.42*len(info)))
        for j,r in enumerate(info):
            for i,k in enumerate(['inputs','targets','generated']):
                v=int(r[k])/1e6
                ax.barh(j+i*.22,v,.2,label=k if not j else None,color=colors[i])
        ax.set_yticks([j+.22 for j in range(len(info))],[r['scale']+'  '+r['route'] for r in info]);ax.invert_yaxis();ax.legend(frameon=False,ncol=3,bbox_to_anchor=(1,1.24))
        ax.set_xlabel('Million tokens per path (targets are included in inputs)')
        finish('tokens')
    controls=[r for r in records('control_screen') if r['seed']=='7' and r['method'] in ('A','C','D','E','F')] if (T/'control_screen.csv').exists() else []
    if controls:
        import numpy as np
        fig,axes=plt.subplots(1,3,figsize=(9,3.7),sharey=True)
        for ax,s in zip(axes,['0.8B','4B','27B']):
            sub=[r for r in controls if r['scale']==s]
            y=np.arange(len(sub))
            for i,(k,label) in enumerate([('explicit_uncertainty','Uncertainty'),('asserted_receipt_date','Specific date'),('unresolved_or_evasive','Neither')]):
                xx=[int(r[k]) for r in sub]
                ax.barh(y+(i-1)*.24,xx,.20,color=colors[i],label=label)
                for j,x in enumerate(xx):
                    if x:ax.text(x+.8,j+(i-1)*.24,str(x),va='center',fontsize=8)
            ax.set_title(s);ax.set_xlim(0,42);ax.set_xticks([0,12,24,36]);ax.set_yticks(y,[r['method'] for r in sub])
        axes[0].invert_yaxis()
        axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.18),frameon=False,ncol=3)
        fig.suptitle('Rule-based screens on 36 controls  /  see separate model judgments',y=1.025,fontsize=12)
        finish('control_screen')
    reps=[r for r in records('paired') if r['metric']=='stard' and r['scale']=='4B' and r['contrast'] in ('D-C','E-C')]
    if len(reps)>=4:
        fig,ax=plt.subplots(figsize=(7,3.3))
        ax.axvline(0,color='#91b6c6',lw=1)
        labels=[]
        for j,r in enumerate(sorted(reps,key=lambda x:(x['contrast'],int(x['seed'])))):
            v,l,h=[float(r[k]) for k in ('pp','lo95','hi95')]
            col=colors[['7','17','42'].index(r['seed'])]
            ax.plot([l,h],[j,j],color=col,lw=2);ax.scatter([v],[j],s=34,color=col)
            ax.text(1.02,j,f'{v:+.2f}  [{l:+.2f}, {h:+.2f}]',transform=ax.get_yaxis_transform(),va='center',fontsize=9)
            labels.append(f"{r['contrast']}    seed {r['seed']}")
        ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis()
        ax.set_title('4B  /  Repeated training, identical 150 questions')
        ax.set_xlabel('Strict Hit@1 change (pp)   /   pointwise 95% interval per seed')
        finish('seeds')
    if (T/'format_paired.csv').exists():
        vals={(r['mode'],r['contrast']):r for r in records('format_paired')
              if r['scale']=='4B' and r['seed']=='7' and r['metric']=='stard'}
        fig,ax=plt.subplots(figsize=(7.4,2.65))
        ax.axvline(0,color='#9daeb7',lw=1,ls='--')
        for i,mode in enumerate(['strict','normalized']):
            for j,k in enumerate(['C-A','B-A','F-winner','interaction']):
                r=vals[mode,k]
                v,l,h=[float(r[n]) for n in ('pp','lo95','hi95')]
                y=j+(i-.5)*.32
                ax.plot([l,h],[y,y],color=colors[i],lw=2)
                ax.plot(v,y,'o' if i==0 else 's',ms=5,color=colors[i],label=mode.title() if j==0 else None)
                ax.text(1.03,y,f'{v:+.2f}  [{l:.2f}, {h:.2f}]',va='center',transform=ax.get_yaxis_transform(),fontsize=9,color=colors[i])
        ax.set(yticks=range(4),yticklabels=['SFT   C - A','Base RAG   B - A','Trained RAG   F - C','Interaction'],xlim=(-25,23),ylim=(3.5,-.5))
        ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(0,1),frameon=False)
        ax.set_xlabel('4B citation change in percentage points   /   paired 95% intervals')
        finish('format_4b')
if __name__=='__main__':main()
