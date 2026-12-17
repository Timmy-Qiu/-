"""First two complete same-question panels, retained as a dated interim snapshot."""
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from pack import W

font='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':['DejaVu Sans',font_manager.FontProperties(fname=font).get_name()],'axes.unicode_minus':False,'svg.fonttype':'path','pdf.fonttype':42})
with (W/'results/interim_pairs.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['stage']==r['parent'] and (r['scale'],r['stage']) in [('test2','base'),('test3','sft')]]
assert len(rows)==8
with (W/'results/interim_rag.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
fig,axes=plt.subplots(1,2,figsize=(12.8,5.3))
fig.subplots_adjust(left=.17,right=.965,bottom=.22,top=.73,wspace=.22)
fig.text(.025,.9,'法规开卷的收益随模型和任务变化',fontsize=22,color='#142e46',weight='bold')
fig.text(.026,.823,'正式测试阶段结果   /   同题差值（百分点）   /   正值表示加入该类证据后得分提高',fontsize=12,color='#42566a')
for i,(ax,src,title) in enumerate(zip(axes,['stard','cases'],['STARD 严格 Hit@1   ·   150 题','案例法条 micro-F1   ·   1,038 题'])):
    ax.set_title(title,loc='left',pad=10,fontsize=13)
    ax.axvline(0,color='#607283',lw=1)
    ax.set_xlim((-21,35) if i==0 else (-8,8))
    ax.set_ylim(-.6,3.8)
    ax.set_yticks([3,2,1,0],['0.8B 基座   加法规','4B SFT   加法规','0.8B 基座   再加案例','4B SFT   再加案例'] if i==0 else ['']*4)
    ax.axhspan(-.6,1.55,color='#f2f6f9',zorder=-4)
    ax.tick_params(length=0,pad=7,labelsize=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color='#dce6ea',lw=.5)
    for row in rows:
        if row['source']!=src:continue
        y=3-int(row['scale']=='test3')-2*int(row['condition']=='laws_cases')
        m,l,h=[100*float(row[k]) for k in ('delta','lo','hi')]
        color=['#0d756c','#a84623'][row['scale']=='test3']
        ax.errorbar(m,y,xerr=[[m-l],[h-m]],color=color,fmt='o',capsize=4,lw=2,ms=7)
        ax.text(m,y+.21,f'{m:+.2f}',ha='center',fontsize=11,color=color,weight='bold')
fig.text(.025,.088,'加法规以闭卷为对照，再加案例以仅法规为对照。横线为分层配对 bootstrap 95% 区间（10,000 次）。',fontsize=10)
fig.text(.025,.034,'1,115 道案例中有 77 道缺少关联法条金标。两模型的规模与训练阶段均不同，不能据此分离规模效应。',fontsize=10)
for fmt in ['png','svg','pdf']:
    fig.savefig(W/f'figures/interim_rag.{fmt}',dpi=300)
fig.savefig(W/'tmp/interim_preview.png',dpi=88)
