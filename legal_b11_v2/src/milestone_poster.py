"""Dated interim poster. Never substitutes for the complete matrix or figure 09."""
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from pack import W
from score import csvfile
def rows(name):
    with (W/f'results/{name}.csv').open() as f:return list(csv.DictReader(f))
def main():
    pairs=rows('interim_pairs')
    evidence=rows('retrieval_visibility')
    labels=['0.8B 基座　加法规','4B SFT　加法规','0.8B 基座　再加案例','4B SFT　再加案例','0.8B 闭卷　CPT 对比基座']
    keys=[('test2','base','laws'),('test3','sft','laws'),('test2','base','laws_cases'),('test3','sft','laws_cases'),('test2','cpt','closed')]
    font='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':['DejaVu Sans',font_manager.FontProperties(fname=font).get_name()],'axes.unicode_minus':False,'svg.fonttype':'path','pdf.fonttype':42})
    navy='#15314b';teal='#07766c';rust='#a64225';grey='#51657b'
    fig=plt.figure(figsize=(14,10),facecolor='#fafbfc')
    def t(x,y,label,size=12,color=navy):
        fig.text(x,y,label,fontsize=size,color=color,va='center')
    t(.048,.955,'B11    /    中文法律模型研究                                      正式测试阶段快照     ·     2026 年 12 月 14 日     ·     7 / 78 组',13,teal)
    t(.046,.892,'法规开卷提高了 0.8B 基座的引用得分，4B SFT 的案例得分下降',24)
    t(.048,.837,'同一模型在同一批题目上切换证据。下图为得分差值（百分点），横线为分层配对重采样 10,000 次的 95% 区间。',13,grey)
    out=[]
    for j,(src,title) in enumerate([('stard','STARD 严格 Hit@1   /   150 题'),('cases','案例法条 micro-F1   /   1,038 题')]):
        ax=fig.add_axes([.213+j*.399,.484,.337,.272])
        ax.set_title(title,loc='left',pad=14,color=navy,fontsize=14)
        ax.set_ylim(-.55,4.65);ax.set_xlim((-20,34) if not j else (-7,7))
        ax.set_yticks(range(4,-1,-1),labels if not j else ['']*5)
        ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=7,labelsize=11,colors=navy)
        ax.grid(axis='x',color='#e7edf1');ax.axvline(0,color=grey,lw=.9)
        for i,key in enumerate(keys):
            r,=[v for v in pairs if (v['scale'],v['stage'],v['condition'])==key and v['source']==src and v['parent']==('base' if i==4 else v['stage'])]
            m,l,h=[float(r[k])*100 for k in ('delta','lo','hi')]
            color=grey if l<=0<=h else teal if m>0 else rust
            ax.errorbar(m,4-i,xerr=[[m-l],[h-m]],fmt='o',color=color,capsize=4,ms=7,lw=2)
            ax.text(m,4-i+.17,f'{m:+.2f}',ha='center',fontsize=11,color=color,bbox=dict(facecolor='white',edgecolor='none',pad=.3))
            out.append(dict(label=labels[i],task=src,n=r['n'],value=m,low=l,high=h,unit='百分点'))
    t(.048,.411,'加法规以闭卷为对照，再加案例以仅法规为对照。灰色表示区间包含零。77 道案例无关联法条金标，未计入 F1。',11,grey)
    t(.048,.345,'为什么直接命中减少，模型看到的法条却更多？',17)
    for j,(field,label) in enumerate([('unique_top3','去重后的前 3 条直接命中'),('chunk_headings','前 3 个片段标题命中'),('full_text','可见标题或正文含金标')]):
        x=.048+.31*j
        a,b=[int(r[field]) for r in evidence]
        t(x,.285,label,12,grey)
        t(x,.235,f'{a}   →   {b}  题',20,teal if b>a else rust)
        for r in evidence:out.append(dict(label=label,task=r['corpus'],n=r['n'],value=r[field],low='',high='',unit='题'))
    t(.048,.165,'在 150 道 STARD 题上，从仅法规切换到法规加案例后，13 道题能从案例正文找到标题未命中的金标法条。',13)
    t(.048,.122,'0.8B 基座看到正确法条的题数从 52 增至 61，严格命中却从 33 降至 30。正确证据出现后，模型仍可能选错。',13)
    t(.048,.057,'数据范围    /    STARD 自建留出与人民法院案例库公开快照。两模型规模与训练阶段不同，不能据此单独推断规模效应。',11,grey)
    for fmt in ['png','pdf','svg']:fig.savefig(W/f'figures/milestone_1214.{fmt}',dpi=300)
    fig.savefig(W/'tmp/preview1214.png',dpi=78)
    csvfile(W/'results/milestone_1214.csv',out)
if __name__=='__main__':main()
