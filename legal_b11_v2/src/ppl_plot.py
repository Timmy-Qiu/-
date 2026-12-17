"""Render the paired development PPL comparisons with their own source scales."""
import csv,json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from pack import W,digest
from score import csvfile

def main():
    tables=[]
    for name in ['ppl_paired_dev','ppl_full_vs_milestone']:
        with (W/f'results/{name}.csv').open() as f:tables.append({r['source']:r for r in csv.DictReader(f) if r['scale']=='test2'})
    a,b=tables
    assert a.keys()==b.keys() and len(a)==3
    end=json.loads(next((W/'branches/cpt_full/checkpoints/test2/cpt').glob('*/complete.json')).read_text())
    assert end['best_sha256']==json.loads((W/'results/ppl/test2/cpt_full.json').read_text())['model_hash']
    font='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':['DejaVu Sans',font_manager.FontProperties(fname=font).get_name()],'axes.unicode_minus':False,'svg.fonttype':'path','pdf.fonttype':42})
    navy='#163551';green='#08776e';rust='#a24829';gray='#62768c'
    fig,axes=plt.subplots(1,3,figsize=(13.5,5.3))
    fig.subplots_adjust(left=.135,right=.965,wspace=.35,bottom=.35,top=.69)
    fig.text(.036,.881,'0.8B 扩展训练后，法规困惑度降低，裁判理由和通用试题困惑度上升',fontsize=19,color=navy)
    fig.text(.037,.786,'开发集   /   每类 48 篇相同文本   /   困惑度越低越好，各面板横轴量程不同',fontsize=12,color=gray)
    rows=[]
    for i,(ax,s) in enumerate(zip(axes,a)):
        x,y=a[s],b[s]
        assert x['cpt']==y['cpt'] and x['n']==y['n']=='48' and x['targets']==y['targets']
        vals=list(map(float,[x['base'],x['cpt'],y['cpt_full']]))
        delta,lo,hi=[float(y[k]) for k in ('delta','ci_low','ci_high')]
        col=green if hi<0 else rust if lo>0 else navy
        bars=ax.barh([2,1,0],vals,color=['#b4c6d4',navy,col],height=.55)
        ax.bar_label(bars,fmt='%.2f',padding=4,color=navy,fontsize=11)
        ax.set_yticks([2,1,0],['基座','500 万 token','扩展 CPT'] if i==0 else ['']*3)
        ax.set_xlim(0,max(vals)*1.26)
        ax.set_title(s+'  ·  '+format(int(x['targets']),',')+' token',loc='left',fontsize=12,pad=12,color=navy)
        ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=8,labelcolor=gray)
        ax.grid(axis='x',color='#e4ebef');ax.set_axisbelow(True)
        ax.text(0,-.39,f'差值 {delta:+.2f}   [{lo:+.2f}, {hi:+.2f}]',color=col,transform=ax.transAxes,fontsize=12)
        rows.append(dict(source=s,n=x['n'],targets=x['targets'],base=vals[0],cpt=vals[1],full=vals[2],delta=delta,ci_low=lo,ci_high=hi))
    fig.text(.037,.077,'差值为扩展 CPT 减去 500 万 token 版本。按文档配对重采样 10,000 次，按有效 token 加权重算困惑度，括号内为 95% 区间。',fontsize=11,color=gray)
    csvfile(W/'results/extended_cpt_ppl.csv',rows)
    for fmt in ['png','svg','pdf']:fig.savefig(W/f'figures/extended_cpt_ppl.{fmt}',dpi=300)
    fig.savefig(W/'tmp/extended_ppl_preview.png',dpi=80)
if __name__=='__main__':main()
