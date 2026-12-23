"""Figures for the stock-selection research note, from locked files only."""
from train.panel import OUT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np
import json

DIR=OUT/'report_assets'
DIR.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'text.color':'#1B3346',
    'axes.unicode_minus':False,'xtick.color':'#3D576A','ytick.color':'#3D576A',
    'axes.labelcolor':'#274156','savefig.facecolor':'white'})
green='#006D65'
blue='#2F6296'
red='#AB4824'
ink='#193549'
slate='#627889'
light='#CEDDE6'


def style(ax):
    ax.grid(axis='y',color='#DFE7ED',lw=.85)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5)
    ax.spines[['right','left','top']].set_visible(False)
    ax.spines['bottom'].set_color(light)


def finish(fig,name):
    fig.savefig(DIR/(name+'.png'),dpi=220,bbox_inches='tight',pad_inches=.055)
    plt.close(fig)


def architecture():
    fig,ax=plt.subplots(figsize=(10,5.2))
    ax.set_xlim(0,10)
    ax.set_ylim(0,5.4)
    ax.axis('off')
    def box(x,y,w,h,txt,fill='#F2F6FA',edge='#698498',fs=12):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01,rounding_size=.07',
                linewidth=1.15,facecolor=fill,edgecolor=edge))
        ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,color=ink,linespacing=1.35)
    def line(x,y,xx,yy):
        ax.annotate('',(xx,yy),(x,y),arrowprops=dict(arrowstyle='-|>',color=slate,lw=1.3,shrinkA=1,shrinkB=1))
    ax.text(.08,5.21,'单股时序分支',fontsize=13.5,weight='bold',va='center')
    ax.text(2.45,5.21,'7、14、30、100 个交易日各一套独立参数',color=green,fontsize=12.5,va='center')
    for y,txt,mid in [(3.88,'日频 42 项\n量价、衍生、宏观','字段自注意力与幅值旁路\n4 个向量，时间因果注意力'),
                      (2.45,'财报 578 项\n本期及前 8 季','字段自注意力与幅值旁路\n8 个向量，按可见期检索')]:
        box(.08,y,1.92,.96,txt)
        line(2.0,y+.48,2.39,y+.48)
        box(2.4,y,2.95,.96,mid,fs=11.7)
        line(5.35,y+.48,5.84,y+.48)
    box(5.86,2.45,1.94,2.39,'双向交叉注意力\n量价查询财报\n财报查询量价\n保留两路自身信息','#E3F4F0',green,11.5)
    box(8.18,2.45,1.72,2.39,'四类记忆检索\n逐日更新 GRU\n每股 64 维','#E3F4F0',green,11.7)
    line(7.8,3.65,8.17,3.65)
    line(9.04,2.44,9.04,1.67)
    ax.text(.08,1.98,'同一交易日内的全截面排序',fontsize=13,weight='bold',va='center')
    box(7.19,.46,2.71,1.19,'同尺度跨股注意力\n620 项截面分位、市场调制',fs=11.5)
    box(4.66,.46,2.12,1.19,'四尺度注意力\n门控残差与拼接')
    box(2.18,.46,2.06,1.19,'两层 DCN 与 MLP\nGLU 评分头',fs=11.7)
    box(.08,.46,1.70,1.19,'截面排序\n次日等权','#E3F4F0',green)
    for x in [7.18,4.65,2.17]:
        line(x,1.055,x-.39,1.055)
    ax.text(9.88,.114,'仅在同一决策日比较股票，四个尺度各输出 64 维，再融合为 256 维。',va='center',ha='right',color=slate,fontsize=10.9)
    finish(fig,'architecture')


def training():
    count=json.loads((OUT/'full/budget.json').read_text())['actual_epochs']
    t=pd.read_csv(OUT/f'full/trends/epochs_{count}.csv')
    best=int(t.loc[t.score.idxmax(),'epoch'])
    fig,axes=plt.subplots(2,2,figsize=(10.4,4.9))
    fig.subplots_adjust(wspace=.26,hspace=.63)
    for a,(k,title,col) in zip(axes.flat,[('net','扣费后收益',green),('turnover','日均单边换手',blue),
                                     ('rank_ic','日均 RankIC',blue),('icir','ICIR',green)]):
        style(a)
        a.axvspan(count-2.45,count+.35,color='#FBF0E9',zorder=-1)
        a.plot(t.epoch,t[k],lw=2,c=col,marker='o',ms=3.5)
        a.scatter([best],[t[k].iloc[best-1]],s=60,c=red,zorder=4)
        a.set_xlim(.6,count+.5)
        a.set_xticks([1,5,10,14,17,20])
        a.set_title(title,weight='bold',fontsize=12,loc='left')
        if k in ('net','turnover'):
            a.yaxis.set_major_formatter(PercentFormatter(1,0))
            a.axhline(t.benchmark.iloc[0] if k=='net' else .3,lw=1,color=slate,ls='--')
        a.margins(y=.15)
    finish(fig,'training')


def curve():
    path=OUT/'holdout'
    t=pd.read_csv(path/'daily.csv',parse_dates=['entry','exit'])
    eq=pd.read_csv(path/'attribution/universe_daily.csv')
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(10.4,4.8),gridspec_kw={'height_ratios':[2.4,1]})
    fig.subplots_adjust(hspace=.15)
    for a in axes:style(a)
    dates=pd.DatetimeIndex([t.entry.iloc[0],*t.exit])
    for x,txt,c,w in [(t.net,'模型前 10% 扣费后',green,2.35),(t.benchmark,'沪深 300',ink,1.65),
                      (eq.fixed_equal_all,'固定池等权目标',blue,1.5),(t['net_0.0'],'模型前 10% 零成本',red,1.55)]:
        nav=np.r_[1.,(1+x).cumprod()]
        axes[0].plot(dates,nav,c=c,label=txt,lw=w,ls='--' if c==red else '-')
        if c in (green,ink):
            dd=nav/np.maximum.accumulate(nav)-1
            axes[1].plot(dates,dd,c=c,lw=w-.3)
            if c==green:axes[1].fill_between(dates,dd,0,color=green,alpha=.08)
    axes[0].legend(loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False,ncol=4,fontsize=10.8)
    axes[0].set_ylabel('净值')
    axes[1].set_ylabel('回撤')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1,0))
    axes[1].xaxis.set_major_locator(md.MonthLocator())
    axes[1].xaxis.set_major_formatter(md.DateFormatter('%m 月'))
    axes[1].set_xlim(dates[0].replace(day=1),dates[-1])
    finish(fig,'curve')


def decile():
    path=OUT/'holdout/deciles'
    t=pd.read_csv(path/'summary.csv')
    f=pd.read_csv(path/'nav.csv',index_col=0,parse_dates=True)
    fig,axes=plt.subplots(1,2,figsize=(10.6,3.55),gridspec_kw={'width_ratios':[1.3,1]})
    fig.subplots_adjust(wspace=.23)
    a,b=axes
    for ax in axes:style(ax)
    palette=[green,'#288F94','#508CBA','#6196BC','#819BAD','#AA9DA4','#AB8C7A','#BD8157','#CA6F47',red]
    for i,g in enumerate(t.group):
        a.plot(f.index,f[g],color=palette[i],lw=2.4 if i in (0,9) else 1.1,
              label={0:'第 1 组',9:'第 10 组'}.get(i),zorder=3 if i in (0,9) else 1)
    a.plot(f.index,f.benchmark,ls='--',c=ink,label='沪深 300',lw=1.6)
    a.legend(loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False,ncol=3,fontsize=10.5)
    a.xaxis.set_major_locator(md.MonthLocator(bymonth=[1,3,5,7,9,11]))
    a.xaxis.set_major_formatter(md.DateFormatter('%m 月'))
    a.set_xlim(f.index[0].replace(day=1),f.index[-1])
    r=np.arange(1,11)
    b.bar(r-.2,t.gross,.4,label='零成本',color='#AEC2D0')
    b.bar(r+.2,t.net,.4,label='扣费后',color=green)
    b.axhline(0,c=ink,lw=.8)
    b.set_xticks(r)
    b.yaxis.set_major_formatter(PercentFormatter(1,0))
    b.legend(loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False,ncol=2,fontsize=10.5)
    finish(fig,'deciles')


def interaction():
    t=pd.read_csv(OUT/'interpret/interaction_tests.csv').set_index(['year','field','test'])
    fig,ax=plt.subplots(1,2,figsize=(10.4,2.7),sharey=True)
    fig.subplots_adjust(wspace=.15)
    for a,(field,title) in zip(ax,[('score_pct','模型评分分位差'),('target_pct','实现收益分位差')]):
        style(a)
        a.grid(axis='y',visible=False)
        a.axvline(0,color=slate,lw=1.1,ls='--')
        a.axhspan(-.46,1.45,color='#F1F5F9',zorder=-1)
        for i,(yr,k) in enumerate([(2025,'roe_among_losers'),(2025,'roe_among_winners'),
                                   (2026,'roe_among_losers'),(2026,'roe_among_winners')]):
            r=t.loc[(yr,field,k)]
            mid=r['mean']*100
            lo=r.lo*100
            hi=r.hi*100
            col=green if i%2==0 else blue
            a.errorbar(mid,3-i,xerr=[[mid-lo],[hi-mid]],fmt='o',color=col,lw=2.3,ms=7,capsize=4)
            a.text(max(0.,hi)+.86,3-i,f'{mid:+.2f}',va='center',ha='left',fontsize=11.5,color=col)
        a.set_ylim(-.48,3.47)
        a.set_xlim(-13,19)
        a.set_yticks([3,2,1,0],['2025  走势偏弱','2025  走势偏强','2026  走势偏弱','2026  走势偏强'])
        a.set_xticks([-10,-5,0,5,10,15])
        a.set_title(title,loc='left',weight='bold',fontsize=13)
    finish(fig,'interaction')


def scales():
    a=pd.read_csv(OUT/'holdout/cka.csv',index_col=0)
    q=pd.read_csv(OUT/'interpret/probes_2026.csv',index_col=0).loc[['mean_'+str(v) for v in a.index]]
    from matplotlib.colors import LinearSegmentedColormap
    cm=LinearSegmentedColormap.from_list('muted',['#F0F6F9','#ACDAD3',green])
    fig,(left,right)=plt.subplots(1,2,figsize=(10,3.05),gridspec_kw={'width_ratios':[1.07,1]})
    fig.subplots_adjust(wspace=.32)
    left.imshow(a.values,vmin=0,vmax=1,cmap=cm,aspect='auto')
    labels=[f'{l} 日' for l in a.index]
    left.set_xticks(range(4),labels)
    left.set_yticks(range(4),labels)
    left.set_xticks(np.arange(-.5,4),minor=True)
    left.set_yticks(np.arange(-.5,4),minor=True)
    left.grid(which='minor',color='white',lw=2)
    left.tick_params(which='both',length=0)
    for j in range(4):
        for k in range(4):
            left.text(j,k,f'{a.iloc[k,j]:.3f}',va='center',ha='center',color='white' if j==k else ink,fontsize=12.8)
    left.spines[:].set_visible(False)
    left.set_title('跨股比较后的表征相似度',loc='left',fontsize=13,weight='bold',pad=12)
    style(right)
    right.grid(axis='y',visible=False)
    right.grid(axis='x',color=light,lw=.8)
    right.barh(np.arange(4),q.top_replaced,color=[blue,blue,blue,green],height=.55)
    right.set_yticks(np.arange(4),labels)
    right.set_xticks([0,.1,.2,.3])
    right.xaxis.set_major_formatter(PercentFormatter(1,0))
    right.set_xlim(0,.39)
    right.set_ylim(3.5,-.5)
    for i,z in enumerate(q.top_replaced):
        right.text(z+.008,i,f'{z:.2%}',va='center',color=ink,fontsize=12)
    right.set_title('抹去个股差异后入选名单替换率',loc='left',fontsize=13,weight='bold',pad=12)
    finish(fig,'scales')


if __name__=='__main__':
    architecture()
    training()
    if (OUT/'holdout/attribution/universe_daily.csv').exists():
        curve()
        decile()
    if (OUT/'interpret/interaction_tests.csv').exists():
        interaction()
    if (OUT/'interpret/probes_2026.csv').exists():
        scales()
