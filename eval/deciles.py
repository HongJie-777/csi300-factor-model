"""Ten disjoint target portfolios. Account replay on saved predictions, no refitting."""
from argparse import ArgumentParser
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from eval.account import Account, Costs
from train.panel import Data, OUT

GROUPS=10
TAGS=[f'G{i:02}' for i in range(1,GROUPS+1)]


def partition(valid,scores):
    if valid.shape!=scores.shape or valid.ndim!=2 or valid.dtype!=bool:
        raise ValueError('Expected scores and boolean validity with the same [date, stock] shape')
    if not np.array_equal(valid,np.isfinite(scores)):
        raise ValueError('Incomplete score coverage')
    assignments=np.zeros(valid.shape,np.uint8)
    for i,ok in enumerate(valid):
        pool=np.flatnonzero(ok)
        if len(pool)<GROUPS:
            raise ValueError('Fewer than ten stocks')
        order=pool[np.argsort(-scores[i,pool],kind='stable')]
        buckets=np.array_split(order,GROUPS)
        for j,group in enumerate(buckets,1):
            assignments[i,group]=j
        sizes=np.bincount(assignments[i],minlength=11)[1:]
        assert sizes.max()-sizes.min()<=1 and sizes[0]==(len(pool)+9)//10
        assert np.all(np.diff(assignments[i,order].astype(int))>=0)
    assert np.array_equal(assignments>0,valid)
    return assignments


def order_diagnostics(summary,frames):
    out={}
    for name in ['net','gross']:
        y=summary[name].to_numpy()
        quality=np.arange(GROUPS,0,-1)
        daily=pd.DataFrame({k:df[name].to_numpy() for k,df in zip(TAGS,frames)})
        ranks=daily.rank(axis=1).to_numpy()
        centered=ranks-ranks.mean(1,keepdims=True)
        q=quality-quality.mean()
        den=np.linalg.norm(centered,axis=1)*np.linalg.norm(q)
        rank_cor=np.divide(centered@q,den,where=den>0,out=np.zeros(len(daily)))
        out[name]=dict(top_minus_bottom=float(y[0]-y[-1]),
            positive_adjacent=int((y[:-1]>y[1:]).sum()),
            ordered_spearman=float(pd.Series(quality).corr(pd.Series(y).rank())),
            daily_order_corr=float(rank_cor.mean()),
            top_beats_bottom_days=int((daily.G01>daily.G10).sum()),
            first_minus_second=float(y[0]-y[1]))
    return out


def render(dest,table,nav,year):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import matplotlib.dates as md
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'text.color':'#17334b',
                         'axes.labelcolor':'#17334b','axes.unicode_minus':False,
                         'xtick.color':'#496278','ytick.color':'#496278'})
    fig=plt.figure(figsize=(14,9.2),facecolor='white')
    fig.text(.045,.927,f'沪深 300   /   {year} 年十组分层回测',fontsize=21,weight='bold')
    fig.text(.045,.883,'按收盘后分数从高到低分组，每组独立等权，次日开盘调仓。曲线包含交易成本，初始净值为 1。',fontsize=11,color='#46637a')
    p=fig.add_axes([.078,.480,.756,.334])
    a=fig.add_axes([.078,.146,.51,.224])
    b=fig.add_axes([.674,.146,.29,.224])
    colors=['#00796A','#168D91','#359BB1','#4F86B2','#7391AA','#9B98A5','#AC8E8C','#CC8C59','#D46D42','#AB4026']
    for ax in (p,a,b):
        ax.grid(axis='y',color='#E2EAF0',lw=.85)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=5)
        ax.spines[['right','left','top']].set_visible(False)
        ax.spines['bottom'].set_color('#C5D1DA')
    for i,(tag,c) in enumerate(zip(TAGS,colors)):
        emphasis=i in (0,9)
        p.plot(nav.index,nav[tag],label=tag+('  最高分' if i==0 else '  最低分' if i==9 else ''),
               color=c,lw=2.35 if emphasis else 1.15,alpha=1 if emphasis else .81,zorder=4 if emphasis else 2)
    p.plot(nav.index,nav.benchmark,color='#21364D',lw=1.9,ls='--',label='沪深 300',zorder=3)
    p.legend(frameon=False,bbox_to_anchor=(1.02,.5),loc='center left',fontsize=9.5)
    p.xaxis.set_major_locator(md.MonthLocator(interval=1))
    p.xaxis.set_major_formatter(md.DateFormatter('%m 月'))
    p.set_xlim(nav.index[0].replace(day=1),nav.index[-1])
    x=np.arange(1,11)
    a.set_title('各组区间收益',loc='left',pad=16,fontsize=12,weight='bold')
    a.bar(x-.19,table.gross,.38,color='#B4C6D5',label='零成本')
    a.bar(x+.19,table.net,.38,color='#08796F',label='扣费后')
    a.axhline(table.benchmark.iloc[0],ls='--',lw=1.3,color='#283F55',label='沪深 300')
    a.axhline(0,color='#8798A8',lw=.7)
    a.legend(frameon=False,ncol=3,loc='lower right',bbox_to_anchor=(1.03,1.01),fontsize=9)
    b.set_title('日均单边换手',loc='left',pad=16,fontsize=12,weight='bold')
    b.bar(x,table.turnover,.70,color=colors)
    b.axhline(.30,color='#293E55',ls='--',lw=1)
    for ax in (a,b):
        ax.set_xticks(x)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_xlabel('组号    1 为最高分，10 为最低分',labelpad=10)
    fig.text(.044,.035,'每组初始资金 1,000 万元。停牌或涨跌停可能阻止成交。换手统计剔除初始建仓日，收益包含建仓费用。',fontsize=10,color='#4B657A')
    fig.savefig(dest/'deciles.png',dpi=135)
    plt.close(fig)


def run(d,ids,scores,reference,dest,official=None):
    dest=Path(dest)
    year=int(d.years[ids[0]])
    assert (d.years[ids+2]==year).all() and (d.years[ids]==year).all()
    assignments=partition(d.valid[ids],scores)
    m=Account(d)
    rows=[];frames=[];orders=[]
    dest.mkdir(exist_ok=True,parents=True)
    begin=d.dates[ids[0]+1]
    nav=pd.DataFrame(index=pd.DatetimeIndex([begin,*d.dates[ids+2]]))
    for j,tag in enumerate(TAGS,1):
        mask=assignments==j
        metrics,ds,od=m.run(ids,scores,record=True,signal_mask=mask,all_names=True)
        gross,gds,_=m.run(ids,scores,fee=Costs(multiplier=0),signal_mask=mask,all_names=True)
        np.testing.assert_array_equal(ds.targets,mask.sum(1))
        np.testing.assert_allclose(ds.nav,(1+ds.net).cumprod(),atol=1e-10)
        assert (od.loc[~od.tradable,'trade']==0).all()
        assert (od.loc[od.up,'trade']<=0).all() and (od.loc[od.down,'trade']>=0).all()
        np.testing.assert_allclose(od.groupby('execution').charge.sum(),ds.charge,atol=1e-7)
        step=d.dates.get_indexer(od.signal)-ids[0]
        col=pd.Index(d.codes).get_indexer(od.code)
        assert (col>=0).all() and (step>=0).all()
        assert np.array_equal(od.target.to_numpy()>0,mask[step,col])
        od['score']=scores[step,col]
        od['group']=tag
        od['current_target_group']=assignments[step,col]
        orders.append(od)
        if j==1:
            for k in ['net','benchmark','max_dd','turnover','sharpe','fees','targets','holdings','excess']:
                np.testing.assert_allclose(metrics[k],float(reference[k]),atol=1e-8,rtol=1e-9)
            if official is None:
                _,official,_=m.run(ids,scores)
            for k in ['signal','entry','exit']:
                assert pd.to_datetime(official[k]).tolist()==ds[k].tolist()
            for k in ['net','nav','charge','turnover','targets','positions','cash','blocked_buy','blocked_sell']:
                np.testing.assert_allclose(ds[k],official[k],rtol=1e-10,atol=1e-9)
            if 'net_0.0' in official:
                np.testing.assert_allclose(gds.net,official['net_0.0'],atol=1e-9)
            nav['benchmark']=np.r_[1,(1+ds.benchmark).cumprod()]
        nav[tag]=np.r_[1,ds.nav]
        for k in ('rank_ic','ic','icir','rank_icir','rank_autocorr'):
            metrics.pop(k)
        ds=ds.drop(columns=['ic','rank_ic','persistence'])
        ds['group']=tag
        ds['gross']=gds.net
        ds['nav_gross']=gds.nav
        ds['excess']=ds.net-ds.benchmark
        frames.append(ds)
        rows.append(dict(group=tag,gross=gross['net'],**metrics,
            cost_drag=gross['net']-metrics['net'],gross_turnover=gross['turnover'],
            min_targets=int(ds.targets.min()),max_targets=int(ds.targets.max()),
            avg_day_bps=ds.net.mean()*10000,beat_index_days=int((ds.excess>0).sum())))
    summary=pd.DataFrame(rows)
    daily=pd.concat(frames,ignore_index=True)
    fills=pd.concat(orders,ignore_index=True)
    selected=fills.loc[fills.target>0,['signal','code']]
    assert not selected.duplicated().any() and len(selected)==int(d.valid[ids].sum())
    assert len(daily)==len(ids)*10
    by_month=daily.pivot(index='exit',columns='group',values='net')
    by_month['benchmark']=frames[0].benchmark.to_numpy()
    monthly=(1+by_month).groupby(by_month.index.to_period('M')).prod()-1
    np.testing.assert_allclose((1+monthly[TAGS]).prod()-1,summary.net,atol=1e-9)
    diagnostics=order_diagnostics(summary,frames)
    diagnostics.update(signal_days=len(ids),assigned=int((assignments>0).sum()),
                       first_group_matches_main_daily=True,year=year)
    summary.to_csv(dest/'summary.csv',index=False)
    daily.to_csv(dest/'daily.csv',index=False)
    fills.to_csv(dest/'orders.csv',index=False)
    nav.to_csv(dest/'nav.csv',index_label='date')
    monthly.to_csv(dest/'monthly.csv',index_label='month')
    pd.DataFrame(assignments,index=d.dates[ids],columns=d.codes).to_csv(dest/'membership.csv',index_label='signal')
    (dest/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2,allow_nan=False),encoding='utf8')
    render(dest,summary,nav,year)
    print(summary[['group','gross','net','excess','sharpe','max_dd','turnover','targets','holdings']].round(5).to_string(index=False))
    print(diagnostics,flush=True)
    return summary


def locked(d):
    root=OUT/'holdout'
    lock=json.loads((OUT/'decision.json').read_text())
    from train.panel import run_dir
    for file,key in [(OUT/'selection.csv','validation'),(run_dir(lock['run'])/('e%d.pt'%lock['epoch']),'weights')]:
        if hashlib.sha256(file.read_bytes()).hexdigest()!=lock[key]:
            raise RuntimeError('Frozen decision mismatch')
    sc=pd.read_csv(root/'scores.csv',index_col='date',parse_dates=True)
    ids=d.period(2026)
    assert np.array_equal(sc.index.to_numpy(),d.dates[ids].to_numpy()) and np.array_equal(sc.columns,d.codes)
    ref=json.loads((root/'metrics.json').read_text())
    daily=pd.read_csv(root/'daily.csv',parse_dates=['signal','entry','exit'])
    return run(d,ids,sc.to_numpy(dtype='float32'),ref,root/'deciles',daily)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--validation',action='store_true',help='Rehearse with the selected 2025 validation only')
    args=ap.parse_args()
    d=Data()
    if args.validation:
        n=json.loads((OUT/'full/budget.json').read_text())['actual_epochs']
        ref=pd.read_csv(OUT/f'full/validation_{n}.csv').iloc[0]
        epoch=int(ref.epoch)
        run(d,d.period(2025),np.load(OUT/f'full/val{epoch}.npy'),ref,OUT/f'full/attrib_{epoch}/deciles')
    else:
        locked(d)
