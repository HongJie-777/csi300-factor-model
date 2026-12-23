"""Read-only double sort of price reversal and profitability change, plus projection statistics."""
import json
import pandas as pd
import numpy as np
from train.basic_v1 import BasicPanel
from train.panel import OUT, ranks
from eval.style import DEST,stats


def movements(p, dates):
    proj=pd.read_csv(DEST/'input_projections.csv').set_index('id').sort_index()
    raw=np.load(OUT/'inputs/cs.npy',mmap_mode='r')
    cols=json.loads((OUT/'inputs/columns.json').read_text())
    assert proj.name.tolist()==cols['daily']+cols['finance']
    ntrain=int((dates.year<2025).sum())-2
    assert ntrain==967 and len(raw)==len(dates)
    sq=np.zeros(raw.shape[-1])
    nz=sq.copy()
    for t in range(0,ntrain,12):
        ix=slice(t,min(t+12,ntrain))
        x=raw[ix][p.tradable[ix]].astype(float)/30000.
        sq+=(x*x).sum(axis=0)
        nz+=(x!=0).sum(axis=0)
    n=p.tradable[:ntrain].sum()
    proj['train_nonzero']=nz/n
    proj['train_rms']=np.sqrt(sq/n)
    # RMS of the single column's change in contribution to the four linear projections.
    proj['rms_shift']=proj['train_rms']*proj['update']
    proj['weight_change_rank']=proj['update'].rank(method='min',ascending=False)
    tab=proj.sort_values('rms_shift',ascending=False)
    tab.to_csv(DEST/'projection_shift.csv')
    print(tab.head(10).round(4).to_string())
    print(proj.nlargest(8,'update').round(4).to_string())


def main():
    p=BasicPanel(end=None)
    dates=pd.DatetimeIndex(p.dates)
    idx=np.arange(len(dates)-2)
    px=p.block('price')[0]
    op=px[:,:,0]*px[:,:,8]
    x=p.select(['REV_20','ROE_CHANGE_YOY'])[0]
    ep=json.loads((OUT/'decision.json').read_text())['epoch']
    records=[]
    for yr in [2025,2026]:
        t=idx[(dates.year[idx]==yr)&(dates.year[idx+2]==yr)]
        ok=p.tradable[t]
        if yr==2025:
            sc=np.load(OUT/f'full/val{ep}.npy')
        else:
            df=pd.read_csv(OUT/'holdout/scores.csv',index_col=0,parse_dates=True)
            assert np.array_equal(df.columns,p.codes) and np.array_equal(df.index,dates[t])
            sc=df.to_numpy(dtype='float32')
        assert np.array_equal(np.isfinite(sc),ok)
        mask=ok&p.tradable[t+1]&p.tradable[t+2]
        with np.errstate(invalid='ignore',divide='ignore'):
            ret=op[t+2]/op[t+1]-1
        mask &= np.isfinite(ret)
        a,b=(ranks(x[t,:,j],ok) for j in range(2))
        s=(ranks(sc,ok)+1)*.5
        y=(ranks(ret,mask)+1)*.5
        names=[]
        for rev,q in [('loser',a>1/3),('winner',a< -1/3)]:
            for roe,z in [('higher',b>1/3),('lower',b< -1/3)]:
                cell=q&z&ok
                tag=rev+'_'+roe
                names.append(tag)
                assert (cell&mask).sum(1).min()>0
                for j,day in enumerate(t):
                    v=cell[j]
                    records.append(dict(year=yr,date=dates[day],group=tag,n=int(v.sum()),
                       obs=int((v&mask[j]).sum()),score_pct=s[j,v].mean(),target_pct=np.nanmean(y[j,v])))
    table=pd.DataFrame(records)
    table.to_csv(DEST/'interaction_daily.csv',index=False)
    e=table.groupby(['year','group'],sort=False)[['n','obs','score_pct','target_pct']].mean()
    e.to_csv(DEST/'interaction_cells.csv')
    print(e.round(5).to_string())
    out=[]
    for yr in [2025,2026]:
        for k in ['score_pct','target_pct']:
            grid=table[table.year==yr].pivot(index='date',columns='group',values=k)
            a,b,c,d=(grid[key].to_numpy() for key in names)
            for tag,series in [('roe_among_losers',a-b),('roe_among_winners',c-d),
                               ('interaction',(a-b)-(c-d)),('price_spread',.5*(a+b-c-d))]:
                out.append([yr,k,tag,*stats(series)])
    comp=pd.DataFrame(out,columns=['year','field','test','mean','lo','hi'])
    comp.to_csv(DEST/'interaction_tests.csv',index=False)
    print(comp.round(5).to_string(index=False))
    movements(p,dates)


if __name__=='__main__':
    main()
