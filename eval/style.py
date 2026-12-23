"""Ex-post, CPU-only style controls for the saved score ranks. No checkpoint selection."""
import json
import numpy as np
import pandas as pd
from train.basic_v1 import BasicPanel
from train.panel import OUT, ranks

BASE=['TOTAL_MARKET_CAP','BP_LF','EP_TTM','REV_1','REV_5','REV_20','MOM_120_20',
      'TURN_20','VOLATILITY_20','ROE_TTM','DEBT_RATIO','REVENUE_GROWTH_TTM']
EXTRA=['amount','AMOUNT_20','ILLIQ_20','TURN_RATIO_20_120','RETURN_SINCE_REPORT']
DEST=OUT/'interpret'


def estimate(y,x):
    X=np.column_stack((np.ones(len(y)),x))
    e=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
    return [1-e[:,0].var()/y[:,0].var(),np.corrcoef(e.T)[0,1]]


def stats(x):
    t=len(x)
    ix=np.random.default_rng(317).integers(t,size=(5000,(t+9)//10))
    ix=(ix[:,:,None]+np.arange(10)).reshape(5000,-1)[:,:t]%t
    return [x.mean(),*np.quantile(x[ix].mean(1),[.025,.975])]


def main():
    p=BasicPanel(end=None)
    dates=pd.DatetimeIndex(p.dates)
    idx=np.arange(len(dates)-2)
    daily=json.loads((OUT/'inputs/columns.json').read_text())['daily']
    px=p.block('price')[0]
    op=px[:,:,0]*px[:,:,8]
    extra=[k for k in BASE+EXTRA if k not in daily[:15]]
    sources=[(px,daily[:11]),(p.block('market')[0],daily[11:15]),(p.select(extra)[0],extra)]
    ep=json.loads((OUT/'decision.json').read_text())['epoch']
    results=[]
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
        y=np.stack([ranks(sc,mask),ranks(ret,mask)],axis=2)
        z={}
        for a,names in sources:
            for j,k in enumerate(names):
                if k in BASE+EXTRA:
                    z[k]=np.nan_to_num(ranks(a[t,:,j],ok))
        x=np.stack([z[k] for k in BASE+EXTRA],axis=2)
        rows=[]
        for j,m in enumerate(mask):
            yy=y[j,m]
            xx=x[j,m]
            rows.append([dates[t[j]],np.corrcoef(yy.T)[0,1],*estimate(yy,xx[:,:12]),*estimate(yy,xx)])
        frame=pd.DataFrame(rows,columns=['date','raw','r2_12','partial_12','r2_17','partial_17'])
        before=pd.read_csv(DEST/f'partial_{yr}.csv')
        np.testing.assert_allclose(frame[['raw','r2_12','partial_12']].values,before[['unadjusted','r2','partial']].values,atol=2.e-7)
        frame.to_csv(DEST/f'style_daily_{yr}.csv',index=False)
        for name in ['raw','partial_12','partial_17']:
            r2=0 if name=='raw' else frame['r2_'+name[-2:]].mean()
            results.append([yr,name,r2,*stats(frame[name].to_numpy()),*stats((frame[name]-frame.raw).to_numpy())])
    tab=pd.DataFrame(results,columns=['year','controls','r2','corr','lo','hi','change','change_lo','change_hi'])
    print(tab.round(6).to_string(index=False))
    tab.to_csv(DEST/'style_controls.csv',index=False)


if __name__=='__main__':
    main()
