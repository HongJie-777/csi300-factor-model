"""V1 A-share opening-auction account and validation metrics."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from train.panel import ranks

@dataclass(frozen=True)
class Costs:
    capital: float=10_000_000
    commission: float=.00025  # all-in broker quote inc. regulatory & exchange fee
    minimum: float=5.
    slip: float=.0005
    multiplier: float=1.

    def charge(self,x,date):
        size=np.abs(x)
        comm=np.where(size>0,np.maximum(size*self.commission,self.minimum),0)
        transfer=.00001 if date>=pd.Timestamp('2022-04-29') else .00002
        stamp=.0005 if date>=pd.Timestamp('2023-08-28') else .001
        return self.multiplier*(comm+size*(transfer+self.slip)+(-x).clip(min=0)*stamp)

def bands(date,codes,st,age,prev,opening):
    growth=np.char.startswith(codes.astype(str),'30')|np.char.startswith(codes.astype(str),'68')
    risk=(st==1)&(date<pd.Timestamp('2026-07-06'))
    band=np.where(growth,.20,np.where(risk,.05,.10))
    exempt=(age<=5)&(growth|(date>=pd.Timestamp('2023-04-10')))
    ref=np.floor(prev*100+.500001)
    upper=np.maximum(ref+1,np.floor(ref*(1+band)+.500001))
    lower=np.minimum(ref-1,np.floor(ref*(1-band)+.500001))
    return ~exempt&(opening*100>=upper-.001),~exempt&(opening*100<=lower+.001)

def lots(shares,star):
    q=np.floor(np.maximum(0,shares)+1e-8)
    return np.where(star,np.where(q>=200,q,0),100*np.floor(q/100))

def orders(balance,cash,price,eligible,score,buy,sell,star,st,fee,date,*,all_names=False):
    nav=balance.sum()+cash
    pool=np.flatnonzero(eligible)
    if not np.isfinite(score[eligible]).all() or not len(pool): raise ValueError('invalid signal')
    top=pool if all_names else pool[np.argsort(-score[pool],kind='stable')[:(len(pool)+9)//10]]
    target=np.zeros_like(balance)
    target[top]=nav/len(top)
    delta=target-balance
    # No ex-post replacement using next open eligibility. Frozen positions remain.
    safe=np.where(np.isfinite(price)&(price>0),price,1.)
    sale=np.where(target==0,balance,lots(-delta/safe,star)*safe)*sell
    cash+=sale.sum()-fee.charge(-sale,date).sum()
    want=np.maximum(delta,0)*buy
    ratio=min(1.,cash/(want.sum()+1e-10))
    def purchase(scale):
        qty=lots(want*scale/safe,star)
        return np.where(st==1,np.minimum(qty,500000),qty)*safe
    bought=purchase(ratio)
    if (bought+fee.charge(bought,date)).sum()>cash:
        low,high=0.,ratio
        for _ in range(16):
            k=(low+high)/2
            v=purchase(k)
            if (v+fee.charge(v,date)).sum()<=cash:low=k
            else:high=k
        bought=purchase(low)
    cash-=(bought+fee.charge(bought,date)).sum()
    trade=bought-sale
    charge=fee.charge(trade,date)
    after=balance+trade
    assert not ((trade>0)&~buy).any() and not ((trade<0)&~sell).any()
    assert min(cash,after.min())>=-1e-5
    assert abs(after.sum()+cash+charge.sum()-nav)<1e-4
    return after,cash,trade,charge,target

def corr(x,y):
    m=np.isfinite(x)&np.isfinite(y)
    def z(a):
        b=np.where(m,a,0.)
        return (b-b.sum(1,keepdims=True)/m.sum(1,keepdims=True).clip(min=1))*m
    a,b=z(x),z(y)
    den=np.sqrt(np.square(a).sum(1)*np.square(b).sum(1))
    return np.divide((a*b).sum(1),den,out=np.zeros(len(a)),where=den>1e-14)

def performance(frame):
    r=frame.net.to_numpy()
    ix=frame.benchmark.to_numpy()
    a=np.cumprod(1+r)
    b=np.cumprod(1+ix)
    ann=a[-1]**(252/len(r))-1
    idx=b[-1]**(252/len(r))-1
    def ir(y): return np.mean(y)/max(np.std(y,ddof=1),1e-10)
    return {k:float(v) for k,v in dict(days=len(r),rank_ic=frame.rank_ic.mean(),ic=frame.ic.mean(),
        icir=ir(frame.ic),rank_icir=ir(frame.rank_ic),sharpe=ir(r)*np.sqrt(252),
        net=a[-1]-1,benchmark=b[-1]-1,excess=a[-1]-b[-1],annual=ann,annual_excess=ann-idx,
        max_dd=(a/np.maximum.accumulate(np.r_[1,a])[1:]-1).min(),
        turnover=frame.turnover.iloc[1:].mean(),p90=frame.turnover.iloc[1:].quantile(.9),
        rank_autocorr=frame.persistence.iloc[1:].mean(),fees=frame.charge.sum(),
        targets=frame.targets.mean(),holdings=frame.positions.mean(),avg_cash=frame.cash.mean(),
        blocked_buy=frame.blocked_buy.sum(),blocked_sell=frame.blocked_sell.sum()).items()}

class Account:
    def __init__(self,d):
        self.data=d
        x=d.x
        prev=pd.DataFrame(x[:,:,3]*x[:,:,8]).ffill().shift(1).to_numpy()
        self.prev=prev/x[:,:,8]
        self.star=np.char.startswith(d.codes.astype(str),'68')
        mark=np.where(d.valid,x[:,:,0]*x[:,:,8],prev)
        scale=mark[1:]/mark[:-1]
        self.growth=np.where(np.isfinite(scale),scale,1.)
        self.age=d.listed.cumsum(0)
        self.age[:,d.listed[0]]+=6

    def run(self,ids,scores,fee=Costs(),record=False,*,signal_mask=None,all_names=False):
        assert np.all(np.diff(ids)==1) and len(ids)==len(scores)
        d=self.data
        y=d.y[ids]
        eligible=d.valid[ids]
        if signal_mask is not None:
            if signal_mask.shape!=eligible.shape or signal_mask.dtype!=bool:
                raise ValueError('Need a boolean signal-day mask matching [dates, stocks]')
            eligible=eligible & signal_mask
        pred=np.where(eligible,scores,np.nan)
        ic=corr(pred,y)
        targets=d.target[ids] if signal_mask is None else ranks(y,eligible)
        ric=corr(ranks(pred,np.isfinite(y)),targets)
        persist=np.r_[np.nan,corr(ranks(pred[1:],np.isfinite(pred[:-1])),
                                 ranks(pred[:-1],np.isfinite(pred[1:])))]
        cash=fee.capital
        held=np.zeros(len(d.codes))
        log=[];ledger=[]
        for i,t in enumerate(ids):
            u=t+1
            date=d.dates[u]
            opening=d.x[u,:,0]
            st=d.x[u,:,9]
            ok=d.valid[u]&(opening>0)
            up,down=bands(date,d.codes,st,self.age[u],self.prev[u],opening)
            buy=ok&~up
            sell=ok&~down
            nav=held.sum()+cash
            after,cash,trade,charge,target=orders(held,cash,opening,eligible[i],pred[i],buy,sell,
                                                  self.star,st,fee,date,all_names=all_names)
            if record:
                for j in np.flatnonzero((held>0)|(target>0)):
                    ledger.append(dict(signal=d.dates[t],execution=date,code=d.codes[j],score=pred[i,j],
                        before=held[j],target=target[j],trade=trade[j],charge=charge[j],position=after[j],
                        tradable=ok[j],up=up[j],down=down[j],open=opening[j]))
            previous=held
            held=after*self.growth[u]
            end=cash+held.sum()
            log.append(dict(signal=d.dates[t],entry=date,exit=d.dates[t+2],net=end/nav-1,
                benchmark=d.index[u+1]/d.index[u]-1,nav=end/fee.capital,turnover=np.abs(trade).sum()/(2*nav),
                charge=charge.sum(),cash=cash/nav,targets=(target>0).sum(),positions=(after>.01).sum(),
                blocked_buy=((target>previous)&~buy).sum(),blocked_sell=((target<previous)&~sell).sum(),
                ic=ic[i],rank_ic=ric[i],persistence=persist[i]))
        frame=pd.DataFrame(log)
        return performance(frame),frame,pd.DataFrame(ledger)

METRICS=['rank_ic','icir','sharpe','annual_excess']
def select(df):
    df=df.copy()
    if not np.isfinite(df[METRICS]).all().all(): raise ValueError('invalid metrics')
    r=df[METRICS].rank(method='average')
    p=(r-1)/(len(r)-1) if len(r)>1 else r*.5
    df[p.columns+'_pct']=p
    df['score']=p.mean(1)
    return df.sort_values(['score','epoch'],ascending=[False,True],kind='stable')
