"""V1 immutable views. No fitting across time, in particular no test-derived scales."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scripts.basic_features import Reports, finance_features, ratio
from scripts.build_basic import read_reports
from train.basic_v1 import BasicPanel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output'/'research'
CACHE = OUT/'inputs'


def run_dir(name):
    """Keep the reference model at its frozen path and comparisons together."""
    if not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError('Expected a single experiment name')
    return OUT/'full' if name == 'full' else OUT/'ablations'/name


def ranks(x, mask):
    """Midranks on observations only. Zero is the neutral singleton percentile."""
    x = np.where(mask, x, np.nan)
    z = pd.DataFrame(x).rank(axis=1).to_numpy()
    n = np.isfinite(x).sum(1,keepdims=True)
    return np.where(n>1, 2*(z-1)/np.maximum(n-1,1)-1, np.where(np.isfinite(x),0,np.nan))

def raw():
    p=BasicPanel(end=None)
    date=pd.DatetimeIndex(p.dates)
    reports=read_reports(date, pd.Index(p.codes), p.listed)
    key=['code','REPORT_DATE']
    r=reports.reports
    sheets=[]
    for s in ('balance','profit','cashflow'):
        df=pd.read_parquet(p.root/(s+'_events.parquet'))
        sheets.append(df.set_index(key).loc[pd.MultiIndex.from_frame(r[key]),list(p.columns[s])]
                      .to_numpy(dtype=float,na_value=np.nan))
    # Event-level ratios anchored to the filing's own effective date, including
    # older annual reports never selected as the most recent on a daily snapshot.
    er=Reports(r,np.arange(1,len(r)+1)[:,None],r.known_actual.to_numpy()+np.timedelta64(1,'D'))
    f,_=finance_features(er)
    assert list(f)==list(p.groups['finance'])
    ff=np.column_stack(sheets+list(f.values()))
    assert ff.shape[1]==578
    ff=np.vstack((np.full((1,578),np.nan),ff))
    h=np.stack([reports.ids(i) for i in range(8,-1,-1)],-1).astype('int32')
    assert not ((h>0)&~(reports.known[h]<p.dates[:,None,None])).any()
    a=reports.current
    # Daily price / macro / manual features. Preserve original column order.
    keys=[k for k in p.extra['features'] if k not in f]
    names=list(p.columns['price'])+list(p.extra['market'])+keys+list(p.columns['macro'])
    x=np.concatenate([p.block('price')[0],p.block('market')[0],
       p.select(keys)[0],np.broadcast_to(p.block('macro')[0][:,None],(*a.shape,5))],axis=-1)
    assert x.shape[-1]==42
    md=pd.read_parquet(p.root/'macro_asof.parquet')
    release=md[[k+'_release' for k in p.columns['macro']]]
    macro=release.ne(release.shift()).values
    events=np.concatenate([(a!=np.vstack([a[:1],a[:-1]]))[...,None],
                          np.broadcast_to(macro[:,None],(*a.shape,5))],-1).astype('float32')
    # Fixed physical units preserve absolute size, no future moments.
    units=dict(zip(names[:15],[10]*4+[1e7,1e8,1e9,.01,1,1,1,1e10,1e10,1e9,1e9]))
    units.update(AMOUNT_20=1e8,ILLIQ_20=1e-10,income_ytd=10000,REPORT_AGE=60,SIZE=20)
    scales=np.array([units.get(k,.05 if k in keys else 1.) for k in names])
    xv=np.arcsinh(x/scales)
    diff=np.diff(xv,axis=0,prepend=np.full_like(xv[:1],np.nan))
    adj=x[:,:,:4]*x[:,:,8:9]
    diff[1:,:,:4]=10*(ratio(adj[1:],adj[:-1])-1)
    daily=np.concatenate([xv,diff,np.isfinite(xv),np.isfinite(diff),events],-1)
    daily=np.nan_to_num(daily,nan=0).clip(-20,20).astype('float32')
    daily[~p.listed]=0
    # Monetary fields, except EPS. Structural ratios use a positive denominator.
    unit=np.r_[np.full(566,1e8),np.full(12,.1)]
    for j,c in enumerate(p.columns['profit'],206):
        if 'EPS' in c: unit[j]=1
    assets=ff[:,p.columns['balance'].index('TOTAL_ASSETS'),None]
    sales=ff[:,206+p.columns['profit'].index('OPERATE_INCOME'),None]
    fv=np.arcsinh(ff/unit)
    struct=ratio(ff,assets)
    struct[:,206:338]=ratio(ff[:,206:338],np.where(sales>0,sales,assets))
    struct[:,unit!=1e8]=ff[:,unit!=1e8]
    link=np.r_[0,er.ids(4).ravel()]
    delta=fv-fv[link]
    quarter=np.r_[0,er.q].astype('int64')
    views=np.stack([fv,np.arcsinh(10*struct),delta,np.isfinite(fv),
                    np.isfinite(struct),np.isfinite(delta)],-1)
    views=np.nan_to_num(views,nan=0).clip(-20,20).astype('float32')
    CACHE.mkdir(parents=True,exist_ok=True)
    # Exact packing of all observed fields, no financial category filtering.
    valid=np.isfinite(ff)
    width=int(valid.sum(1).max())
    field=np.argsort(~valid,axis=1,kind='stable')[:,:width]
    packed=views[np.arange(len(ff))[:,None],field]
    print('events',len(r),'nonempty width max',width,'quarter coverage',np.mean(h[p.tradable]>0),flush=True)
    np.savez(CACHE/'view.npz',price=daily,report=packed,field=field,history=h,
             quarter=quarter,valid=p.tradable,listed=p.listed)
    (CACHE/'columns.json').write_text(json.dumps(dict(daily=names,finance=sum(
        [list(p.columns[k]) for k in ('balance','profit','cashflow')],[])+list(f)),indent=1),encoding='utf8')
    cs=np.lib.format.open_memmap(CACHE/'cs.npy','w+',dtype=np.int16,shape=(*a.shape,620))
    for start in range(0,len(a),20):
        s=slice(start,start+20)
        v=np.concatenate([x[s],ff[a[s]]],-1).transpose(0,2,1)
        flat=v.reshape(-1,len(p.codes))
        z=ranks(flat,np.repeat(p.tradable[s],620,axis=0))
        cs[s]=np.rint(np.nan_to_num(z)*30000).reshape(v.shape).transpose(0,2,1)
    cs.flush()
    print('prepared',daily.shape,cs.shape,flush=True)

class Data:
    def __init__(self):
        self.p=p=BasicPanel(end=None)
        self.dates=pd.DatetimeIndex(p.dates)
        self.codes=np.array(p.codes)
        data=np.load(CACHE/'view.npz')
        for k in data.files: setattr(self,k,data[k])
        self.cs=np.load(CACHE/'cs.npy',mmap_mode='r')
        self.x=p.block('price')[0]
        o=self.x[:,:,0]*self.x[:,:,8]
        self.y=np.full(o.shape,np.nan)
        self.y[:-2]=np.where(self.valid[:-2]&self.valid[1:-1]&self.valid[2:],ratio(o[2:],o[1:-1])-1,np.nan)
        self.target=ranks(self.y,np.isfinite(self.y)).astype('float32')
        self.years=self.dates.year.to_numpy()
        ix=pd.read_csv(ROOT/'data/index/000300_daily.csv',parse_dates=['date']).set_index('date')
        self.index=ix.open.reindex(self.dates).to_numpy()
        assert (self.index>0).all()
    def period(self,year,train=False):
        t=np.arange(len(self.dates)-2)
        return t[self.years[t+2]<year] if train else t[(self.years[t]==year)&(self.years[t+2]==year)]

if __name__=='__main__': raw()
