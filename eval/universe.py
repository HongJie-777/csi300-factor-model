"""Post-score eligibility sensitivity only. Does not restore historical membership or re-rank checkpoints."""
import argparse
import json
import numpy as np
import pandas as pd
from eval.account import Account, Costs
from train.panel import OUT, ROOT, Data


def experiments(d, ids, scores, dest, reference):
    m=Account(d)
    meta=pd.read_csv(ROOT/'data/meta/csi300_cons.csv',dtype={'code':str}).set_index('code')
    add=pd.to_datetime(meta.add_date.reindex(d.codes),errors='coerce')
    print('Unknown add dates',int(add.isna().sum()))
    filt=d.dates[ids].to_numpy()[:,None]>=add.to_numpy()[None,:]
    rows=[]
    groups=[]
    paths=pd.DataFrame({'signal':d.dates[ids],'execution':d.dates[ids+1],'exit':d.dates[ids+2]})
    for policy,mask in [('fixed',None),('after_recorded_date',filt)]:
        eligible=d.valid[ids] if mask is None else d.valid[ids]&mask
        diagnostic=[]
        for k,t in enumerate(ids):
            names=np.flatnonzero(eligible[k])
            ranked=names[np.argsort(-scores[k,names],kind='stable')]
            buckets=np.array_split(ranked,10)
            diagnostic.append([np.nanmean(d.y[t,b]) for b in buckets+[names]])
        ret=np.asarray(diagnostic)
        for j in range(11):
            groups.append(dict(universe=policy,group=str(j+1) if j<10 else 'all',
                mean_bp=ret[:,j].mean()*10000,compounded=(1+ret[:,j]).prod()-1,
                mean_spread_bp=(ret[:,j]-ret[:,-1]).mean()*10000))
        for all_names in [False,True]:
            key='equal_all' if all_names else 'model_top10'
            result,days,ledger=m.run(ids,scores,signal_mask=mask,all_names=all_names,record=True)
            free,free_days,_=m.run(ids,scores,fee=Costs(multiplier=0.),signal_mask=mask,all_names=all_names)
            result['gross']=free['net']
            result['cost_drag']=free['net']-result['net']
            paths[policy+'_'+key+'_gross']=free_days.net
            if policy=='fixed' and not all_names:
                for k in ['net','benchmark','turnover','rank_ic','icir','max_dd','fees']:
                    np.testing.assert_allclose(result[k],float(reference[k]),atol=1e-7,rtol=1e-7)
            n=eligible.sum(1)
            if mask is not None:
                targets=ledger.loc[ledger.target>0]
                assert (targets.signal>=targets.code.map(add)).all()
            np.testing.assert_array_equal(days.targets,n if all_names else (n+9)//10)
            if all_names:
                for k in ('rank_ic','ic','icir','rank_icir','rank_autocorr'):
                    result.pop(k)
            paths[policy+'_'+key]=days.net
            rows.append(dict(universe=policy,portfolio=key,mean_eligible=n.mean(),**result))
    df=pd.DataFrame(rows)
    df['excess_vs_equal_all']=df.net-df.groupby('universe').net.transform('last')
    df['gross_vs_equal_all']=df.gross-df.groupby('universe').gross.transform('last')
    print(df[['universe','portfolio','mean_eligible','targets','net','benchmark','excess',
              'excess_vs_equal_all','gross','gross_vs_equal_all','cost_drag','turnover','sharpe','max_dd','rank_ic','icir','fees']].round(6).to_string(index=False))
    dest.mkdir(exist_ok=True,parents=True)
    df.to_csv(dest/'universe.csv',index=False)
    grouped=pd.DataFrame(groups)
    grouped.to_csv(dest/'group_returns.csv',index=False)
    print(grouped.round(5).to_string(index=False))
    paths.to_csv(dest/'universe_daily.csv',index=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--validation',action='store_true')
    group.add_argument('--locked',action='store_true')
    a=ap.parse_args()
    d=Data()
    if a.validation:
        count=json.loads((OUT/'full/budget.json').read_text())['actual_epochs']
        ref=pd.read_csv(OUT/f'full/validation_{count}.csv').iloc[0]
        n=int(ref.epoch)
        print('Validation epoch',n)
        experiments(d,d.period(2025),np.load(OUT/f'full/val{n}.npy'),OUT/f'full/attrib_{n}',ref)
    else:
        dest=OUT/'holdout'
        if not (OUT/'decision.json').is_file():raise RuntimeError('Selection is missing')
        sc=pd.read_csv(dest/'scores.csv',index_col='date',parse_dates=True)
        ix=d.period(2026)
        assert np.array_equal(sc.index.to_numpy(),d.dates[ix].to_numpy()) and np.array_equal(sc.columns,d.codes)
        ref=json.loads((dest/'metrics.json').read_text())
        experiments(d,ix,sc.to_numpy(dtype='float32'),dest/'attribution',ref)
