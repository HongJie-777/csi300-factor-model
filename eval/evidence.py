"""Independent supporting evidence for the V1 report. Uses only saved results."""
from train.panel import Data, OUT, ranks, pd, np, json
from eval.account import Account
from eval.audit import intervals


def main():
    d=Data()
    root=OUT/'holdout'
    rec=json.loads((OUT/'decision.json').read_text())
    daily=pd.read_csv(root/'daily.csv',parse_dates=['entry','exit','signal'])
    orders=pd.read_csv(root/'orders.csv',dtype={'code':str},parse_dates=['execution','signal'])
    tx=orders.trade.to_numpy()
    sz=np.abs(tx)
    costs={'commission':np.maximum(sz*.00025,5)[sz>0].sum(),'transfer':sz.sum()*.00001,
           'stamp':-tx[tx<0].sum()*.0005,'slip':sz.sum()*.0005}
    np.testing.assert_allclose(sum(costs.values()),daily.charge.sum())
    p=pd.read_csv(root/'attribution/universe_daily.csv')
    c=daily.copy()
    c['benchmark']=p.fixed_equal_all
    costs['equal_spread_ci']=intervals(c)['excess']
    costs['fees_total']=daily.charge.sum()
    costs['traded_value']=sz.sum()
    costs['index_positive_days']=int((daily.benchmark>0).sum())
    costs['days']=len(daily)
    for state,cond in [('up',daily.benchmark>0),('down',daily.benchmark<=0)]:
        group=daily[cond]
        costs[state]=dict(net=float(group.net.mean()*1e4),benchmark=float(group.benchmark.mean()*1e4),
                          excess=float((group.net-group.benchmark).mean()*1e4))
    print(costs)
    folder=OUT/'interpret'
    (folder/'extra.json').write_text(json.dumps(costs,indent=2))
    names=json.loads((OUT/'inputs/columns.json').read_text())['daily']
    keys=names[:37]+list(d.p.groups['finance'])
    result=[]
    for yr in [2025,2026]:
        ix=d.period(yr)
        if yr==2025:
            _,ds,od=Account(d).run(ix,np.load(OUT/f"full/val{rec['epoch']}.npy"),record=True)
        else:
            ds=daily
            od=orders
        act=od.pivot(index='signal',columns='code',values='position').reindex(columns=d.codes).fillna(0.)
        assert np.array_equal(act.index.to_numpy(),d.dates[ix].to_numpy())
        w=act.div(act.sum(1),axis=0).to_numpy()
        features=np.concatenate([d.x[ix],d.p.block('market')[0][ix],d.p.select(keys[15:])[0][ix]],axis=2)
        for j,k in enumerate(keys):
            r=(ranks(features[:,:,j],d.valid[ix])+1)*.5
            coverage=(w*np.isfinite(r)).sum(1)
            z=(w*np.nan_to_num(r)).sum(1)/coverage.clip(min=1.e-8)
            result.append(dict(year=yr,name=k,position_pct=z[coverage>0].mean(),coverage=coverage.mean()))
    pd.DataFrame(result).to_csv(folder/'positions.csv',index=False)


if __name__=='__main__':
    main()
