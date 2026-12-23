"""Independent diagnostics. Never select models or change the frozen prediction file."""
import argparse
import json
import numpy as np
import pandas as pd
from eval.account import Account, Costs, METRICS
from eval.study import sha, save
from train.panel import Data, OUT


def spans(d):
    rows = []
    for year, train in [(2025, True), (2025, False), (2026, False)]:
        ids = d.period(year, train)
        n = d.valid[ids].sum(1)
        rows.append(dict(split='train' if train else str(year), days=len(ids),
                         start=d.dates[ids[0]], last=d.dates[ids[-1]],
                         entry=d.dates[ids[0]+1], exit=d.dates[ids[-1]+2],
                         min_stocks=n.min(), max_stocks=n.max(),
                         stock_days=n.sum(), labels=np.isfinite(d.y[ids]).sum()))
    frame = pd.DataFrame(rows)
    assert (frame.exit.iloc[:-1].values < frame.start.iloc[1:].values).all()
    return frame


def checkpoint_test(d, rec):
    import torch
    from train.batch import Feed
    from train.run import predict
    from model.sequence import Ranker
    torch.set_float32_matmul_precision('high')
    f = OUT/rec['run']
    cfg = json.loads((f/'setup.json').read_text())
    m = Ranker(cfg['arch'])
    m.load_state_dict(torch.load(f/('e%d.pt' % rec['epoch']), map_location='cpu', weights_only=True))
    m.cuda().eval().requires_grad_(False)
    val = d.period(2025)
    s = np.load(f/('val%d.npy' % rec['epoch']))
    z = predict(Feed(d), m, val, cfg['micro'])
    diff = float(np.nanmax(np.abs(s-z)))
    changes = 0
    for t, a, b in zip(val, s, z):
        n = (int(d.valid[t].sum())+9)//10
        changes += int(set(np.argsort(-a, kind='stable')[:n]) != set(np.argsort(-b, kind='stable')[:n]))
    return {'validation_max_abs_diff':diff, 'validation_top_changed_days':changes}


def ledger_checks(d, ids, daily, orders, scores):
    # Start with the trade file, independently accumulate the cash and fees.
    cost = Costs()
    money = cost.capital
    rebuilt = []
    positions = np.zeros(len(d.codes))
    code_idx = pd.Index(d.codes)
    for k, (date, fills) in enumerate(orders.groupby('execution', sort=True)):
        t = ids[k]
        assert date == d.dates[t+1]
        assert not fills.code.duplicated().any()
        j = code_idx.get_indexer(fills.code)
        assert (j>=0).all()
        u = fills.trade.to_numpy()
        np.testing.assert_allclose(u+fills.before, fills.position, atol=1e-6)
        np.testing.assert_allclose(positions[j], fills.before, atol=1e-5)
        assert not (np.delete(positions,j) > 1e-5).any()
        assert (fills.tradable | (u==0)).all()
        assert not ((fills.up & (u>0)) | (fills.down & (u<0))).any()
        assert (fills.position>=-1e-6).all()
        q = u>0
        purchases = (u[q]/fills.open.to_numpy()[q])
        roundlot = ~np.char.startswith(fills.code.to_numpy()[q].astype(str),'68')
        np.testing.assert_allclose(purchases[roundlot]/100, np.rint(purchases[roundlot]/100), atol=1e-6)
        assert (purchases[~roundlot]>=200-1e-6).all()
        np.testing.assert_allclose(purchases,np.rint(purchases),atol=1e-6)
        fee = np.where(u!=0, np.maximum(.00025*np.abs(u),5), 0) + .00051*np.abs(u)+.0005*np.maximum(-u,0)
        np.testing.assert_allclose(fee, fills.charge, atol=1e-7)
        eligible = np.flatnonzero(d.valid[t])
        selected = eligible[np.argsort(-scores[k,eligible],kind='stable')[:(len(eligible)+9)//10]]
        assert set(selected)==set(j[fills.target>0])
        start = money+positions.sum()
        np.testing.assert_allclose(fills.loc[fills.target>0,'target'],start/len(selected),atol=1e-4)
        money -= u.sum()+fee.sum()
        assert money>=-1e-4
        np.testing.assert_allclose(money/start, daily.cash.iloc[k], atol=1e-9)
        positions[j] += u
        positions *= d.marks[t+2]/d.marks[t+1]
        end = money + positions.sum()
        rebuilt.append((end/cost.capital, end/start-1, np.abs(u).sum()/2/start, fee.sum()))
    np.testing.assert_allclose(rebuilt,daily[['nav','net','turnover','charge']],atol=1e-7)
    return int((orders.trade!=0).sum())


def intervals(f, n=5000, length=10):
    # Circular moving-block bootstrap, descriptive sampling risk for a fixed model.
    r = np.random.default_rng(317)
    t = len(f)
    def sample_idx(size):
        starts=r.integers(size,size=(n,(size+length-1)//length))
        return (starts[...,None]+np.arange(length)).reshape(n,-1)[:,:size] % size
    ix=sample_idx(t)
    def stats(x):
        return [float(v) for v in np.quantile(x,[.025,.975])]
    a,b = f.net.to_numpy(), f.benchmark.to_numpy()
    return dict(block_days=length, draws=n, rank_ic=stats(f.rank_ic.to_numpy()[ix].mean(1)),
                excess=stats((1+a[ix]).prod(1)-(1+b[ix]).prod(1)),
                mean_turnover=stats(f.turnover.to_numpy()[1:][sample_idx(t-1)].mean(1)))


def portfolios(d,ids,scores):
    # Diagnostic deciles are frictionless returns among observed labels, never trading targets.
    buckets=[]
    for t,s in zip(ids,scores):
        j=np.flatnonzero(d.valid[t])
        ordered=j[np.argsort(-s[j],kind='stable')]
        buckets.append([np.nanmean(d.y[t,p]) for p in np.array_split(ordered,10)])
    r=np.array(buckets)
    return pd.DataFrame(dict(group_from_best=range(1,11),mean_bps=r.mean(0)*1e4,
                         compounded_return=(1+r).prod(0)-1,days=np.isfinite(r).sum(0)))


def audit(check_gpu):
    root = OUT/'holdout'
    rec = json.loads((OUT/'decision.json').read_text())
    assert sha(OUT/'selection.csv')==rec['validation']
    assert sha(OUT/rec['run']/('e%d.pt'%rec['epoch']))==rec['weights']
    table = pd.read_csv(OUT/'selection.csv',float_precision='round_trip')
    expected = (table[METRICS].rank().mean(axis=1)-1)/(len(table)-1)
    np.testing.assert_allclose(expected, table.score)
    assert table.epoch[expected==expected.max()].min()==rec['epoch']
    d=Data()
    splits=spans(d)
    splits.to_csv(OUT/'splits.csv',index=False)
    ids=d.period(2026)
    s=pd.read_csv(root/'scores.csv',index_col='date',parse_dates=True)
    assert np.array_equal(s.index.to_numpy(),d.dates[ids].to_numpy()) and np.array_equal(s.columns,d.codes)
    scores=s.to_numpy(dtype='float32')
    assert np.array_equal(np.isfinite(scores),d.valid[ids])
    orders=pd.read_csv(root/'orders.csv',dtype={'code':str},parse_dates=['signal','execution'])
    daily=pd.read_csv(root/'daily.csv',parse_dates=['signal','entry','exit'])
    assert daily.signal.tolist()==d.dates[ids].tolist()
    np.testing.assert_allclose(daily.benchmark,d.index[ids+2]/d.index[ids+1]-1,atol=1e-12)
    np.testing.assert_allclose(daily['net_1.0'],daily.net)
    adjusted=d.x[:,:,8]
    close=pd.DataFrame(d.x[:,:,3]*adjusted).ffill().shift(1).to_numpy()
    d.marks=np.where(d.valid,d.x[:,:,0]*adjusted,close)
    d.marks=np.where(np.isfinite(d.marks)&(d.marks>0),d.marks,1.)
    result={'executions':ledger_checks(d,ids,daily,orders,scores)}
    result['bootstrap']=intervals(daily)
    result['held_names']=int(orders.loc[orders.position>0,'code'].nunique())
    result['over30_fraction']=float((daily.turnover.iloc[1:]>.30).mean())
    result['median_turnover']=float(daily.turnover.iloc[1:].median())
    result['winning_days']=int((daily.net>daily.benchmark).sum())
    result['avg_net_excess_bps']=float((daily.net-daily.benchmark).mean()*10000)
    result['index_max_dd']=float(((1+daily.benchmark).cumprod()/
        (1+daily.benchmark).cumprod().cummax().clip(lower=1)-1).min())
    if check_gpu:
        result.update(checkpoint_test(d,rec))
    portfolios(d,ids,scores).to_csv(root/'label_only_deciles.csv',index=False)
    print(splits.to_string(index=False))
    print(result)
    save(root/'audit.json',result)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--gpu',action='store_true')
    ap.add_argument('--splits',action='store_true')
    a=ap.parse_args()
    if a.splits:
        print(spans(Data()).to_string(index=False))
    else:
        audit(a.gpu)
