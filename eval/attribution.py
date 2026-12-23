"""Reconcile net P&L by stock and month without another neural network forward pass."""
from argparse import ArgumentParser
import numpy as np
import pandas as pd
from eval.account import Account,Costs
from train.panel import OUT,ROOT,Data


def attribution(d, ids, ledger, daily, dest):
    dest.mkdir(exist_ok=True,parents=True)
    names=pd.read_csv(ROOT/'data/meta/csi300_cons.csv',dtype={'code':str}).set_index('code')
    codes=pd.Index(d.codes)
    t=d.dates.get_indexer(ledger.execution)
    j=codes.get_indexer(ledger.code)
    assert (t>0).all() and (j>=0).all()
    # The last close is carried through suspended sessions until the next tradable opening.
    factor=d.x[:,:,8]
    adjusted=d.x[:,:,0]*factor
    carried=pd.DataFrame(d.x[:,:,3]*factor).ffill().shift(1).to_numpy()
    marks=np.where(d.valid,adjusted,carried)
    pnl=ledger.copy()
    pnl['name']=names.name.reindex(ledger.code).to_numpy()
    pnl['recorded_add_date']=pd.to_datetime(names.add_date.reindex(ledger.code),errors='coerce').to_numpy()
    pnl['membership_timing']=np.select(
        [pnl.recorded_add_date.isna(),pnl.execution<pnl.recorded_add_date],
        ['unknown','before_recorded_date'],default='on_or_after_recorded_date')
    pnl['holding_ret']=marks[t+1,j]/marks[t,j]-1
    pnl['pnl']=pnl.position*pnl.holding_ret-pnl.charge
    pnl['weight']=pnl.position/(Costs.capital*np.r_[1,daily.nav.to_numpy()[:-1]][t-1-ids[0]])
    pnl['held']=pnl.position>0
    pnl['adj_change']=factor[t+1,j]/factor[t,j]-1
    by_day=pnl.groupby('execution').pnl.sum()
    assert np.array_equal(by_day.index,daily.entry)
    np.testing.assert_allclose(1+by_day.cumsum()/Costs.capital,daily.nav,rtol=1e-8,atol=1e-9)
    by_stock=pnl.groupby(['code','name'],dropna=False).agg(
        profit=('pnl','sum'),fees=('charge','sum'),days=('held','sum'),
        max_weight=('weight','max'),trading=('trade',lambda x:x.abs().sum())).reset_index()
    by_stock['contribution']=by_stock.profit/Costs.capital
    by_stock['recorded_add_date']=by_stock.code.map(names.add_date)
    by_stock=by_stock.sort_values('contribution',ascending=False)
    by_stock.to_csv(dest/'by_stock.csv',index=False,encoding='utf-8-sig')
    pnl['contribution']=pnl.pnl/Costs.capital
    timed=pnl.groupby('membership_timing').agg(profit=('pnl','sum'),fees=('charge','sum'),
        held_stock_days=('held','sum'),weight_sum=('weight','sum'),contribution=('contribution','sum'))
    timed['mean_weight']=timed.weight_sum/len(ids)
    timed.to_csv(dest/'membership_timing.csv')
    print(timed.to_string())
    pnl.reindex(pnl.pnl.abs().sort_values(ascending=False).index).head(50).to_csv(
        dest/'largest_moves.csv',index=False,encoding='utf-8-sig')
    annotated=daily.copy()
    annotated['excess']=annotated.net-annotated.benchmark
    annotated['profit']=by_day.to_numpy()
    annotated.to_csv(dest/'by_day.csv',index=False)
    monthly=(1+daily.set_index('exit')[['net','benchmark']]).groupby(
        daily.exit.dt.to_period('M').to_numpy()).prod()-1
    monthly['excess']=monthly.net-monthly.benchmark
    monthly.to_csv(dest/'by_month.csv',index_label='month')
    summary=dict(profit=float(by_day.sum()),count=len(by_stock),top5=float(by_stock.contribution.head().sum()),
                 top10=float(by_stock.contribution.head(10).sum()),
                 best5days=float(by_day.nlargest(5).sum()/Costs.capital),
                 largest_day=float(pnl.contribution.max()),min_day=float(pnl.contribution.min()),
                 max_abs_held_move=float(pnl.holding_ret[pnl.held].abs().max()),
                 max_weight=float(pnl.weight.max()),winning_months=int((monthly.excess>0).sum()))
    print(summary)
    print(by_stock.head(8).to_string(index=False))
    print(monthly.round(4).to_string())
    return summary


def main():
    parser=ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--validation',nargs='+',type=int)
    group.add_argument('--locked',action='store_true')
    args=parser.parse_args()
    d=Data()
    if args.validation:
        m=Account(d)
        ids=d.period(2025)
        for epoch in args.validation:
            print('2025 validation',epoch)
            scores=np.load(OUT/f'full/val{epoch}.npy')
            _,daily,ledger=m.run(ids,scores,record=True)
            attribution(d,ids,ledger,daily,OUT/f'full/attrib_{epoch}')
    if args.locked:
        if not (OUT/'decision.json').is_file():
            raise RuntimeError('No frozen model')
        dest=OUT/'holdout'
        orders=pd.read_csv(dest/'orders.csv',dtype={'code':str},parse_dates=['execution','signal'])
        frame=pd.read_csv(dest/'daily.csv',parse_dates=['entry','exit','signal'])
        attribution(d,d.period(2026),orders,frame,dest/'attribution')


if __name__=='__main__':
    main()
