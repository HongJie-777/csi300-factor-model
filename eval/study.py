"""Validation-only model comparison and single locked holdout replay."""
from pathlib import Path
import hashlib,json,argparse
import numpy as np
import pandas as pd
import torch

from train.panel import OUT, Data, run_dir
from train.batch import Feed
from train.run import predict
from model.sequence import Ranker,SCALES
from eval.account import Account, Costs, select, corr, ranks

def save(file,value):
    file.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def validate(m,name,limit=None):
    path=run_dir(name)
    setup=json.loads((path/'setup.json').read_text())
    count=limit or setup['epochs']
    validation=m.data.period(setup['fold'])
    rows=[]
    for k in range(1,count+1):
        pred=np.load(path/f'val{k}.npy',allow_pickle=False)
        if not np.array_equal(np.isfinite(pred),m.data.valid[validation]):
            raise ValueError('Prediction mask mismatch')
        metrics,_,_=m.run(validation,pred)
        rows.append(dict(name=name,epoch=k,year=setup['fold'],**metrics))
    table=select(pd.DataFrame(rows))
    table.to_csv(path/f'validation_{count}.csv',index=False)
    return table

def choose(m,names,count):
    lock=OUT/'decision.json'
    if lock.exists():
        rec=json.loads(lock.read_text())
        if (rec['names']!=names or rec['epochs']!=count or
                sha(OUT/'selection.csv')!=rec['validation'] or
                sha(run_dir(rec['run'])/f"e{rec['epoch']}.pt")!=rec['weights']):
            raise RuntimeError('Existing frozen decision does not match this request.')
        return rec
    by=[]
    for name in names:
        t=validate(m,name,count)
        by.append(t.drop(columns=['score']+[k for k in t if k.endswith('_pct')]))
    if len({r.year.iloc[0] for r in by})!=1 or by[0].year.iloc[0]!=2025:
        raise ValueError('Compare matched 2025 predictions only')
    ranking=select(pd.concat(by,ignore_index=True))
    best=ranking.iloc[0]
    p=run_dir(best['name'])/('e%d.pt'%best.epoch)
    weights=sha(p)
    ranking.to_csv(OUT/'selection.csv',index=False)
    rec={'run':best['name'],'epoch':int(best.epoch),'weights':weights,
         'validation':sha(OUT/'selection.csv'),'names':names,'epochs':count}
    save(lock,rec)
    return rec

def cka(x,y):
    x=x-x.mean(axis=0);y=y-y.mean(axis=0)
    return np.linalg.norm(x.T@y)**2/max(1e-12,np.linalg.norm(x.T@x)*np.linalg.norm(y.T@y))

def replay(m):
    # Match run.run() when restoring a checkpoint in a fresh process.
    torch.set_float32_matmul_precision('high')
    d=m.data
    rec=json.loads((OUT/'decision.json').read_text())
    assert sha(OUT/'selection.csv')==rec['validation']
    folder=run_dir(rec['run'])
    setup=json.loads((folder/'setup.json').read_text())
    file=folder/f"e{rec['epoch']}.pt"
    assert sha(file)==rec['weights'] and setup['fold']==2025
    net=Ranker(setup['arch'])
    net.load_state_dict(torch.load(file,weights_only=True,map_location='cpu'))
    net.cuda().eval().requires_grad_(False)
    ids=d.period(2026)
    path=OUT/'holdout'
    path.mkdir(exist_ok=True)
    scores,exposure=predict(Feed(d),net,ids,setup['micro'],record=True)
    np.save(path/'pre_fusion.npy',exposure)
    pd.DataFrame(scores,index=d.dates[ids],columns=d.codes).to_csv(path/'scores.csv',index_label='date')
    summary,frame,orders=m.run(ids,scores,record=True)
    orders.to_csv(path/'orders.csv',index=False)
    sensitivity=[]
    for k in [0.,.5,1.,2.]:
        metric,ds,_=m.run(ids,scores,Costs(multiplier=k))
        sensitivity.append(dict(multiplier=k,**metric))
        frame[f'net_{k}']=ds.net
    pd.DataFrame(sensitivity).to_csv(path/'costs.csv',index=False)
    frame.to_csv(path/'daily.csv',index=False)
    # Last training and validation weights are never changed for this operation.
    returns=frame.set_index('exit')[['net','benchmark']]
    monthly=(1+returns).groupby(returns.index.to_period('M')).prod()-1
    monthly['excess']=monthly.net-monthly.benchmark
    monthly.to_csv(path/'monthly.csv')
    matrix=np.zeros((4,4))
    for j,t in enumerate(ids):
        block=exposure[j,d.valid[t]].astype('float64')
        for a in range(4):
            for b in range(a,4):
                matrix[a,b]+=cka(block[:,a],block[:,b])/len(ids)
                matrix[b,a]=matrix[a,b]
    pd.DataFrame(matrix,index=SCALES,columns=SCALES).to_csv(path/'cka.csv')
    summary.update(start=str(frame.entry.iloc[0].date()),end=str(frame.exit.iloc[-1].date()),
                   gross=sensitivity[0]['net'],double_cost=sensitivity[-1]['net'])
    save(path/'metrics.json',summary)
    print(summary,flush=True)
    from eval.deciles import locked
    locked(d)
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=['validate','lock','replay'])
    ap.add_argument('names',nargs='*')
    ap.add_argument('--count',type=int)
    a=ap.parse_args()
    m=Account(Data())
    if a.task=='validate':
        for name in a.names: print(validate(m,name,a.count).to_string(index=False))
    elif a.task=='lock': print(choose(m,a.names,a.count))
    else: replay(m)
