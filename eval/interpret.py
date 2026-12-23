"""Read-only model and signal diagnostics. Checkpoint and portfolio choices are never modified."""
from argparse import ArgumentParser
import hashlib,json
import numpy as np
import pandas as pd
import torch
from train.panel import OUT, Data, ranks
from model.sequence import SCALES, Ranker
from eval.account import corr

DEST=OUT/'interpret'
GROUPS={'market':(0,15),'technical':(15,27),'disclosure':(27,30),'value_size':(30,37),
        'macro':(37,42),'statements':(42,608),'ratios':(608,620)}


def model(n):
    cfg=json.loads((OUT/'full/setup.json').read_text())
    torch.manual_seed(cfg['seed'])
    net=Ranker()
    original={k:p.detach().clone() for k,p in net.named_parameters()}
    net.load_state_dict(torch.load(OUT/f'full/e{n}.pt',map_location='cpu',weights_only=True))
    net.eval().requires_grad_(False)
    return net,original


def parameters(net,init):
    def stats(p,q):
        return np.array([p.numel(),p.square().sum().item(),q.square().sum().item(),
              (p-q).square().sum().item()],dtype=float)
    rows=[]
    for k,p in net.named_parameters():
        parts=k.split('.')
        module='.'.join(parts[:2]) if parts[0] in ('branches','stocks') else parts[0]
        rows.append(dict(name=k,module=module,**dict(zip(['n','sq','initial_sq','diff_sq'],stats(p,init[k])))))
    table=pd.DataFrame(rows)
    mod=table.groupby('module',sort=False)[['n','sq','initial_sq','diff_sq']].sum()
    mod['weight_norm']=np.sqrt(mod.sq)
    mod['relative_update']=np.sqrt(mod.diff_sq/mod.initial_sq)
    mod['rms_delta']=np.sqrt(mod.diff_sq/mod.n)
    assert (mod.loc['linear','diff_sq']==0 and mod.drop('linear').n.sum()==2398977)
    mod.to_csv(DEST/'parameter_blocks.csv')
    table.to_csv(DEST/'parameters.csv',index=False)
    print(mod[['n','relative_update','rms_delta']].round(6))
    names=json.loads((OUT/'inputs/columns.json').read_text())
    cs=names['daily']+names['finance']
    assert len(cs)==620
    mat=torch.stack([m.cs.weight for m in net.stocks])
    change=mat-torch.stack([init[f'stocks.{k}.cs.weight'] for k in range(4)])
    table=pd.DataFrame({'id':range(620),'name':cs,'l2':mat.square().sum((0,1)).sqrt().numpy(),
        'update':change.square().sum((0,1)).sqrt().numpy()})
    for k,(a,b) in GROUPS.items():
        table.loc[a:b-1,'group']=k
    table.sort_values('update',ascending=False).to_csv(DEST/'input_projections.csv',index=False)
    print(table.nlargest(8,'update').round(5).to_string(index=False))


def exposure(d,ids,s,year):
    daily=json.loads((OUT/'inputs/columns.json').read_text())['daily']
    keys=daily[:37]+list(d.p.groups['finance'])
    x=np.concatenate([d.x[ids],d.p.block('market')[0][ids],d.p.select(keys[15:])[0][ids]],axis=2)
    assert x.shape[-1]==len(keys)
    ok=d.valid[ids]
    assert np.array_equal(ok,np.isfinite(s))
    top=np.zeros_like(ok)
    for j in range(len(ids)):
        top[j,np.argsort(-s[j],kind='stable')[:(int(ok[j].sum())+9)//10]]=True
    exposure=[]
    z=[]
    for col,k in enumerate(keys):
        q=x[:,:,col]
        mask=np.isfinite(q)&ok
        r=ranks(q,mask)
        z.append(np.nan_to_num(r))
        good=(mask.sum(1)>=30)&(np.nanstd(r,axis=1)>1e-6)
        if not good.any():continue
        a=corr(ranks(s,mask),r)[good]
        m=np.isfinite(r)&top
        pp=np.divide(np.where(m,(r+1)*.5,0).sum(1),m.sum(1).clip(min=1))
        exposure.append(dict(name=k,mean_rho=a.mean(),median_rho=np.median(a),days=len(a),
                 coverage=mask.sum()/ok.sum(),positive=(a>0).mean(),
                 top_percentile=pp[good&(m.sum(1)>0)].mean(),top_coverage=m.sum()/top.sum()))
    tab=pd.DataFrame(exposure)
    tab.to_csv(DEST/f'exposures_{year}.csv',index=False)
    print(year,tab.loc[tab.mean_rho.abs().nlargest(9).index].round(4).to_string(index=False))
    factors=['TOTAL_MARKET_CAP','BP_LF','EP_TTM','REV_1','REV_5','REV_20',
             'MOM_120_20','TURN_20','VOLATILITY_20','ROE_TTM','DEBT_RATIO','REVENUE_GROWTH_TTM']
    design=np.stack([z[keys.index(k)] for k in factors],-1)
    y=d.target[ids]
    records=[]
    for i in range(len(ids)):
        mask=ok[i]&np.isfinite(y[i])
        xx=design[i,mask]
        design_i=np.column_stack([np.ones(len(xx)),xx])
        yy=np.column_stack([ranks(s[i:i+1],mask[None])[0,mask],y[i,mask]])
        coef=np.linalg.lstsq(design_i,yy,rcond=None)[0]
        resid=yy-design_i@coef
        records.append(dict(date=d.dates[ids[i]],r2=1-resid[:,0].var()/yy[:,0].var(),
             unadjusted=np.corrcoef(yy.T)[0,1],partial=np.corrcoef(resid.T)[0,1],
             **dict(zip(factors,coef[1:,0]))))
    df=pd.DataFrame(records)
    print(df.mean(numeric_only=True).round(5))
    df.to_csv(DEST/f'partial_{year}.csv',index=False)


def locked_info():
    rec=json.loads((OUT/'decision.json').read_text())
    assert rec['run']=='full' and hashlib.sha256((OUT/f"full/e{rec['epoch']}.pt").read_bytes()).hexdigest()==rec['weights']
    return rec['epoch']


def rerank(base,other,ok,y,target):
    a=ranks(base,ok)
    b=ranks(other,ok)
    similarity=corr(a,b)
    labels=np.isfinite(y)
    ic=corr(ranks(other,labels),target)
    c0=corr(ranks(base,labels),target)
    same=[]
    for i,m in enumerate(ok):
        k=(int(m.sum())+9)//10
        x=np.argsort(-a[i],kind='stable')[:k]
        z=np.argsort(-b[i],kind='stable')[:k]
        same.append(len(np.intersect1d(x,z))/k)
    return dict(mean_rho=similarity.mean(),top_replaced=1-np.mean(same),rank_ic=ic.mean(),
                ic_change=(ic-c0).mean(),score_rms_delta=np.sqrt(((base-other)[ok]**2).mean()))


@torch.no_grad()
def probes(net,d,ids,s,year):
    from train.batch import Feed,batch
    torch.set_float32_matmul_precision('high')
    net=net.cuda()
    feed=Feed(d)
    parts={}
    def keep(k,v):
        parts.setdefault(k,[]).append(v.float().cpu().numpy())
    for a in range(0,len(ids),5):
        ix=ids[a:a+5]
        states=[]
        hook=net.register_forward_pre_hook(lambda m,x: states.append(x[:3]))
        try:
            out,h=batch(feed,net,ix,micro=75,inspect=True)
        finally:
            hook.remove()
        hs,cs,mask=states[0]
        keep('base',out)
        def cap(v):
            mu=(v*mask[...,None]).sum(1,keepdim=True)/mask.sum(1)[:,None,None]
            return mu.expand_as(v)
        for i,l in enumerate(SCALES):
            altered=[cap(h[:,:,j]) if j==i else h[:,:,j] for j in range(4)]
            keep(f'mean_{l}',net.head(torch.cat(net.fuse(altered),-1),'base').masked_fill(~mask,0))
        for k,(lo,hi) in GROUPS.items():
            q=cs.clone()
            q[:,:,lo:hi]=0
            keep('cs_'+k,net(hs,q,mask))
        keep('cs_all',net(hs,torch.zeros_like(cs),mask))
        for k in ['no_market','no_stock','no_dcn','concat']:
            net.mode=k
            keep(k,net(hs,cs,mask))
        net.mode='base'
    ok=d.valid[ids]
    base=np.where(ok,np.concatenate(parts.pop('base')),np.nan)
    # Record exact numeric drift and compare each paired probe to the local replay.
    assert np.array_equal(np.isfinite(base),np.isfinite(s))
    diff=float(np.nanmax(np.abs(base-s)))
    baseline=rerank(s,base,ok,d.y[ids],d.target[ids])
    baseline['max_diff']=diff
    (DEST/f'replay_{year}.json').write_text(json.dumps(baseline,indent=2,default=float))
    if diff>0.0001 or baseline['top_replaced']>1e-9:
        raise ValueError(f'Replay needs review: {baseline}')
    values=[]
    for name,pieces in parts.items():
        other=np.where(ok,np.concatenate(pieces),np.nan)
        values.append(dict(test=name,**rerank(base,other,ok,d.y[ids],d.target[ids])))
    pd.DataFrame(values).to_csv(DEST/f'probes_{year}.csv',index=False)
    for label,mode in [('macro_and_dates','no_macro'),('report_branch','no_finance'),
                       ('bidirectional','no_cross'),('report_field_attention','no_field')]:
        from train.run import predict
        net.mode=mode
        alt=predict(feed,net,ids,75)
        net.mode='base'
        row=dict(test=label,**rerank(base,alt,ok,d.y[ids],d.target[ids]))
        print(year,row,flush=True)
        values.append(row)
        pd.DataFrame(values).to_csv(DEST/f'probes_{year}.csv',index=False)
    frame=pd.DataFrame(values)
    print(frame.round(6).to_string(index=False))
    frame.to_csv(DEST/f'probes_{year}.csv',index=False)
    net.cpu()


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--locked',action='store_true')
    opt=parser.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    if opt.locked:
        n=locked_info()
    else:
        count=json.loads((OUT/'full/budget.json').read_text())['actual_epochs']
        n=int(pd.read_csv(OUT/f'full/validation_{count}.csv').epoch.iloc[0])
    print('reference epoch',n,flush=True)
    d=Data()
    net,init=model(n)
    parameters(net,init)
    prepared=[]
    for year in ([2026,2025] if opt.locked else [2025]):
        ix=d.period(year)
        if year==2025:
            scores=np.load(OUT/f'full/val{n}.npy')
        else:
            df=pd.read_csv(OUT/'holdout/scores.csv',index_col='date',parse_dates=True)
            assert np.array_equal(df.index.to_numpy(),d.dates[ix].to_numpy()) and np.array_equal(df.columns,d.codes)
            scores=df.to_numpy(dtype='float32')
        exposure(d,ix,scores,year)
        prepared.append((ix,scores,year))
    if opt.locked:
        for ix,scores,year in prepared:
            probes(net,d,ix,scores,year)
