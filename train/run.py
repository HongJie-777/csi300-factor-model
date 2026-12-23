"""Time-ordered training. Never loads a test label in a training/validation loss."""
import argparse
import time, json
import numpy as np
import torch
from torch.nn import functional as F
from train.batch import Feed,batch,gpu
from model.sequence import Ranker
from train.panel import Data,OUT,run_dir

def corr(a,b,m):
    def center(x):
        x=x.masked_fill(~m,0)
        return (x-x.sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1))*m
    return F.cosine_similarity(center(a),center(b),dim=1,eps=1e-7)

def softweights(s,ok,tau=.08):
    # Unit-free threshold. Implicit derivative of sum(sigmoid((x-c)/tau)) = K.
    n=ok.sum(1,keepdim=True).clamp_min(1)
    k=(n+9)//10
    z=(s-(s*ok).sum(1,keepdim=True)/n)*ok
    z=z/((z.square().sum(1,keepdim=True)/n)+1e-10).sqrt()
    with torch.no_grad():
        low=z.min(1,keepdim=True).values-3
        high=z.max(1,keepdim=True).values+3
        for _ in range(25):
            c=(low+high)*.5
            larger=(torch.sigmoid((z-c)/tau)*ok).sum(1,keepdim=True)>k
            low=torch.where(larger,c,low)
            high=torch.where(larger,high,c)
        w=torch.sigmoid((z-c)/tau)*ok
        jac=w*(1-w)
        jac=jac/jac.sum(1,keepdim=True).clamp_min(1e-8)
    c=c+((z-z.detach())*jac).sum(1,keepdim=True)
    return torch.sigmoid((z-c)/tau)*ok/k

def criterion(s,ok,y,r,loss,turn=0.,offset=0):
    if turn and len(s)>1:
        w=softweights(s,ok)
        penalty=turn*F.relu((w[1:]-w[:-1]).abs().sum(-1).mean()*.5-.30).square()
    else: penalty=0
    s=s[offset:]
    mask=torch.isfinite(y)&ok[offset:]
    y=y.nan_to_num()
    def mse(target):
        return (((s-target)**2*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()
    if loss=='mse': val=mse(r.nan_to_num())
    elif loss=='rank': val=mse(y)
    elif loss=='ic': val=1-corr(s,r,mask).mean()
    elif loss=='softic':
        a=torch.sigmoid((s[:,:,None]-s[:,None,:])/.03)
        val=1-corr((a*mask[:,None]).sum(2),y,mask).mean()
    elif loss=='mixic': val=mse(y)+.05*(1-corr(s,r,mask).mean())
    elif loss in ('pair','mix','all'):
        keep=(y[:,:,None]>y[:,None,:])&mask[:,None,:]&mask[:,:,None]
        pair=(F.softplus(s[:,None,:]-s[:,:,None])*keep).sum((1,2))/keep.sum((1,2)).clamp_min(1)
        val=pair.mean() if loss=='pair' else mse(y)+.1*pair.mean()
        if loss=='all': val=val+.05*(1-corr(s,r,mask).mean())
    else: raise ValueError(loss)
    return val+penalty

def predict(feed,m,ids,micro,b=5,record=False):
    m.eval()
    scores=[]; exposures=[]
    for lo in range(0,len(ids),b):
        sel=ids[lo:lo+b]
        with torch.no_grad():
            val=batch(feed,m,sel,micro,inspect=record)
        if record:
            val,h=val
            exposures.append(h.half().cpu().numpy())
        scores.append(val.cpu().numpy())
    s=np.where(feed.d.valid[ids],np.concatenate(scores),np.nan)
    assert np.array_equal(np.isfinite(s),feed.d.valid[ids])
    return (s,np.concatenate(exposures)) if record else s

def run(a):
    path=run_dir(a.name)
    if (OUT/'decision.json').is_file() and (path/'setup.json').exists():
        raise RuntimeError('This experiment is frozen. Train in a fresh output directory.')
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_float32_matmul_precision('high')
    d=Data()
    feed=Feed(d)
    train=d.period(a.fold,True)
    valid=d.period(a.fold)
    assert a.fold in (2023,2024,2025) and train[-1]+2<valid[0]
    net=Ranker(a.arch).cuda()
    decay=[p for p in net.parameters() if p.ndim>1]
    opt=torch.optim.AdamW([{'params':decay,'weight_decay':.01},
        {'params':[p for p in net.parameters() if p.ndim<=1],'weight_decay':0}],lr=.0001,fused=True)
    path.mkdir(exist_ok=True,parents=True)
    cfg=vars(a).copy()
    cfg.update(nparams=sum(p.numel() for p in net.parameters()),ntrain=len(train),nvalid=len(valid))
    print(path,cfg,flush=True)
    manifest=path/'setup.json'
    if manifest.exists():
        old=json.loads(manifest.read_text())
        assert all(cfg[k]==old[k] for k in old if k not in ('epochs','resume','micro'))
    manifest.write_text(json.dumps(cfg,indent=2))
    def log(**x):
        row=json.dumps(x,allow_nan=False)
        print(row,flush=True)
        with (path/'events.jsonl').open('a') as f: print(row,file=f)
    step=0
    start=1
    resume=path/'resume.pt'
    if a.resume and resume.exists():
        c=torch.load(resume,weights_only=True)
        net.load_state_dict(c['net'])
        opt.load_state_dict(c['opt'])
        step,start=c['step'],c['epoch']+1
        torch.cuda.set_rng_state(c['rng'])
    for epoch in range(start,a.epochs+1):
        net.train()
        starttime=time.perf_counter()
        losses=[]
        torch.cuda.reset_peak_memory_stats()
        for b,lo in enumerate(range(0,len(train),a.dates)):
            ix=train[lo:lo+a.dates]
            off=int(a.turn>0 and lo>0)
            ids=train[lo-off:lo+len(ix)]
            y=gpu(d.target[ix])
            r=gpu(d.y[ix]).float()
            def loss(s,ok): return criterion(s,ok,y,r,a.loss,a.turn,off)
            opt.zero_grad(set_to_none=True)
            l=batch(feed,net,ids,a.micro,loss)
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            step+=1
            for g in opt.param_groups:g['lr']=1e-5+9e-5*min(step/100,1.)
            opt.step()
            losses.append(float(l))
            if b%20==0 or b==2:
                log(epoch=epoch,step=step,days=lo+len(ix),loss=float(np.mean(losses)),grad=float(norm),
                    elapsed=round(time.perf_counter()-starttime,2),peak_MB=round(torch.cuda.max_memory_allocated()/1e6))
        torch.save(net.state_dict(),path/f'e{epoch}.pt')
        s=predict(feed,net,valid,a.micro)
        np.save(path/f'val{epoch}.npy',s)
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),step=step,epoch=epoch,
                        rng=torch.cuda.get_rng_state()),path/'next.pt')
        (path/'next.pt').replace(resume)
        log(complete=epoch,elapsed=time.perf_counter()-starttime,train=float(np.mean(losses)),
            val=float(np.nanmean((s-d.target[valid])**2)))
    print('DONE',a.name)

def parse():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    for k,v in dict(arch='base',loss='rank',turn=0.,dates=5,epochs=30,seed=317,fold=2025,micro=64).items():
        p.add_argument('--'+k,default=v,type=type(v))
    p.add_argument('--resume',action='store_true')
    return p.parse_args()
if __name__=='__main__': run(parse())
