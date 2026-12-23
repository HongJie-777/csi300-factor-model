"""Exact full-day gradients with stock chunks. All dates in a step share weights."""
import numpy as np
import torch
from torch.nn import functional as F
from model.sequence import Ranker,SCALES
from train.panel import Data
import time
dev='cuda'
def gpu(a):
    return torch.as_tensor(np.ascontiguousarray(a),device=dev)

class Feed:
    def __init__(self,data):
        self.d=data
        self.p=gpu(data.price)
        self.f=gpu(data.report)
        self.fields=gpu(data.field)
        self.q=gpu(data.quarter)
        self.v=gpu(data.valid)
    def block(self,ids,cols,L):
        start=int(ids[0])-L+1
        days=np.arange(start-1,int(ids[-1])+1)
        h=self.d.history[np.maximum(0,days),cols].copy()
        h[days<0]=0
        unique,inv=np.unique(np.r_[0,h.ravel()],return_inverse=True)
        pos=gpu(unique)
        day=gpu(days[1:])
        ok=self.v[day.clamp_min(0),cols]&(day[:,None]>=0)
        p=self.p[day.clamp_min(0),cols].transpose(0,1).contiguous()
        return (p,ok.T,self.f[pos],self.fields[pos],self.q[pos],
                gpu(inv[1:].reshape(h.shape).transpose(1,0,2)),len(ids))

def batch(feed,model,ids,micro=8,loss=None,inspect=False):
    if not np.all(np.diff(ids)==1): raise ValueError('dates must be consecutive')
    d=feed.d
    blocks=[]
    allh=[]
    with torch.no_grad(),torch.autocast(dev,torch.bfloat16):
        for i,op in enumerate(model.branches):
            parts=[]
            for lo in range(0,len(d.codes),micro):
                cols=slice(lo,lo+micro)
                arg=feed.block(ids,cols,op.window)
                if loss: blocks.append((i,cols,torch.cuda.get_rng_state()))
                parts.append(op(*arg,model.mode))
            allh.append(torch.cat(parts,1).float())
    state=[h.requires_grad_(loss is not None) for h in allh]
    ok=feed.v[gpu(ids)]
    # Keep score sorting, stock attention and loss in float32.
    cs=gpu(d.cs[ids]).float()/30000
    with torch.set_grad_enabled(loss is not None):
        out=model(state,cs,ok,inspect)
        if loss is None: return out
        l=loss(out,ok)
        l.backward()
    resume=torch.cuda.get_rng_state()
    for i,cols,rng in blocks:
        op=model.branches[i]
        arg=feed.block(ids,cols,op.window)
        torch.cuda.set_rng_state(rng)
        with torch.autocast(dev,torch.bfloat16):
            z=op(*arg,model.mode)
        z.backward(state[i].grad[:,cols])
    torch.cuda.set_rng_state(resume)
    return l.detach()

def probe():
    import sys
    data=Data()
    feed=Feed(data)
    model=Ranker().cuda()
    print('total',sum(p.numel() for p in model.parameters()),'dates',data.dates[[0,-1]])
    for micro in map(int,sys.argv[1:] or [8]):
        for op in reversed(model.branches):
            torch.cuda.reset_peak_memory_stats()
            arg=feed.block(np.arange(720,725),slice(0,micro),op.window)
            start=time.perf_counter()
            with torch.autocast('cuda',torch.bfloat16):
                y=op(*arg,model.mode)
            y.float().square().mean().backward()
            torch.cuda.synchronize()
            print(micro,op.window,y.shape,float(y.detach().std()),'sec',time.perf_counter()-start,
                  'peak MB',torch.cuda.max_memory_allocated()/1e6,'grad',float(torch.nn.utils.clip_grad_norm_(op.parameters(),1)),flush=True)
            model.zero_grad(set_to_none=True)
if __name__=='__main__': probe()
