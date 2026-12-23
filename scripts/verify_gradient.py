"""Check recomputation and date/stock packing on a real mini cross section."""
import torch
import numpy as np
from train.batch import Ranker, Feed, batch, Data, gpu
from train.run import criterion

def main():
    d=Data()
    d.codes=d.codes[:4]
    d.valid=d.valid[:,:4]
    d.cs=d.cs[:,:4]
    f=Feed(d)
    m=Ranker().cuda().train()
    ids=np.arange(600,602)
    y=gpu(d.target[ids,:4]);r=gpu(d.y[ids,:4]).float()
    def fn(s,ok):return criterion(s,ok,y,r,'rank')
    torch.manual_seed(95)
    rng=torch.cuda.get_rng_state()
    l=batch(f,m,ids,4,loss=fn)
    peek={n:p.grad.clone() for n,p in m.named_parameters() if p.grad is not None}
    torch.cuda.set_rng_state(rng)
    m.zero_grad(set_to_none=True)
    with torch.autocast('cuda',torch.bfloat16):
        h=[op(*f.block(ids,slice(0,4),op.window),m.mode).float() for op in m.branches]
    ok=f.v[gpu(ids)]
    direct=fn(m(h,gpu(d.cs[ids]).float()/30000,ok),ok)
    direct.backward()
    torch.testing.assert_close(l,direct)
    largest=0
    for n,p in m.named_parameters():
        if n in peek:
            largest=max(largest,(peek[n]-p.grad).abs().max().item())
            torch.testing.assert_close(peek[n],p.grad,rtol=.002,atol=1e-4,msg=n)
    with torch.no_grad():
        m.eval()
        full=batch(f,m,ids,4)
        pieces=batch(f,m,ids,2)
        torch.testing.assert_close(full,pieces,rtol=.01,atol=.002)
    print('PASS',len(peek),'tensors; max grad difference',largest,'prediction difference',float((full-pieces).abs().max()))
if __name__=='__main__': main()
