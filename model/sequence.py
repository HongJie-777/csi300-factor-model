"""Four independent price and statement encoders for daily stock selection."""

import torch
from torch import nn
from torch.nn import functional as F

SCALES=(7,14,30,100)
D=64

def split(x,h=4):
    return x.unflatten(-1,(h,-1)).transpose(-2,-3)

def merge(x):
    return x.transpose(-2,-3).flatten(-2)

def attention(q,k,v,mask=None,causal=False):
    return merge(F.scaled_dot_product_attention(split(q),split(k),split(v),mask,
                                              is_causal=causal))

class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(D,D)
        self.kv=nn.Linear(D,2*D)
        self.o=nn.Linear(D,D)

    def forward(self,q,x,mask=None,causal=False):
        return self.o(attention(self.q(q),*self.kv(x).chunk(2,-1),mask,causal))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(D)
        self.attn=Attn()
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,D))
        self.drop=nn.Dropout(.1)

    def forward(self,x,mask=None):
        y=self.norm(x)
        x=x+self.drop(self.attn(y,y,mask))
        return x+self.drop(self.ff(x))

class Fields(nn.Module):
    """No bucketing of numeric values. Each view contributes directly to Q, K, V.
    Omitted (missing) fields are exactly equivalent to a key padding mask.
    """
    def __init__(self,n,views,num):
        super().__init__()
        self.direct=nn.Linear(views,64,bias=False)
        self.field=nn.Parameter(torch.randn(n,64)*.15)
        self.views=nn.Linear(views,192,bias=False)
        self.ids=nn.Linear(64,192)
        self.out=nn.Linear(64,64)
        self.pool=Attn()
        self.query=nn.Parameter(torch.randn(num,64)*.5)
        self.skip=nn.Linear(n,64,bias=False)
        self.norm=nn.LayerNorm(D)
        self.n=n

    def forward(self,x,ids=None,full=True):
        m=x[...,3 if ids is not None else 2].bool()
        if ids is None:
            pos=self.field
            raw=x[...,0]
        else:
            pos=self.field[ids]
            raw=x.new_zeros(len(x),self.n).scatter(1,ids,x[...,0])
        skip=self.skip(raw)
        z=self.direct(x)+pos.to(skip.dtype)
        mask=m[:,None,None,:]
        if full:
            q,k,v=(self.views(x)+self.ids(pos)).chunk(3,-1)
            z=z+self.out(attention(q,k,v,mask))
        z=self.norm(z)
        h=self.pool(self.query.expand(len(x),-1,-1),z,mask)+skip[:,None]
        return h*m.any(-1)[:,None,None]

class Memory(nn.Module):
    """At step s the PP, PF, FP read is restricted to [0,s), FF uses the
    nine reports that were public before s. Current filings enter current tokens."""
    def __init__(self):
        super().__init__()
        self.routes=nn.ModuleList(Attn() for _ in range(4))
        self.merge=Block()
        self.pool=Attn()
        self.gru=nn.GRUCell(128,64)
        self.query=nn.Linear(128,64)

    def forward(self,e,banks,fpointer,valid,mode):
        b,t,d=e.shape
        if mode=='gru':
            q=e.new_zeros(b,d)
            for i in range(t):
                q=torch.where(valid[:,i,None],self.gru(torch.cat([e[:,i],torch.zeros_like(q)],1).float(),q.float()),q)
            return q
        # Project memories once. All report addresses refer to an as-of snapshot.
        kv=[m.kv(x).chunk(2,-1) for m,x in zip(self.routes,banks)]
        h=e.new_zeros(b,d)
        allh=[]
        for i in range(t):
            query=self.query(torch.cat([e[:,i],h],-1)).unsqueeze(1)
            read=[]
            for j,(a,(k,v)) in enumerate(zip(self.routes,kv)):
                if j==1:
                    prev=fpointer[:,i]
                    fmask=prev.gt(0).repeat_interleave(8,1)
                    z=attention(a.q(query),k[prev].flatten(1,2),v[prev].flatten(1,2),fmask[:,None,None])
                elif i>0:
                    mask=valid[:,:i].repeat_interleave(k.size(2),1)
                    z=attention(a.q(query),k[:,:i].flatten(1,2),v[:,:i].flatten(1,2),mask[:,None,None])
                else:
                    read.append(torch.zeros_like(query))
                    continue
                read.append(a.o(z))
            z=self.merge(torch.cat(read,1))
            u=self.pool(query,z).squeeze(1)
            inp=torch.cat([e[:,i],u],-1).float()
            new=self.gru(inp,h.float())
            h=torch.where(valid[:,i,None],new,h)
        return h

class Branch(nn.Module):
    def __init__(self,window):
        super().__init__()
        self.window=window
        self.p=Fields(42,4,4)
        self.f=Fields(578,6,8)
        self.event=nn.Linear(6,64)
        self.quarter=nn.Embedding(5,64,padding_idx=0)
        self.day=nn.Parameter(torch.zeros(window,64))
        self.age=nn.Parameter(torch.randn(9,64)*.02)
        self.pp=Attn()
        self.ff=Attn()
        self.pf=Attn()
        self.fp=Attn()
        self.memory=Memory()
        self.today=nn.Sequential(nn.Linear(64*4,64),nn.LayerNorm(64),nn.GELU())

    def forward(self,x,valid,filing,field,quarter,ptr,nd,mode):
        # stock-major. Reuse time-independent tokens across the overlapping decision dates.
        n,l,_=x.shape
        t=self.window
        if mode=='no_macro':
            x=x.clone()
            for k in range(4): x[:,:,42*k+37:42*(k+1)]=0
            x[:,:,-5:]=0
        p=self.p(x[:,:,:168].reshape(n*l,4,42).transpose(1,2)).reshape(n,l,4,64)
        p=p+self.event(x[:,:,168:])[:,:,None,:]
        f=self.f(filing,field,mode!='no_field')+self.quarter(quarter)[:,None]
        f=f*(quarter>0)[:,None,None]
        if mode=='no_finance': f=f*0
        # Use all available fields in each quarter, then attend across reports.
        # A new report can only contextualize against earlier visible quarters.
        hist=ptr[:,1:]
        current=hist[:,:,-1]
        fs=f.mean(1)[hist]+self.age.to(f.dtype)
        context=self.ff(f.mean(1)[current].reshape(n*l,1,64),fs.reshape(n*l,9,64),
                        hist.reshape(n*l,1,1,9)>0).reshape(n,l,1,64)
        fin=(f[current]+context)*(current>0)[:,:,None,None]
        def win(a):
            return a.unfold(1,t,1).movedim(-1,2).flatten(0,1)
        p=win(p)+self.day.to(p.dtype)[None,:,None]
        ok=win(valid)
        fin=win(fin)
        prior=win(ptr[:,:-1])
        b=p.size(0)
        mask=torch.ones(t,t,dtype=torch.bool,device=x.device).tril()[None,None]&ok[:,None,None,:]
        mean=p.mean(2)
        pp=p+self.pp(mean,mean,mask).unsqueeze(2)
        if mode=='no_cross':
            pf,fp=pp,fin
        else:
            pf=pp+self.pf(pp.flatten(0,1),fin.flatten(0,1)).view(b,t,4,64)
            fp=fin+self.fp(fin.flatten(0,1),pp.flatten(0,1)).view(b,t,8,64)
        e=self.today(torch.cat([a.mean(2) for a in (pp,fin,pf,fp)],-1))
        h=self.memory(e,(pp,f,pf,fp),prior,ok,mode)
        return h.reshape(n,nd,64).transpose(0,1)

class Stock(nn.Module):
    def __init__(self):
        super().__init__()
        self.cs=nn.Linear(620,64)
        self.peer=Attn()
        self.market=Attn()
        self.token=nn.Parameter(torch.randn(1,1,64)*.2)
        self.film=nn.Linear(64,128)
        self.mix=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64))
        self.norm=nn.LayerNorm(64)

    def forward(self,h,cs,mask,mode):
        z=h+self.cs(cs) if mode!='no_cs' else h
        if mode=='no_stock': return z
        u=self.norm(z)
        other=mask[:,None,None,:]&~torch.eye(mask.size(1),device=h.device,dtype=torch.bool)
        r=self.peer(u,u,other)
        v=self.peer.o(self.peer.kv(u).chunk(2,-1)[1])
        y=self.mix(torch.cat((z,r,v-r,v*r),-1))
        if mode!='no_market':
            m=self.market(self.token.expand(len(h),1,64),u,mask[:,None,None,:])
            a,b=self.film(m).chunk(2,-1)
            y=y*(1+a)+b
        return z+y

class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.ModuleList(nn.Linear(64,64) for _ in SCALES)
        self.out=nn.ModuleList(nn.Linear(64,64) for _ in SCALES)
        self.gate=nn.ModuleList(nn.Linear(128,64) for _ in SCALES)
        self.scale=nn.Parameter(torch.randn(4,64)*.02)
        self.block=Block()

    def forward(self,x):
        f=torch.stack([op(h) for op,h in zip(self.proj,x)],2)
        u=self.block((f+self.scale).flatten(0,1)).reshape_as(f)
        return [h+torch.sigmoid(g(torch.cat([h,z],-1)))*op(z)
                for h,z,g,op in zip(x,u.unbind(2),self.gate,self.out)]

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.dcn=nn.ModuleList(nn.Linear(256,256) for _ in range(2))
        self.deep=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64),nn.GELU())
        self.glu=nn.Sequential(nn.Linear(320,128),nn.GLU(),nn.Linear(64,1))

    def forward(self,x,mode):
        y=x
        if mode!='no_dcn':
            for layer in self.dcn: y=y+x*layer(y)
        return self.glu(torch.cat([y,self.deep(x)],-1)).squeeze(-1).float()

class Ranker(nn.Module):
    def __init__(self,mode='base'):
        super().__init__()
        self.mode=mode
        self.branches=nn.ModuleList(Branch(l) for l in SCALES)
        self.stocks=nn.ModuleList(Stock() for _ in SCALES)
        self.fuse=Fusion()
        self.head=Head()
        self.linear=nn.Linear(256,1)
        if mode=='O03': self.second=nn.ModuleList(Stock() for _ in SCALES)

    def forward(self,hs,cs,ok,inspect=False):
        if self.mode=='O02': hs=self.fuse(hs)
        y=[op(h,cs,ok,self.mode) for op,h in zip(self.stocks,hs)]
        z=y if self.mode in ('concat','O02') else self.fuse(y)
        if self.mode=='O03':
            z=[op(h,cs,ok,'no_cs') for op,h in zip(self.second,z)]
        x=torch.cat(z,-1)
        score=self.linear(x).squeeze(-1).float() if self.mode=='linear' else self.head(x,self.mode)
        score=score.masked_fill(~ok,0.)
        return (score,torch.stack(y,2)) if inspect else score
