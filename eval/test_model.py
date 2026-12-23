import unittest
import numpy as np
import torch
import pandas as pd
from eval.account import Costs,select,orders,bands,lots,Account,METRICS
from model.sequence import Branch,Ranker
from train.run import criterion, softweights
from train.panel import ranks,Data

class TestModel(unittest.TestCase):
    def test_mask_and_future(self):
        d=Data()
        for yr in (2023,2024,2025):
            self.assertLess(d.period(yr,True)[-1]+2,d.period(yr)[0])
            self.assertTrue(np.all(d.years[d.period(yr)+2]==yr))
        self.assertTrue(np.array_equal(np.isfinite(d.target[:-2]),d.valid[:-2]&d.valid[1:-1]&d.valid[2:]))
        self.assertEqual(d.price.shape[-1],174)
        self.assertEqual(d.cs.shape[-1],620)

    def test_rank(self):
        x=np.array([[2.,1.,3.,3.,np.nan]])
        np.testing.assert_allclose(ranks(x,np.isfinite(x)),[[-1/3,-1,2/3,2/3,np.nan]])
        f=pd.DataFrame({k:[2,1,3] for k in METRICS})
        f['epoch']=[1,2,3]
        self.assertEqual(select(f).iloc[0].epoch,3)
        self.assertEqual(select(f).iloc[0].score,1)

    def test_limits(self):
        codes=np.array(['000001','688888','300123','601012','000002'])
        age=np.array([80]*4+[2])
        up,down=bands(pd.Timestamp('2025-03-03'),codes,np.array([0,0,0,1,0]),age,
                  np.ones(5)*10,np.array([11.,8.,11.,10.5,12.]))
        np.testing.assert_array_equal(up,[1,0,0,1,0])
        np.testing.assert_array_equal(down,[0,1,0,0,0])
        np.testing.assert_array_equal(lots(np.array([199,199,201,201]),np.array([0,1,0,1])),[100,0,200,201])

    def test_account(self):
        c=Costs()
        day=pd.Timestamp('2025-03-03')
        f=c.charge(np.array([-1e5,1e5,0.]),day)
        np.testing.assert_allclose(f,[126,76,0])
        z=np.zeros(20,bool)
        pos=z.astype(float);pos[2]=1e4
        sell=~z;sell[2]=False
        buy=~z;buy[-1]=False
        after,cash,trade,fee,target=orders(pos,1e5,np.ones(20)*10,~z,np.arange(20),buy,sell,z,z,c,day)
        self.assertEqual(after[-1],0)
        self.assertEqual(after[2],pos[2])
        self.assertGreater(after[-2],0)
        self.assertAlmostEqual(after.sum()+cash+fee.sum(),110000)

    def test_turn(self):
        s=torch.randn(6,30,requires_grad=True)
        ok=torch.ones_like(s,dtype=torch.bool)
        ok[:3,-1]=False
        w=softweights(s,ok)
        torch.testing.assert_close(w.sum(-1),torch.ones(6),rtol=1e-4,atol=1e-4)
        self.assertEqual(w[0,-1],0.)
        for k in ('rank','mse','ic','softic','pair','mix','mixic','all'):
            targets=torch.randn_like(s[1:]);targets[0,0]=float('nan')
            l=criterion(s,ok,targets,targets,k,.1,1)
            g=torch.autograd.grad(l,s)[0]
            self.assertTrue(torch.isfinite(g).all())

    def test_causal(self):
        torch.manual_seed(9)
        m=Branch(7).eval()
        # Overlap two decisions and then change only day 8.
        x=torch.randn(2,8,174);x[...,84:168]=1
        v=torch.ones(2,8,dtype=torch.bool)
        f=torch.randn(4,13,6);f[...,3:]=1
        ids=torch.arange(13)[None].expand(4,-1)
        q=torch.arange(4)
        hist=torch.ones(2,9,9,dtype=torch.long)
        with torch.no_grad():
            s=m(x,v,f,ids,q,hist,2,'base')
            x[:,-1]+=100
            hist[:,-1]=2
            z=m(x,v,f,ids,q,hist,2,'base')
            torch.testing.assert_close(s[0],z[0])
            self.assertGreater(float((s[1]-z[1]).abs().max()),0.)

    def test_permutation(self):
        m=Ranker().eval()
        xs=[torch.randn(2,7,64) for _ in range(4)]
        cs=torch.randn(2,7,620)
        ok=torch.ones(2,7,dtype=torch.bool);ok[:,2]=False
        perm=torch.randperm(7)
        with torch.no_grad():
            a=m(xs,cs,ok)
            b=m([x[:,perm] for x in xs],cs[:,perm],ok[:,perm])
            torch.testing.assert_close(a[:,perm],b,rtol=1e-4,atol=2e-5)
            for x in xs:x[:,2]=100
            torch.testing.assert_close(a,m(xs,cs,ok))
if __name__=='__main__':unittest.main()
