import unittest,torch
from align import relative,group_loss,dpo_objective
class Align(unittest.TestCase):
    def test_dpo(self):
        p=torch.tensor(1.,requires_grad=True);l,m=dpo_objective(p,p*0,p.detach(),torch.tensor(0.))
        self.assertEqual(float(m.detach()),0);l.backward();self.assertLess(p.grad.item(),0)
    def test_group(self):
        r=torch.tensor([0.,0.,1.,1.]);p=torch.zeros(4,2,requires_grad=True);m=torch.ones_like(p);l,k=group_loss(p,p.detach(),p.detach(),relative(r),m)
        l.backward();self.assertLess(p.grad[-1,0],0);self.assertGreater(p.grad[0,0],0);self.assertEqual(k.item(),0)
        self.assertTrue((relative(torch.ones(4))==0).all())
