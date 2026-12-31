"""Actual native DendriticTree tests: seven branches, no mock physiology."""
import sys,unittest,copy,json
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]))
from ziwago.core.dendrite import DendriticTree
from ziwago.core.dendritic_binding import BranchProfile,BranchBinding,current_binding
from role_binding import training_atlas,RoleAtlas,RoleRow
torch.set_num_threads(1)

def profile(i=None):
    s=tuple(1. if i is None or j==i else 0. for j in range(7))
    return BranchProfile("a"*64,"b"*64,s,tuple(v!=0 for v in s))
def tree():return DendriticTree(16,64,seed=9199)
def input_(t):return torch.randn(1,t.d,generator=torch.Generator().manual_seed(74))*.6,torch.zeros(1,t.n)
def step(t):return t.step(*input_(t),apical_potential=torch.full((1,t.n),-60.))
def eq(t,u):
    return all(torch.equal(getattr(t,k),getattr(u,k)) for k in ("branch_v","plateau","bap_time","_last_branch_act","_last_on","_last_somatic_pred","w_syn","alpha","w_apical_gate"))
class Tests(unittest.TestCase):
    def test_all_physical_branches(self):
        for j in range(7):
            a,b=tree(),tree()
            c=BranchBinding((b,),profile(j),mode="typed",grant=True)
            with c.activate():step(b)
            step(a)
            if j==6:
                self.assertEqual(c.receipts[0]["shift"],[0.]*7)
                self.assertTrue(eq(a,b))
                with c.activate():step(b)
                step(a)
            receipt=c.receipts[-1];delta=(b._last_branch_act-a._last_branch_act).abs().mean((0,1))
            self.assertGreater(receipt["shift"][j],0);self.assertGreater(float(delta[j]),1e-6)
            self.assertTrue(all(v==0 for k,v in enumerate(receipt["shift"]) if k!=j))
            # On this fixed no-plateau input, other branch drives must remain
            # exactly untouched at the intervention step.
            self.assertTrue(torch.equal(delta[torch.arange(7)!=j],torch.zeros(6)))
    def test_disabled_bits_exact(self):
        for m,g in (("typed",False),("stock",True)):
            a,b=tree(),tree();c=BranchBinding((b,),profile(),mode=m,grant=g)
            with c.activate():y=step(b)
            self.assertTrue(torch.equal(y,step(a)));self.assertTrue(eq(a,b))
    def test_sham_and_opposite(self):
        p=profile(1);rs=[]
        for m in ("typed","sham","opposite"):
            t=tree();c=BranchBinding((t,),p,mode=m,grant=True)
            with c.activate():step(t)
            rs.append(c.receipts[0]["shift"])
        self.assertEqual(rs[0][1],6.)
        self.assertEqual(rs[1][4],6.)
        self.assertEqual(rs[2][1],-6.)
        self.assertEqual(len(set(sum(abs(v) for v in r) for r in rs)),1)
    def test_scope_and_nested_reset(self):
        a,b=tree(),tree();c=BranchBinding((a,),profile(),mode="typed",grant=True)
        other=BranchBinding((b,),profile(),mode="typed",grant=True)
        with c.activate():
            self.assertIs(current_binding(a),c);self.assertIsNone(current_binding(b))
            with other.activate():self.assertIsNone(current_binding(a));step(b)
            self.assertIs(current_binding(a),c);step(a)
        self.assertIsNone(current_binding(a));self.assertEqual(len(c.receipts),1)
    def test_silence_no_shift(self):
        t=tree();c=BranchBinding((t,),profile(),mode="typed",grant=True)
        with c.activate():
            t.step(torch.zeros(1,t.d),torch.zeros(1,t.n));step(t)
        self.assertEqual(c.receipts[0]["shift"],[0.]*7);self.assertEqual(c.receipts[1]["shift"][6],0.)
    def test_new_context_d7_unbound(self):
        t=tree();a=BranchBinding((t,),profile(6),mode="typed",grant=True);b=BranchBinding((t,),profile(6),mode="typed",grant=True)
        with a.activate():step(t);step(t)
        with b.activate():step(t)
        self.assertGreater(a.receipts[1]["shift"][6],0.);self.assertEqual(b.receipts[0]["shift"][6],0.)
    def test_invalid_profiles(self):
        for p in (BranchProfile("x"*64,"b"*64,(0.,)*7,(False,)*7),
                  BranchProfile("a"*64,"b"*64,(1.,)*7,(False,)*7),
                  BranchProfile("a"*64,"b"*64,(0.,)*6,(False,)*6)):
            with self.assertRaises(ValueError):BranchBinding((tree(),),p,mode="typed",grant=True)
    def test_roles_order_and_utf8(self):
        a=training_atlas()
        for raw,y,agent,receiver in (("Нора passed a parcel to Sam. Who gave it?",1,"Нора","Sam"),("Sam passed a parcel to Нора. Who received it?",-1,"Sam","Нора"),("A gift left Alba for Ken. Identify the giver.",1,"Alba","Ken")):
            r=a.bind(raw);self.assertEqual(r["direction"],y)
            parts={k:raw.encode()[x:z].decode() for k,x,z in r["spans"]}
            self.assertEqual((parts["agent"],parts["recipient"]),(agent,receiver))
        self.assertIsNone(a.bind("Perhaps Nora gave a parcel to Sam."))
    def test_abort_no_context_leak(self):
        t=tree();c=BranchBinding((t,),profile(),mode="typed",grant=True)
        with self.assertRaises(ValueError):
            with c.activate():t.step(torch.zeros(1,63),torch.zeros(1,t.n))
        self.assertIsNone(current_binding(t));self.assertEqual(c.receipts,[]);self.assertEqual(c.trace,{})
if __name__=="__main__":unittest.main(verbosity=2)
