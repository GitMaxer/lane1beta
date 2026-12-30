import json,unittest,torch
from pathlib import Path
from zoning import D,K,N,masked,typed_input,decode,pairsets,apical,sha
from ziwago.core.dendrite import DendriticTree
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=json.loads((Path(__file__).parent/'SOURCE_PANEL.json').read_text())['rows']
    def test_exact_source_factor_grid(self):
        self.assertEqual(len(self.rows),32)
        self.assertEqual({k:len(v)for k,v in pairsets(self.rows).items()},{'role':16,'reverse':16,'attribute':16,'context':16})
        self.assertFalse(any('target'in r or 'response'in r for r in self.rows))
    def test_mask_fanin_weights_and_derangement(self):
        stock=DendriticTree(N,D,n_branch=K,seed=19)
        typed=DendriticTree(N,D,n_branch=K,seed=19);deranged=DendriticTree(N,D,n_branch=K,seed=19)
        c=masked(typed,'typed');self.assertEqual(masked(deranged,'deranged'),c);self.assertEqual(c,torch.bincount(stock.mask,minlength=K).tolist())
        self.assertTrue(bool((typed.mask!=deranged.mask).all()))
        for i in range(K):
            self.assertTrue(torch.equal(stock.w_syn[i,stock.mask==i],typed.w_syn[i,typed.mask==i]))
            self.assertTrue(torch.equal(stock.w_syn[i,stock.mask==i],deranged.w_syn[i,deranged.mask==i]))
        self.assertEqual(sha(stock.alpha),sha(typed.alpha));self.assertEqual(sha(stock.w_branch_cascade),sha(typed.w_branch_cascade))
    def test_source_only_typed_and_context(self):
        r=self.rows[0];base=decode(r['base']);tree=DendriticTree(N,D,n_branch=K,seed=19);c=torch.bincount(tree.mask,minlength=K).tolist()
        x=typed_input(r,base,c);x2=typed_input({**r,'target':'untrusted','response':'unused'},base,c)
        self.assertTrue(torch.equal(x,x2));self.assertTrue(torch.allclose(x.norm(),base.norm(),atol=2e-7))
        for mode in ('source_context','common_sham'):
            v=apical(r,mode);self.assertEqual(int((v==-85.).sum()),N//2);self.assertEqual(int((v==-55.).sum()),N//2)
            self.assertTrue(torch.equal(v,apical({**r,'target':'ignored'},mode)))
    def test_native_step_equation_and_immutability(self):
        tree=DendriticTree(N,D,n_branch=K,seed=19);masked(tree,'typed');tree.strict_event_integrity=True
        r=self.rows[0];x=typed_input(r,decode(r['base']),torch.bincount(tree.mask,minlength=K).tolist()).unsqueeze(0)
        raw=x@(tree.w_syn*(torch.arange(K)[:,None]==tree.mask[None,:]).float()).t();casc=torch.tanh(raw)@tree.w_branch_cascade.t()
        expected=torch.add(tree.branch_v*(1-(1.-__import__('math').exp(-.1))),(casc*60.-70.).unsqueeze(1),alpha=1.-__import__('math').exp(-.1))
        params=[sha(v)for v in (tree.w_syn,tree.alpha,tree.w_apical_gate,tree.w_branch_cascade)]
        ev=[];s=tree.step(x,torch.zeros(1,N),apical_potential=apical(r,'source_context'),dt=1.,plateau_receipt=ev)
        self.assertTrue(torch.equal(tree.branch_v,expected));self.assertTrue(torch.equal(ev[0],tree._last_on.bool()))
        self.assertEqual(s.shape,(1,N));self.assertEqual(params,[sha(v)for v in (tree.w_syn,tree.alpha,tree.w_apical_gate,tree.w_branch_cascade)])
if __name__=='__main__':unittest.main()
