import os,sys,unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).parent))
import initialize as q
from ziwago.core.dendrite import DendriticTree
class Contract(unittest.TestCase):
    def test_exact_row_budget(self):
        a=DendriticTree(64,64,seed=19).alpha
        for p in q.MAPS:
            b,c=q.balanced(a,p)
            self.assertTrue(torch.equal(a.sort(-1).values,b.sort(-1).values))
            self.assertTrue(torch.equal(a.sort(-1).values.double().square().sum(-1),b.sort(-1).values.double().square().sum(-1)))
            self.assertEqual(int(c.sum()),64*7);self.assertLessEqual(int(c.max()-c.min()),1)
        p=q.MAPS[3];b,_=q.balanced(a,p);c,_=q.balanced(a,tuple((i+1)%7 for i in p))
        self.assertTrue(torch.equal(b.roll(1,dims=-1),c))
    @staticmethod
    def snap(r=.1,v=.2,a=.2,c=.01,sat=0.,plateau=0.):
        return dict(metrics={k:{'mean_relative_distance':x}for k,x in zip((*q.SEM,'context'),(r,v,a,c))},saturation=sat,plateau=plateau)
    def test_fit_guard_and_tie(self):
        rows=[dict(family='FIT',rank_map=list(p),snaps={'4':self.snap(),'32':self.snap()})for p in q.MAPS]
        self.assertIs(q.choose(rows),rows[0]);rows[3]['family']='HELD'
        with self.assertRaises(ValueError):q.choose(rows)
    def test_nuisance_gate_fails_despite_raw_gain(self):
        ref=dict(snaps={t:self.snap()for t in ('4','32')})
        strong=dict(snaps={t:self.snap(.5,.5,.5,.01)for t in ('4','32')})
        winner=dict(snaps={t:self.snap(.6,.6,.6,.01)for t in ('4','32')})
        bad=dict(snaps={t:self.snap(.7,.7,.7,.02)for t in ('4','32')})
        tied=dict(snaps={t:self.snap(.5,.5,.5,.01)for t in ('4','32')})
        self.assertFalse(q.gate(winner,{'typed_native':ref,'strong':strong}))
        self.assertTrue(q.gate(bad,{'typed_native':ref,'strong':strong}))
        self.assertTrue(q.gate(tied,{'typed_native':ref,'strong':strong}))
    def test_upstream_exact_native_component(self):
        # Uses fixed archived source panel, same role-typed inputs for both alpha arrangements.
        import json
        p=Path(os.environ['P71_DIR']);sys.path.insert(0,str(p));import zoning as z
        rows=json.loads((p/'SOURCE_PANEL.json').read_text())['rows'];groups=q.partition(rows,z.pairsets(rows));g=groups['FIT'];rr=[rows[i]for i in g['ids']]
        counts=torch.bincount(DendriticTree(64,64,seed=19).mask,minlength=7).tolist()
        xx=torch.stack([z.typed_input(r,z.decode(r['base']),counts)for r in rr])
        ref=q.run(z,rr,xx,g['pairs'],19,'typed')
        perm=q.run(z,rr,xx,g['pairs'],19,'typed',q.MAPS[3])
        self.assertEqual(ref['init']['row_multiset_sha'],perm['init']['row_multiset_sha'])
        self.assertEqual(ref['init']['W_sha'],perm['init']['W_sha'])
        for t in ('4','32'):
            self.assertEqual(ref['snaps'][t]['upstream'],perm['snaps'][t]['upstream'])
            self.assertNotEqual(ref['snaps'][t]['soma_sha'],perm['snaps'][t]['soma_sha'])
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);unittest.main()
