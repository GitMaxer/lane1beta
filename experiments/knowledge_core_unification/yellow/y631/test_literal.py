import unittest,copy
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.test_epoch import fixture
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,validate
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,propose,transition
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack,unpack,deliver
from .literal import projected_literal,_positions,SOURCE_TOL
SAFE=(True,)*4

def synthetic(near_boundary=True,events=True):
 q,m,tt=fixture(63101);g=choose(q.packet.h()>0,(7,)*4,SAFE,active_cap=2);cc,p=build(q,m,g,tt,dose=.05,budget_multiple=1.);s=start(p,20);l=begin(q,m,20,p.budget,p.scale);mp=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);z=next(j for j,bs in enumerate(p.batches) if bs);d=propose(p,s,SAFE,(z,),'correct');de=deliver(d['targets'][z],np.zeros(p.width[z],'f4'));ds=[None]*4;ds[z]=de;rb=[None]*4;want=unpack(de['realized'])[list(p.electrodes[z])].astype('f8')*np.asarray(p.gains[z]);pos=_positions(mp);b=p.batches[z][0];ob=[(int(pos[z,k][0]),int(pos[z,k][1]),z,int(kb)) for k,kb in zip(b.positions,b.branches,strict=True)];read=want.copy()
 if near_boundary:read[ob[0][3]]+=p.branch_tol*.9
 sp=np.zeros((4,1,128),'f4');src=np.full((1,128),-1,'i8')
 if events:sp[z,0,z]=1;src[0,z]=z;rb[z]=read.tolist()
 _,r=transition(p,s,d,ds,dict(tick=s.next_tick,active=[z,next(j for j in range(4) if j!=z)],spikes=pack(sp),source=pack(src)),rb);return q,m,l,p,s,r,ob
class Test(unittest.TestCase):
 def test_branch_qualified_but_literal_error_negative_control(self):
  q,m,l,p,s,r,ob=synthetic();self.assertTrue(any(r['qualified']));z=ob[0][2];want=unpack(r['deliveries'][z]['realized'])[list(p.electrodes[z])].astype('f8')*np.asarray(p.gains[z]);self.assertLessEqual(np.max(abs(np.asarray(r['readback'][z])-want)),p.branch_tol);v=projected_literal(q,m,l,p,s,r,ob,digest('synthetic preview only'));self.assertEqual(v['status'],'literal_preview_projection_refused');self.assertFalse(v['literal_projection_eligible']);self.assertGreater(v['projected_max_new_error'],SOURCE_TOL);self.assertEqual(v['actual_fact_count'],0);self.assertFalse(v['actual_ledger_write']);self.assertFalse(v['physical_authority']);self.assertFalse(v['custody_authority']);self.assertEqual(validate(q,m,l)[1].sum(),0)
 def test_numeric_literal_eligible_projection_not_actual_append(self):
  q,m,l,p,s,r,ob=synthetic(False);self.assertTrue(any(r['qualified']));v=projected_literal(q,m,l,p,s,r,ob,digest('synthetic preview only'));self.assertTrue(v['literal_projection_eligible']);self.assertLessEqual(v['projected_max_new_error'],SOURCE_TOL);self.assertEqual(v['projected_literal_count'],len(ob));self.assertEqual(v['actual_fact_count'],0);self.assertFalse(v['actual_ledger_write']);self.assertEqual(validate(q,m,l)[1].sum(),0)
 def test_no_branch_event_and_incomplete_obligations_refuse(self):
  q,m,l,p,s,r,ob=synthetic(False,events=False);v=projected_literal(q,m,l,p,s,r,ob,digest('synthetic no event'));self.assertEqual(v['status'],'preview_branch_event_or_support_refused');self.assertEqual(v['projected_literal_count'],0);self.assertFalse(v['literal_projection_eligible']);
  with self.assertRaises(ValueError):projected_literal(q,m,l,p,s,r,ob[:-1],digest('missing literal'))
  with self.assertRaises(ValueError):projected_literal(q,m,l,p,s,r,ob+[ob[0]],digest('duplicate literal'))
 def test_stale_clock_and_wrong_physical_index(self):
  q,m,l,p,s,r,ob=synthetic(False);x=copy.deepcopy(r);x['decision']['tick']+=1
  with self.assertRaises(ValueError):projected_literal(q,m,l,p,s,x,ob,digest('stale tick'))
  bad=copy.deepcopy(ob);i,j,z,k=bad[0];bad[0]=(i,j,z,len(p.gains[z]))
  with self.assertRaises(ValueError):projected_literal(q,m,l,p,s,r,bad,digest('wrong branch'))
 def test_portable_actual_archive_projection_summary(self):
  import json
  from pathlib import Path
  from experiments.knowledge_core_unification.yellow.y485.online import digest
  a=json.loads(Path(__file__).with_name('summary.json').read_text());sha=a.pop('sha');self.assertEqual(digest(a),sha);self.assertEqual(a['actual_ordinary_qualified_previews'],32);self.assertEqual(a['actual_ordinary_projected_bytes_match_later_commits'],32);self.assertEqual(a['actual_typed_projected_preview_count'],1);self.assertTrue(a['actual_typed_projected_bytes_match_later_commit']);self.assertEqual(a['earlier_fixed_typed_preview']['old_observed_count'],12);self.assertFalse(a['synthetic_counterexample']['literal_projection_eligible']);self.assertFalse(a['actual_ledger_write']);self.assertFalse(a['physical_authority']);self.assertEqual(a['additional_native_ticks'],0)
if __name__=='__main__':unittest.main()
