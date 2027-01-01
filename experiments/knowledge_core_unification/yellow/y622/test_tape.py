import unittest,copy
import numpy as np
from experiments.knowledge_core_unification.yellow.y611.test_prior import pre,cur,raw,OWNER,ROOT
from experiments.knowledge_core_unification.yellow.y604.model import DIM
from experiments.knowledge_core_unification.yellow.y590.frontier import stamp
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y622.tape import MarkovTape
from experiments.knowledge_core_unification.yellow.y622.run import compare,PHASES

def tape():return MarkovTape(np.zeros(55),np.ones((7,6)),np.zeros(DIM),20)
def panel(status='complete_nominal_proposal_panel'):
 return stamp(dict(status=status,tick=21,safe=[True]*4,requested=[3],requested_coordinates=4,requested_facts_sha='literal',candidates=[dict(zone=z,requested=[3],current_mass_units=100+z,physical_authority=False) for z in range(4)],physical_authority=False))
def sh(active,ev):
 r=raw(active=active,ev=ev);return dict(scope=r['resource']['scope'],raw=r,sha=digest(r),physical_authority=False)
def actual_setup(t,ev=(1,)):
 n=t.nominate_shortlist(pre(),panel(),cur(),2);a,b=n['ordered'];za,zb=a['selected']['zone'],b['selected']['zone'];rt=(zb,next(z for z in range(4) if z not in (za,zb)));shadow=sh(rt,(zb,));v=raw(active=rt,ev=tuple(z for z in ev if z in rt),sub=(zb,));proof=stamp(dict(nomination_sha=b['sha'],qualified=True,candidate_preview_sha=digest(v),physical_authority=False,actual_commit_required=True));attempts=[dict(zone=za,nomination_sha=a['sha'],status='route_unavailable'),dict(zone=zb,nomination_sha=b['sha'],status='preview_qualified',proof=proof,candidate_sha=digest(v))];cust=stamp(dict(physical_authority=False,actual_receipt_sha=digest(v['receipt']),full_requested=True,actual_added_count=4,actual_added_sha='literal',actual_spent=[b['selected']['current_mass_units'],2**22]));return n,attempts,shadow,v,cust
class Tape(unittest.TestCase):
 def test_no_current_label_before_commit_and_wrong_custody(self):
  t=tape();old=t.pin();n,a,s,v,c=actual_setup(t);self.assertEqual(t.pin(),old)
  with self.assertRaises(ValueError):t.nominate_shortlist(pre(),panel(),cur(),1)
  bad=stamp({**{k:x for k,x in c.items() if k!='sha'},'actual_added_sha':'wrong'})
  with self.assertRaises(ValueError):t.advance_shortlist_after_commit(n,a,s,v,digest(v),bad)
  self.assertEqual(t.pin(),old);upd=t.advance_shortlist_after_commit(n,a,s,v,digest(v),c);self.assertEqual(upd['selected_order'],1);self.assertNotEqual(t.pin(),old);self.assertFalse(upd['treated_events_used_for_training'])
  with self.assertRaises(ValueError):t.advance_shortlist_after_commit(n,a,s,v,digest(v),c)
 def test_treated_label_difference_not_model_update(self):
  a=tape();b=tape();n,at,s,v,c=actual_setup(a,(1,));m,bt,u,w,d=actual_setup(b,(2,));p=a.advance_shortlist_after_commit(n,at,s,v,digest(v),c);q=b.advance_shortlist_after_commit(m,bt,u,w,digest(w),d);self.assertEqual(a.pin(),b.pin());self.assertNotEqual(p['committed_treated_event'],q['committed_treated_event']);self.assertEqual(p['stock_event'],q['stock_event'])
 def test_unknown_panel_no_drive(self):
  t=tape();n=t.nominate_shortlist(pre(),panel('bounded_search_unknown_no_nomination'),cur(),2);self.assertEqual(n['ordered'],[]);s=sh((0,1),(1,));c=stamp(dict(physical_authority=False,actual_receipt_sha=digest(s['raw']['receipt']),actual_added_count=0,actual_spent=[0,1]));u=t.advance_shortlist_after_commit(n,[],s,s['raw'],s['sha'],c);self.assertEqual(u['kind'],'actual_committed_stock_shadow_label');self.assertEqual(t.last_tick,21)
 def test_strict_cost_gate(self):
  def arm(status,n,dose,tonic):return dict(status=status,counts={k:(n if k=='committed' else 0) for k in PHASES},source_commits=1,nomination_count=1,alternate_attempts=1,alternate_success=1,final_ledger=dict(spent=dose),actual_tonic_spent=tonic)
  a=arm('qualified_complete_field',8,[3,4],10);b=arm('qualified_complete_field',6,[1,2],9);self.assertTrue(compare(a,b)['strict_full_route_benefit']);b['actual_tonic_spent']=11;self.assertFalse(compare(a,b)['strict_full_route_benefit']);b['status']='global_absolute_horizon_refusal';r=compare(a,b);self.assertTrue(r['completion_regression']);self.assertFalse(r['both_complete_cost_comparison']);self.assertNotIn('double_actual_branch',r)
if __name__=='__main__':unittest.main()
