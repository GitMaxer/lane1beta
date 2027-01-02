import os,unittest,pickle
from unittest.mock import patch
from . import navigation_clarification_followup as followup_module
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .navigation_clarification import AuthorizedQuestion,ClarificationBudget
from .navigation_clarification_followup import (ClarificationResponse,issue_clarification_session,followup_clarification)
from .test_navigation_clarification import fixture,actual_inventory,actual_branches,oracle,verify_tree

def three_context_fixture(c,seed,n=8,kind='random'):
    w,i,nav,menu=fixture(c,seed,n,'many_roles' if kind=='hard_binary' else kind)
    byrole={q.role:('scope','detail','aux')[j%3] for j,q in enumerate(menu)}
    facts=tuple(replace(f,scope=byrole[f.role],obj='v'+str(int(f.obj[1:])%2) if kind=='hard_binary' else f.obj) if f.role in byrole else f for f in w.facts)
    x=c.Map(dict(w.entities),w.roles,facts)
    i=replace(i,request=replace(i.request,generation=x.version,expected_scope_version=x.scope_versions['scope']))
    nav=replace(nav,generation=x.version)
    menu=tuple(AuthorizedQuestion(byrole[q.role],x.scope_versions.get(byrole[q.role],''),q.role,q.source_group) for q in menu)
    return x,i,nav,menu

def revise_case(c,w,i,nav,menu,prior,kind,seed):
    asked=prior.tree.question_index;p=prior.partitions[asked]
    branch=max(p.observed_branches,key=lambda b:(len(b.conditional_candidates),b.value))
    receipt=next(e.id for o in p.observations if o.status=='observed' and branch.value in o.values
                 for e in o.current_edges if e.object==branch.value and (p.question.source_group is None or e.source==p.question.source_group))
    response_value=branch.value;receipt_ids=(receipt,);old_question=p.question
    x=w;newmenu=menu;newnav=nav
    # Select an authorized *other* context, distinct from navigation and asked
    # scope, and an actual currently matching observation within the branch.
    other=[]
    for j,z in enumerate(menu):
        if j==asked or z.context in (i.request.context,old_question.context):continue
        for obs in prior.partitions[j].observations:
            if (obs.subject in branch.conditional_candidates)==(kind=='outside_branch_change') or obs.status!='observed':continue
            for e in obs.current_edges:
                if z.source_group is None or e.source==z.source_group:other.append((j,obs,e))
    if kind in ('other_duplicate','other_changed','other_conflict','outside_branch_change'):
        if kind=='other_conflict':other=[o for o in other if w.schema[o[2].predicate].functional]
        if not other:raise AssertionError('fixture needs distinct authorized context and observed branch slot')
        j,obs,e=other[0]
        if kind=='other_duplicate':x=w.revise(add=(c.Fact(f'new-{seed}',e.context,e.subject,e.predicate,e.object,'extra-source'),))
        elif kind in ('other_changed','outside_branch_change'):x=w.revise(retract=(e.id,),add=(c.Fact(f'new-{seed}',e.context,e.subject,e.predicate,'v15',e.source),))
        else:x=w.revise(add=(c.Fact(f'new-{seed}',e.context,e.subject,e.predicate,'v15','other-conflict'),))
    elif kind=='asked_scope':
        e=next(e for o in p.observations for e in o.current_edges if e.id==receipt)
        x=w.revise(add=(c.Fact(f'new-{seed}',e.context,e.subject,e.predicate,e.object,'extra-source'),))
    elif kind=='schema_changed':
        roles=tuple(replace(r,functional=not r.functional) if r.name=='head' else r for r in w.roles)
        x=c.Map(dict(w.entities),roles,w.facts)
    elif kind=='head_revision':
        s=prior.tree.candidates[0];e=w.lookup('scope',s,'head')[0]
        x=w.revise(add=(c.Fact(f'new-{seed}','scope',s,'head',e.obj,'extra-source'),))
    else:
        x=w.revise(add=(c.Fact(f'new-{seed}','unrelated','d0','head','v1','other-context'),))
    # Every current navigation and authorized question pin explicitly rebound
    # by the synthetic caller. Response retains exact originally asked scope.
    ni=replace(i,request=replace(i.request,generation=x.version,expected_scope_version=x.scope_versions['scope']))
    newnav=replace(nav,generation=x.version)
    newmenu=tuple(replace(z,scope_version=x.scope_versions.get(z.context,'')) for z in menu)
    if kind=='candidate_changed':
        removed=prior.tree.candidates[-1]
        newnav=replace(newnav,candidates=tuple(z for z in newnav.candidates if z.subject!=removed))
    if kind=='score_changed':
        target=next(z.subject for z in nav.candidates if z.subject in prior.tree.candidates and z.vector!=i.request.cue)
        newnav=replace(newnav,candidates=tuple(replace(z,vector=i.request.cue) if z.subject==target else z for z in newnav.candidates))
    if kind=='wrong_value_receipt':
        receipt_ids=(next(e.id for o in p.observations if o.status=='observed' for e in o.current_edges
                          if e.object!=branch.value and (p.question.source_group is None or e.source==p.question.source_group)),)
    if kind=='menu_source':
        newmenu=tuple(replace(z,source_group='new-authorized-source') if j==asked else z for j,z in enumerate(newmenu))
    if kind=='bad_receipt':receipt_ids=('not-current-receipt',)
    if kind=='no_receipt':receipt_ids=()
    if kind=='unknown_response':response_value='not-current-observed-value';receipt_ids=()
    generation=w.version if kind=='stale_generation' else x.version
    response=ClarificationResponse(old_question,generation,response_value,receipt_ids)
    return x,ni,newnav,newmenu,response

class TestFollowup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def case(self,kind='unrelated',method='reuse',fixture_kind='random'):
        w,i,n,m=three_context_fixture(self.c,29377,8,fixture_kind);tok=object()
        issued=issue_clarification_session(self.b,w,i,n,menu=m,token=tok,total_work_units=1000000,retain_structure=method=='reuse')
        self.assertIsNotNone(issued.session,issued.result.reason)
        x,ni,nn,nm,r=revise_case(self.c,w,i,n,m,issued.result,kind,997)
        result=followup_clarification(issued.session,self.b,x,ni,nn,menu=nm,response=r,token=tok,total_work_units=1000000,method=method)
        self.assertTrue(result.final_current_pin_verified,result.reason)
        self.assertEqual(verify_tree(x,nm,result.tree),result.conditional_worst_remaining)
        self.assertFalse(result.identity_verified or result.write_permitted or result.execution_permitted)
        return w,i,n,m,issued,x,ni,nn,nm,r,result,tok
    def test_exact_reuse_unrelated_revision_and_current_receipt(self):
        *_,r,tok=self.case()
        self.assertEqual(r.status,'conditional_structure_reused');self.assertTrue(r.response_receipts_verified)
        self.assertTrue(r.response_currently_observed);self.assertLess(len(r.conditional_candidates),len(r.initial_candidates))
        self.assertEqual(r.verified_response_partition.unanswered_candidates,r.initial_candidates)
        self.assertIn(r.conditional_candidates,[b.conditional_candidates for b in r.verified_response_partition.observed_branches])
        self.assertTrue(all(e.version==r.navigation.read.generation for p in r.current_partitions for o in p.observations for e in o.current_edges))
    def test_other_scope_provenance_change_same_semantics(self):
        *_,r,tok=self.case('other_duplicate')
        self.assertTrue(r.reused_structure);self.assertTrue(r.response_receipts_verified)
        self.assertTrue(any(e.id=='new-997' for p in r.current_partitions for o in p.observations for e in o.current_edges))
    def test_outside_conditioned_branch_change_safe_reuse(self):
        *_,r,tok=self.case('outside_branch_change')
        self.assertTrue(r.response_currently_observed);self.assertTrue(r.reused_structure)
    def test_other_scope_semantics_change_replans_conditioned(self):
        for kind in ('other_changed','other_conflict'):
            *_,r,tok=self.case(kind)
            self.assertEqual(r.status,'conditional_replanned');self.assertFalse(r.reused_structure);self.assertTrue(r.response_currently_observed)
    def test_stale_changed_and_unknown_responses_replan_full(self):
        for kind in ('asked_scope','head_revision','schema_changed','stale_generation','bad_receipt','unknown_response','candidate_changed','score_changed','wrong_value_receipt','menu_source'):
            *_,r,tok=self.case(kind)
            self.assertEqual(r.status,'full_current_replanned',(kind,r.response_status))
            self.assertFalse(r.response_currently_observed or r.reused_structure or r.response_receipts_verified)
            self.assertEqual(r.initial_candidates,r.conditional_candidates)
    def test_fresh_comparator_and_no_receipt(self):
        *_,a,tok=self.case('no_receipt')
        *_,b,tok=self.case('no_receipt','fresh')
        self.assertTrue(a.response_currently_observed);self.assertFalse(a.response_receipts_verified)
        self.assertEqual(a.conditional_candidates,b.conditional_candidates)
        self.assertEqual(a.conditional_worst_remaining,b.conditional_worst_remaining)
        self.assertFalse(b.reused_structure)
    def test_foreign_token_nonserializable_and_one_use(self):
        w,i,n,m,issued,x,ni,nn,nm,response,r,tok=self.case()
        a=followup_clarification(issued.session,self.b,x,ni,nn,menu=nm,response=response,token=tok,total_work_units=1000000)
        self.assertEqual(a.status,'refused')
        with self.assertRaises(TypeError):pickle.dumps(issued.session)


    def test_no_silent_repin_of_changed_asked_question(self):
        w,i,n,m=three_context_fixture(self.c,29377);tok=object()
        issued=issue_clarification_session(self.b,w,i,n,menu=m,token=tok,total_work_units=1000000)
        x,ni,nn,nm,response=revise_case(self.c,w,i,n,m,issued.result,'asked_scope',881)
        # Even a supplied new current scope pin is not the previously asked
        # exact question. It must trigger current full replanning first.
        response=replace(response,question=nm[issued.result.tree.question_index])
        r=followup_clarification(issued.session,self.b,x,ni,nn,menu=nm,response=response,token=tok,total_work_units=1000000)
        self.assertEqual(r.status,'full_current_replanned')
        self.assertFalse(r.response_currently_observed or r.reused_structure)
    def test_full_current_answer_partition_omission_refused(self):
        w,i,n,m=three_context_fixture(self.c,29377);tok=object()
        issued=issue_clarification_session(self.b,w,i,n,menu=m,token=tok,total_work_units=1000000)
        x,ni,nn,nm,response=revise_case(self.c,w,i,n,m,issued.result,'unrelated',881)
        asked=issued.result.tree.question_index;original=followup_module._menu_views
        def tamper(*args):
            parts,pins=original(*args);p=parts[asked]
            branches=tuple(replace(b,conditional_candidates=b.conditional_candidates[:-1]) if b.value==response.value else b for b in p.observed_branches)
            return parts[:asked]+(replace(p,observed_branches=branches),)+parts[asked+1:],pins
        with patch.object(followup_module,'_menu_views',tamper):
            r=followup_clarification(issued.session,self.b,x,ni,nn,menu=nm,response=response,token=tok,total_work_units=1000000)
        self.assertEqual(r.status,'refused')
        self.assertIsNone(r.tree);self.assertFalse(r.response_currently_observed)
    def test_budget_and_current_candidate_truncation(self):
        for cap in (0,1,1000,10000):
            w,i,n,m=three_context_fixture(self.c,29377);tok=object()
            issued=issue_clarification_session(self.b,w,i,n,menu=m,token=tok,total_work_units=1000000)
            x,ni,nn,nm,response=revise_case(self.c,w,i,n,m,issued.result,'unrelated',881)
            r=followup_clarification(issued.session,self.b,x,ni,nn,menu=nm,response=response,token=tok,total_work_units=cap)
            self.assertLessEqual(r.work_units,cap);self.assertIsNone(r.tree)
        w,i,n,m=three_context_fixture(self.c,29377);tok=object()
        issued=issue_clarification_session(self.b,w,i,n,menu=m,token=tok,total_work_units=1000000)
        x,ni,nn,nm,response=revise_case(self.c,w,i,n,m,issued.result,'unrelated',881)
        r=followup_clarification(issued.session,self.b,x,replace(ni,max_seeds=1),nn,menu=nm,response=response,token=tok,total_work_units=1000000)
        self.assertEqual(r.status,'unqualified');self.assertIsNone(r.tree)

if __name__=='__main__':unittest.main()
