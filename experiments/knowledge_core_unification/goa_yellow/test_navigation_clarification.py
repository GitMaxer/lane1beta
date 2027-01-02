import os,random,math,unittest
from unittest.mock import patch
from . import navigation_clarification as clarification_module
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .extraction import GraphRequest,NavigationBatch,NavigationSeed,_vector
from .navigation_read import NavigationIntent
from .navigation_clarification import AuthorizedQuestion,ClarificationBudget,clarify_navigation

def fixture(c,seed,n=8,kind='random'):
    rng=random.Random(seed);q=_vector(tuple(rng.gauss(0,1) for _ in range(64)))
    def rotated(a):
        u=tuple(rng.gauss(0,1) for _ in q);d=math.fsum(x*y for x,y in zip(u,q));v=_vector(tuple(x-d*y for x,y in zip(u,q)))
        return tuple(a*x+math.sqrt(1-a*a)*y for x,y in zip(q,v))
    entities={f'v{j}':'V' for j in range(16)};roles=[c.Role('head','S','V',True)]
    facts=[];candidates=[];questions=[];nq=4 if kind=='trap' else 6 if kind!='many_roles' else 10
    perm=list(range(n));rng.shuffle(perm)
    for j in range(nq):
        role=f'r{j}';context='scope' if j%2==0 else 'detail';source='source-a' if kind in ('source_conflict','mixed') and j%2 else None
        roles.append(c.Role(role,'S','V',kind!='multivalue' or j%2==0));questions.append((context,role,source))
    for k in range(n):
        sub=f's{k}';entities[sub]='S';facts.append(c.Fact('head'+str(k),'scope',sub,'head','v0' if kind!='different_head' else f'v{k%3}','head-source'))
        candidates.append(NavigationSeed(sub,1,q if k%3==0 else rotated(.99)))
        for j,(context,role,source) in enumerate(questions):
            if kind=='trap':
                a=perm[k]%8
                # Strict greedy trap: balanced r0 leaves one group of four
                # with every other question's maximum branch >=3. Less
                # balanced r1 permits two different second questions <=2.
                patterns=((0,0,0,0,1,1,1,1),(0,0,0,1,1,1,1,1),(0,0,1,0,0,0,1,1),(0,0,0,0,0,1,1,2))
                values=[patterns[j][a]]
            elif kind=='same':values=[0]
            elif kind=='balanced':values=[(k//(2**(j%(max(1,(n-1).bit_length())))))%2]
            elif kind=='source_conflict':
                if j%3==0 and k%3==0:continue
                values=[(k+j)%3]
                if j%3==1 and k%4==0:values.append((values[0]+1)%3)
            elif kind=='multivalue' and j%2:
                values=list({rng.randrange(4),rng.randrange(4)})
            elif kind=='mixed' and rng.random()<.25:continue
            else:values=[rng.randrange(2+(j%3))]
            for t,value in enumerate(values):
                g='source-a' if (k+j)%3 or kind not in ('source_conflict','mixed') else 'source-b'
                if t:g='source-b'  # conflict must appear even if source-a filter
                facts.append(c.Fact(f'f{k}_{j}_{t}',context,sub,role,f'v{value}',g))
    for k in range(n*2):
        sub=f'd{k}';entities[sub]='S';facts.append(c.Fact('noise'+str(k),'scope',sub,'head','v1','noise'))
        candidates.append(NavigationSeed(sub,1,rotated(rng.uniform(-.6,.4))))
    rng.shuffle(candidates)
    w=c.Map(entities,tuple(roles),tuple(facts));req=GraphRequest('orange-owner',w.version,'scope',('head',),cue=q,min_score=.94,active_zones=(1,),expected_scope_version=w.scope_versions['scope'])
    intent=NavigationIntent(req,max_candidates=128,max_seeds=16)
    menu=tuple(AuthorizedQuestion(ctx,w.scope_versions.get(ctx,''),r,g) for ctx,r,g in questions)
    return w,intent,NavigationBatch(req.owner,w.version,req.context,tuple(candidates)),menu

def actual_inventory(w,menu,candidates):
    """Independent actual Map oracle, no producer partition/slot receipts."""
    inventory=[]
    for q in menu:
        d={};role=w.schema[q.role]
        for s in candidates:
            if w.entities.get(s)!=role.domain:d[s]=None;continue
            rows=w.lookup(q.context,s,q.role);values={f.obj for f in rows}
            if not values or role.functional and len(values)>1:d[s]=None;continue
            matching={f.obj for f in rows if q.source_group is None or f.source==q.source_group}
            d[s]=matching or None
        inventory.append(d)
    return tuple(inventory)

def actual_branches(inv,subjects):
    wildcard={s for s in subjects if inv[s] is None};values=set()
    for s in subjects:
        if inv[s] is not None:values.update(inv[s])
    return {v:frozenset(s for s in subjects if s in wildcard or v in inv[s]) for v in values}

def oracle(w,menu,candidates,depth):
    inv=actual_inventory(w,menu,candidates)
    # Independent exhaustive set recursion; no producer DP masks/state cache.
    def rec(subjects,remaining,d):
        best=len(subjects)
        if best<=1 or not remaining or d==0:return best
        for j in remaining:
            branches=actual_branches(inv[j],subjects)
            if branches:
                score=max(rec(s,tuple(k for k in remaining if k!=j),d-1) for s in branches.values())
                best=min(best,score)
        return best
    return rec(frozenset(candidates),tuple(range(len(menu))),depth)

def verify_tree(w,menu,tree):
    inv=actual_inventory(w,menu,tree.candidates)
    def rec(t,allowed):
        assert not t.identity_verified and t.abstain_candidates==t.candidates
        if t.question_index is None:return len(t.candidates)
        j=t.question_index;assert j in allowed
        branches=actual_branches(inv[j],set(t.candidates))
        assert set(branches)=={v for v,_ in t.observed_children}
        for v,child in t.observed_children:assert set(child.candidates)==branches[v]
        return max(rec(child,allowed-{j}) for _,child in t.observed_children)
    return rec(tree,set(range(len(menu))))

class TestClarification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
        if not p:raise unittest.SkipTest('actual pinned HKB required')
        cls.c=load_core(p);cls.b=bind_hkb_read(cls.c.read)
    def run_case(self,kind='random',method='exact',cap=200000,limits=ClarificationBudget(),n=8):
        w,i,nav,menu=fixture(self.c,29377,n,kind)
        r=clarify_navigation(self.b,w,i,nav,menu=menu,total_work_units=cap,method=method,limits=limits)
        return w,i,nav,menu,r
    def test_exact_oracle_and_actual_tree(self):
        for kind in ('random','balanced','same','source_conflict','multivalue','mixed','different_head','many_roles'):
            w,i,nav,menu,r=self.run_case(kind)
            self.assertTrue(r.final_current_pin_verified,r.reason);self.assertTrue(r.tree_independently_verified);self.assertEqual(len(r.tree.candidates),8)
            self.assertEqual(r.conditional_worst_remaining,oracle(w,menu,r.tree.candidates,3))
            self.assertEqual(verify_tree(w,menu,r.tree),r.conditional_worst_remaining)
            self.assertFalse(r.identity_verified or r.execution_permitted or r.write_permitted)
    def test_strong_greedy_and_role_order(self):
        w,i,n,m,a=self.run_case()
        for method in ('bounded_exact','greedy','role_order'):
            b=clarify_navigation(self.b,w,i,n,menu=m,total_work_units=200000,method=method)
            self.assertTrue(b.final_current_pin_verified);self.assertLessEqual(a.conditional_worst_remaining,b.conditional_worst_remaining)
            if method=='bounded_exact':self.assertEqual(a.conditional_worst_remaining,b.conditional_worst_remaining)

    def test_strict_greedy_trap_and_bounded_exact(self):
        w,i,n,m,a=self.run_case('trap',limits=ClarificationBudget(max_depth=2))
        b=clarify_navigation(self.b,w,i,n,menu=m,total_work_units=200000,method='greedy',limits=ClarificationBudget(max_depth=2))
        c=clarify_navigation(self.b,w,i,n,menu=m,total_work_units=200000,method='bounded_exact',limits=ClarificationBudget(max_depth=2))
        self.assertEqual(a.conditional_worst_remaining,2)
        self.assertEqual(c.conditional_worst_remaining,2)
        self.assertEqual(b.conditional_worst_remaining,3)
        self.assertEqual(verify_tree(w,m,c.tree),2)
    def test_no_informative_question_and_abstention(self):
        w,i,n,m,r=self.run_case('same')
        self.assertEqual(r.status,'no_informative_question');self.assertEqual(r.conditional_worst_remaining,8)
        self.assertIsNone(r.tree.question_index);self.assertEqual(r.tree.abstain_candidates,r.tree.candidates)
    def test_source_conflict_wildcard(self):
        w,i,n,m,r=self.run_case('source_conflict')
        observed=0
        for p in r.partitions:
            for o in p.observations:
                if o.status=='conflict':
                    observed+=1;self.assertFalse(o.values);self.assertGreaterEqual(len(o.current_edges),2)
                    self.assertIn(o.subject,p.unresolved_subjects)
                    for b in p.observed_branches:self.assertIn(o.subject,b.conditional_candidates)
        self.assertGreater(observed,0)


    def test_role_domain_mismatch_is_unresolved(self):
        w,i,n,m,_=self.run_case()
        x=self.c.Map(dict(w.entities),w.roles+(self.c.Role('wrong','V','V',True),),w.facts)
        i=replace(i,request=replace(i.request,generation=x.version,expected_scope_version=x.scope_versions['scope']))
        n=replace(n,generation=x.version)
        menu=(AuthorizedQuestion('scope',x.scope_versions['scope'],'wrong'),)
        r=clarify_navigation(self.b,x,i,n,menu=menu,total_work_units=200000)
        self.assertTrue(r.tree_independently_verified)
        self.assertEqual(r.status,'no_informative_question')
        self.assertEqual(len(r.partitions[0].unresolved_subjects),8)
        self.assertTrue(all(o.status=='role_domain_mismatch' and not o.current_edges for o in r.partitions[0].observations))
    def test_runtime_independent_tree_omission(self):
        w,i,n,m,a=self.run_case('balanced')
        original=clarification_module._Model.tree
        def omit(model,*args):
            node=original(model,*args)
            if args[0]==model.full and node.observed_children:
                return replace(node,observed_children=node.observed_children[:-1])
            return node
        with patch.object(clarification_module._Model,'tree',omit):
            r=clarify_navigation(self.b,w,i,n,menu=m,total_work_units=200000)
        self.assertEqual(r.status,'refused')
        self.assertFalse(r.tree_independently_verified)
        self.assertIsNone(r.tree)
        original_menu=clarification_module._menu_views
        def tamper(*args):
            p,pins=original_menu(*args)
            first=p[0];o=first.observations[0]
            modified=replace(o,status='missing',values=())
            return (replace(first,observations=(modified,)+first.observations[1:]),)+p[1:],pins
        with patch.object(clarification_module,'_menu_views',tamper):
            r=clarify_navigation(self.b,w,i,n,menu=m,total_work_units=200000)
        self.assertEqual(r.status,'refused')
        self.assertFalse(r.tree_independently_verified)
    def test_budget_stale_and_truncated_candidate_batch(self):
        w,i,n,m,a=self.run_case()
        for cap in (0,1,2000,10000,a.navigation.work_units+1,a.work_units-1):
            r=clarify_navigation(self.b,w,i,n,menu=m,total_work_units=cap)
            self.assertLessEqual(r.work_units,cap)
            if not r.final_current_pin_verified:self.assertIsNone(r.tree)
        r=clarify_navigation(self.b,w,replace(i,max_seeds=2),n,menu=m,total_work_units=200000)
        self.assertEqual(r.status,'unqualified');self.assertIsNone(r.tree)
        r=clarify_navigation(self.b,w,i,n,menu=(replace(m[0],scope_version='stale'),)+m[1:],total_work_units=200000)
        self.assertEqual(r.status,'refused')
        r=clarify_navigation(self.b,w,i,n,menu=m,total_work_units=200000,limits=ClarificationBudget(max_rows=1))
        self.assertEqual(r.status,'deferred');self.assertFalse(r.partitions)
        r=clarify_navigation(self.b,w,i,n,menu=m,total_work_units=200000,limits=ClarificationBudget(max_states=1))
        self.assertEqual(r.status,'deferred');self.assertIsNone(r.tree)
if __name__=='__main__':unittest.main()
