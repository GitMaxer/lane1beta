"""Actual pinned fixture provider and current typed shadow, adversarial gates."""
import os,unittest
from pathlib import Path
from dataclasses import replace,asdict
try:
    from .typed_voi_advisory import advise_current_fixture_voi,FEATURE_GRANT
    from .fixture_voi_action_menu import issue_fixture_action_menu,RequestedSlot
    from .benchmark_proofs_hkb import load_core
    from .hkb_direct import bind_hkb_read
    from .law_catalog import caller_catalog_pin
    from .proofs import Query
    from .frozen_voi_shadow_guard import load_frozen_guarded
    from . import fixture_voi_action_menu as fm
except ImportError:
    from typed_voi_advisory import advise_current_fixture_voi,FEATURE_GRANT
    from fixture_voi_action_menu import issue_fixture_action_menu,RequestedSlot
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin
    from experiments.knowledge_core_unification.goa_yellow.proofs import Query
    from frozen_voi_shadow_guard import load_frozen_guarded
    import fixture_voi_action_menu as fm
HERE=Path(__file__).parent
OWNER='typed-fixture-owner';S='held';F1='fit1';F2='fit2'
class Typed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get('GOA_HKB_CORE_PATH')
        if not path:raise unittest.SkipTest('authorized pinned actual HKB core required')
        cls.h=load_core(path);cls.b=bind_hkb_read(cls.h.read);cls.policy=load_frozen_guarded(HERE/'U16_FROZEN_SWITCH_POLICY.json')
    def make(self,zero=False):
        h=self.h
        ent={x:'node' for x in ('s','u','v','m','n','z','x','y')}|{'day':'flag','night':'flag','other':'flag'}
        roles=tuple(h.Role(p,'node','node',True) for p in ('a','b','h'))+(h.Role('mode','node','flag',True),)
        common=[h.Fact('u.g',S,'u','mode','day','u/guard'),h.Fact('v.g',S,'v','mode','night','v/guard'),h.Fact('v.b',S,'v','b','n','v/body'),h.Fact('n.a',S,'n','a','z','n/body'),h.Fact('m.b',S,'m','b','z','m/body')]
        if not zero:common.append(h.Fact('s.a',S,'s','a','m','s/body'))
        srcs=[]
        for scope in (F1,F2):
            for i,(p,obj) in enumerate((('a','m'),('b','n'),('h','z'),('mode','day'),('a','m'))):
                # Distinct exact sources; fixture fit pins only, no empirical authority.
                src=f'{scope}/src{i}';srcs.append(src)
                common.append(h.Fact(f'{scope}/row{i}',scope,'x' if i!=4 else 'y',p,obj,src))
        current=h.Map(ent,roles,tuple(common))
        held=(h.Fact('s.g',S,'s','mode','night','s/guard'),h.Fact('u.a',S,'u','a','m','u/body'))
        if zero:held+=(h.Fact('s.a',S,'s','a','m','s/body'),)
        provider=current.revise(add=held)
        fits=tuple((s,current.scope_versions[s]) for s in (F1,F2));sources=tuple(sorted(srcs))
        laws=(h.Law('daylaw',('a','b'),'h',guard=('mode','day'),sources=sources,fit_versions=fits),
              h.Law('nightlaw',('b','a'),'h',guard=('mode','night'),sources=sources,fit_versions=fits))
        pin,fee=caller_catalog_pin(self.b,current,laws,owner=OWNER,context=S)
        qs=tuple(Query(s,'h') for s in ('s','u','v'))
        req=(RequestedSlot('s','mode','flag'),RequestedSlot('u','a','node'))
        return current,provider,laws,pin,qs,req,frozenset(f.key for f in held)
    def issue(self,w,provider,req,keys,**kw):
        base=dict(owner=OWNER,generation=w.version,context=S,scope_version=w.scope_versions[S],requested=req,withheld_keys=keys,budget=4096);base.update(kw)
        return issue_fixture_action_menu(self.b,w,provider,**base)
    def call(self,w,laws,pin,qs,a,**kw):
        args=dict(pin=pin,laws=laws,queries=qs,menu_authority=a,policy_bytes=self.policy,budget=8192,mode='filtered_frozen');args.update(kw)
        return advise_current_fixture_voi(self.b,w,**args)
    def test_exact_current_switch_without_provider_outcome(self):
        w,p,ls,pin,qs,req,keys=self.make();a=self.issue(w,p,req,keys)
        self.assertEqual(a.status,'advertised')
        before=w.version;x=self.call(w,ls,pin,qs,a.authority)
        self.assertEqual(x.status,'qualified_frozen_advisory')
        self.assertTrue(x.switched);self.assertEqual((x.baseline_index,x.suggested_index),(0,1))
        self.assertEqual((x.offer.subject,x.offer.predicate,x.offer.target_type),('u','a','node'))
        self.assertEqual([f.guard_paths for f in x.features],[1,0])
        self.assertTrue(x.actual_current_demand_checked and x.fixture_availability_advertised)
        self.assertFalse(any((x.source_authority,x.execution_permitted,x.hkb_write_permitted,x.future_observation_verified,x.external_action_performed,x.native_authority,x.production_admitted)))
        self.assertEqual(w.version,before);self.assertEqual(w.lookup(S,'u','a'),())
        self.assertLessEqual(x.work,x.budget)
        self.assertEqual(x.producer_issue_work,a.work)
        # Provider capability carries no future row value or source/row key.
        self.assertFalse(hasattr(a.authority,'provider'))
        self.assertEqual(set(vars(a.authority.menu.offers[0])),{'subject','predicate','target_type','quote'})
    def test_proven_zero_guard_filtered_and_static_or_learn(self):
        w,p,ls,pin,qs,req,keys=self.make(True);a=self.issue(w,p,req,keys)
        for mode in ('filtered_static','filtered_frozen'):
            x=self.call(w,ls,pin,qs,a.authority,mode=mode)
            self.assertEqual(x.status,'qualified_static_advisory');self.assertEqual(x.features[0].upper,0)
            self.assertEqual((x.baseline_index,x.suggested_index),(1,1));self.assertFalse(x.switched)
    def test_bounded_work_and_no_partial_authority(self):
        w,p,ls,pin,qs,req,keys=self.make();a=self.issue(w,p,req,keys)
        for cap in (0,1,16,45,128,512,1024,1800,2048,2300,4096,8192):
            z=self.call(w,ls,pin,qs,a.authority,budget=cap)
            self.assertLessEqual(z.work,cap)
            if not z.actual_current_demand_checked:
                self.assertIsNone(z.offer);self.assertIsNone(z.suggested_index);self.assertEqual(z.features,())
            else:self.assertEqual(z.suggested_index,1)
        full=self.call(w,ls,pin,qs,a.authority)
        c=full.cost
        self.assertLessEqual(c.cheap_features+c.rich_features+c.bound_features+c.selection,FEATURE_GRANT)
        self.assertGreater(c.independent_demand,0);self.assertGreater(c.policy_validation,0)
        self.assertEqual(full.accounted_adapter_plus_fixture_issue_work,full.work+a.work)
    def test_unavailable_partial_extra_or_raw_menu_refused(self):
        w,p,ls,pin,qs,req,keys=self.make(True)
        unavailable=self.issue(w,w,req,keys)
        self.assertEqual(unavailable.status,'unavailable');self.assertIsNone(unavailable.authority)
        good=self.issue(w,p,req,keys);self.assertEqual(good.status,'advertised')
        partial=self.issue(w,p,req[:1],keys);self.assertEqual(partial.status,'advertised')
        extra=self.issue(w,p,req+(RequestedSlot('s','a','node'),),keys);self.assertEqual(extra.status,'advertised')
        for a in (None,{'offers':req},partial.authority,extra.authority):
            x=self.call(w,ls,pin,qs,a);self.assertFalse(x.actual_current_demand_checked);self.assertIsNone(x.offer);self.assertEqual(x.features,())
        wrong=self.issue(w,p,(RequestedSlot('v','b','node'),),keys);self.assertEqual(wrong.status,'refused')
        unauthorized=self.issue(w,p,req,frozenset());self.assertEqual(unauthorized.status,'unavailable')
        # Menu issued as one current object, exact sanitized receipt tamper rejected.
        object.__setattr__(good.authority,'_menu',replace(good.authority.menu,offers=(replace(good.authority.menu.offers[0],quote=1),)))
        self.assertEqual(self.call(w,ls,pin,qs,good.authority).status,'refused')
    def test_stale_foreign_catalog_and_unseen_shapes(self):
        w,p,ls,pin,qs,req,keys=self.make();a=self.issue(w,p,req,keys).authority
        badpin=replace(pin,catalog_digest='0'*64)
        for x in (self.call(w,ls,badpin,qs,a),self.call(w,ls[:1],pin,qs,a),self.call(w,ls,pin,qs[:2],a),self.call(w,ls,pin,(qs[0],qs[0],qs[2]),a),self.call(w,ls,pin,qs,a,mode='auto'),self.call(w,ls,pin,qs,a,policy_bytes=self.policy+b' ')):
            self.assertFalse(x.actual_current_demand_checked);self.assertIsNone(x.offer)
        nw=w.revise(add=(self.h.Fact('bg','other','x','a','m','background'),))
        np,pc=caller_catalog_pin(self.b,nw,ls,owner=OWNER,context=S)
        self.assertEqual(self.call(nw,ls,np,qs,a).status,'refused') # current scope same, generation/identity replaced
        fb=bind_hkb_read(self.h.read)
        x=advise_current_fixture_voi(fb,w,pin=pin,laws=ls,queries=qs,menu_authority=a,policy_bytes=self.policy,budget=8192,mode='filtered_frozen')
        self.assertEqual(x.status,'refused')
    def test_detached_copy_and_issue_work_tamper_refused(self):
        w,p,ls,pin,qs,req,keys=self.make()
        a=self.issue(w,p,req,keys).authority
        copy=fm.FixtureMenuAuthority(fm._TOKEN,self.b,w,a.menu,a.issue_work)
        self.assertEqual(self.call(w,ls,pin,qs,copy).status,'refused')
        object.__setattr__(a,'_work',1)
        self.assertEqual(self.call(w,ls,pin,qs,a).status,'refused')
    def test_external_hidden_outcome_not_a_feature_or_authority(self):
        w,p,ls,pin,qs,req,keys=self.make()
        alt=p.revise(retract=('s.g','u.a'),add=(self.h.Fact('s.g',S,'s','mode','day','different/guard/source'),self.h.Fact('u.a',S,'u','a','n','different/body/source')))
        a=self.issue(w,p,req,keys);b=self.issue(w,alt,req,keys)
        self.assertEqual(a.status,b.status);self.assertEqual(a.authority.menu,b.authority.menu)
        x=self.call(w,ls,pin,qs,a.authority);y=self.call(w,ls,pin,qs,b.authority)
        self.assertEqual(x,y)
        self.assertFalse(x.future_observation_verified or x.source_authority)
    def test_actual_all_zero_and_empty_current_menu_abstain(self):
        w,p,ls,pin,qs,req,keys=self.make(True)
        nw=w.revise(add=(p.records['u.a'],));np,pc=caller_catalog_pin(self.b,nw,ls,owner=OWNER,context=S)
        issue=self.issue(nw,p,req[:1],keys-{'u.a'})
        for mode in ('filtered_static','filtered_frozen'):
            x=self.call(nw,ls,np,qs,issue.authority,mode=mode)
            self.assertEqual(x.status,'qualified_no_action')
            self.assertEqual(x.features[0].upper,0);self.assertIsNone(x.offer)
        # Three conditional endpoints; no authorized missing body/guard slot.
        nn=nw.revise(add=(self.h.Fact('s.g',S,'s','mode','day','observed/guard'),p.records['s.a']))
        pp,pc=caller_catalog_pin(self.b,nn,ls,owner=OWNER,context=S)
        empty=self.issue(nn,p,(),frozenset())
        y=self.call(nn,ls,pp,qs,empty.authority)
        self.assertEqual(y.status,'qualified_no_action');self.assertEqual(y.features,());self.assertIsNone(y.offer)
    def test_live_capability_registry_does_not_retain_worlds(self):
        import gc
        gc.collect();n=len(fm._ISSUED)
        w,p,ls,pin,qs,req,keys=self.make()
        a=self.issue(w,p,req,keys);self.assertEqual(len(fm._ISSUED),n+1)
        del a,w,p,ls,pin,qs,req,keys;gc.collect()
        self.assertEqual(len(fm._ISSUED),n)
    def test_issuer_cap_and_mode_range(self):
        w,p,ls,pin,qs,req,keys=self.make()
        for cap in (0,1,16,32):
            a=self.issue(w,p,req,keys,budget=cap);self.assertLessEqual(a.work,cap);self.assertIsNone(a.authority)
        # Actual typed but outside explicitly authorized guard value range.
        bad=p.revise(retract=('s.g',),add=(self.h.Fact('s.g',S,'s','mode','other','s/guard'),))
        self.assertEqual(self.issue(w,bad,req,keys).status,'unavailable')
if __name__=='__main__':unittest.main()
