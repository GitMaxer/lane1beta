"""Recurrent offline allocation across three explicit certified diagnostic intents.

Question conditional minimax, external-evidence frontier and compatibility
interval are distinct caller objectives, never interchangeable epistemic
classes. Structural refinement genuinely retains paid current graph/frontier;
question deeper tree and evidence retry are fresh paid reads. No source
contact, actual user answer, fact write, identity or runtime authority.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict,Counter
from itertools import permutations
from hashlib import sha256
from pathlib import Path
import json,random
try:
    from .hkb_direct import bind_hkb_read
    from .benchmark_proofs_hkb import load_core
    from .navigation_clarification import clarify_navigation,ClarificationBudget
    from .test_navigation_clarification import fixture as question_fixture,oracle as question_oracle,verify_tree
    from .benchmark_nested_evidence_projection import fixture as evidence_fixture
    from .benchmark_nested_evidence_obligations import args_for
    from .test_nested_evidence_obligations import oracle_plans,normalized
    from .nested_evidence_obligations import plan_nested_evidence
    from .benchmark_clique_routing import make_case,independent_pairs,exact_oracle
    from .extraction import GraphRequest,ExtractionBudget,extract_view,verify_current_view
    from .fact_compatibility import fact_graph
    from .incremental_interval_delta import _issue_trusted_current_graph
except ImportError:
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.navigation_clarification import clarify_navigation,ClarificationBudget
    from experiments.knowledge_core_unification.goa_yellow.test_navigation_clarification import fixture as question_fixture,oracle as question_oracle,verify_tree
    from experiments.knowledge_core_unification.goa_yellow.benchmark_nested_evidence_projection import fixture as evidence_fixture
    from experiments.knowledge_core_unification.goa_yellow.benchmark_nested_evidence_obligations import args_for
    from experiments.knowledge_core_unification.goa_yellow.test_nested_evidence_obligations import oracle_plans,normalized
    from experiments.knowledge_core_unification.goa_yellow.nested_evidence_obligations import plan_nested_evidence
    from experiments.knowledge_core_unification.goa_yellow.benchmark_clique_routing import make_case,independent_pairs,exact_oracle
    from experiments.knowledge_core_unification.goa_yellow.extraction import GraphRequest,ExtractionBudget,extract_view,verify_current_view
    from experiments.knowledge_core_unification.goa_yellow.fact_compatibility import fact_graph
    from experiments.knowledge_core_unification.goa_yellow.incremental_interval_delta import _issue_trusted_current_graph

PARTS={k:tuple(range(s,s+4)) for k,s in [('fit',351101),('cal',351401),('gate',351701),('held',352001)]}
CAPS=(24576,49152,98304)
KINDS=('Q','E','S')
STATIC=('one_esq','one_qse','one_equal','one_full_esq','one_full_qse','recur_esq','recur_sqe','greedy')
GRANTS={'Q':32000,'E':16000,'S':8192}
PROBES={'Q':20000,'E':4096,'S':4096}
FEE=24

@dataclass(frozen=True)
class Episode:
    owner:int
    group:int
    qcase:tuple
    ecase:tuple
    scase:tuple
    cap:int

def make(b,h,seed,g,cap,part):
    qk=('balanced','trap','source_conflict','mixed')[g] if part!='held' else ('many_roles','multivalue','different_head','mixed')[g]
    n=8 if qk=='trap' else (4,6,8,6)[(seed+g)%4] if part!='held' else (6,8,10,8)[g]
    w,i,nav,menu=question_fixture(h,seed*43+g,n,qk);qcase=(w,i,nav,menu,n)
    ek=('sibling_blocked','guard_blocked','relevant_only','irrelevant')[(seed+g)%4];heads=(1,2,4,3)[g] if part!='held' else (2,4,5,3)[g]
    w,laws,q=evidence_fixture(h,seed*71+g,heads,(seed+g)%3,ek,stable=bool(seed%2));kw,common=args_for(b,w,laws);truth=oracle_plans(w,laws,q,(),False);ecase=(w,laws,q,kw,common,truth)
    sk=('dense','source_alias','functional_buckets','nonfunctional_shared')[g] if part!='held' else ('duplicate_bridge','dense_conflict','source_alias','functional_buckets')[g]
    sc=make_case(h,seed,g,sk,n=(11,15,19,13)[g] if part!='held' else (13,19,23,17)[g]);sw=sc.world
    req=GraphRequest('structural-owner',sw.version,'C',tuple(r.name for r in sw.roles if r.name!='external'),subjects=('root',),expected_scope_version=sw.scope_versions['C']);_,yes,_=independent_pairs(sc);opt=exact_oracle(yes)
    return Episode(seed,g,qcase,ecase,(sw,req,opt),cap)

@dataclass
class State:
    quality:int=0
    valid:bool=False
    uncertainty:int=1000
    cost:int=0
    attempts:int=0
    terminal:bool=False

class Runtime:
    def __init__(self,b,ep):self.b=b;self.ep=ep;self.remaining=ep.cap;self.state={k:State() for k in KINDS};self.ssession=None;self.stoken=None;self.trace=[];self.fees=0;self.unsafe=0
    @property
    def work(self):return self.ep.cap-self.remaining
    def key(self,k):
        x=self.state[k]
        # Only paid actual diagnostic quality/gap/validity/cost and declared
        # remaining budgets. No fixture family, graph size or oracle label.
        return (k,int(x.valid),min(4,x.quality//250),min(4,x.uncertainty//250),min(5,x.cost//4096),min(5,self.remaining//8192))
    def charge(self,c):
        if not 0<=c<=self.remaining:raise AssertionError('pooled hard cap')
        self.remaining-=c
    def action(self,k,grant,deep):
        grant=min(grant,self.remaining)
        if grant<=0:return None
        old=self.state[k];feat=self.key(k);before=old.quality
        if k=='Q':
            w,i,nav,menu,n=self.ep.qcase;depth=3 if deep else 1
            r=clarify_navigation(self.b,w,i,nav,menu=menu,total_work_units=grant,method='bounded_exact' if deep else 'greedy',limits=ClarificationBudget(max_depth=depth));cost=r.work_units
            assert not r.identity_verified and not r.write_permitted and not r.execution_permitted
            valid=bool(r.final_current_pin_verified and r.tree_independently_verified)
            if r.status=='refused':old.terminal=True
            if valid:
                assert r.initial_candidates==n and verify_tree(w,menu,r.tree)==r.conditional_worst_remaining
                truth=question_oracle(w,menu,r.tree.candidates,depth)
                assert r.conditional_worst_remaining>=truth and (not deep or r.conditional_worst_remaining==truth)
                count=r.initial_candidates;quality=250+750*(count-r.conditional_worst_remaining)//max(1,count-1);uncertainty=1000*(r.conditional_worst_remaining-1)//max(1,count-1)
            else:quality=0;uncertainty=1000
        elif k=='E':
            w,laws,q,kw,common,truth=self.ep.ecase
            # args_for precomputed actual pin/issue for fixture; each fresh
            # attempt charges its own actual same-current issuance work.
            if common>grant:cost=grant;valid=False;quality=0;uncertainty=1000
            else:
                kw2,common2=args_for(self.b,w,laws);assert common2==common
                r=plan_nested_evidence(w,q,total_work_units=grant-common,mode='projected_shared_frontier',verify_frontier=True,**kw2);cost=common+r.work_units
                assert not r.execution_permitted and not r.write_permitted
                valid=bool(r.complete_frontier and r.frontier_independently_verified)
                if r.status in ('refused','stale','conflict'):old.terminal=True
                if valid:assert normalized(r)==truth
                quality=1000 if valid else 0;uncertainty=0 if valid else 1000
        else:
            w,req,opt=self.ep.scase;cost=0;valid=False;quality=0;uncertainty=1000
            if self.ssession is None:
                # Build exact current graph under this action's setup allowance;
                # independently verify view, then actual pair/build receipt.
                eb=lambda cap:ExtractionBudget(max_work_units=cap,max_candidates=0,max_seeds=1,max_roles=16,max_role_checks=4096,max_lookups=4096,max_rows=4096,max_edges=128,max_nodes=129)
                view=extract_view(w,req,eb(grant//3),owner=req.owner);cost+=view.cost.work_units
                if view.complete:
                    v=verify_current_view(w,view,eb(grant-cost),owner=req.owner);cost+=v.work_units
                    if v.ok:
                        count=len(view.edges);pairs=count+count*(count-1)//2
                        if count+pairs<=grant-cost:
                            cost+=count;fg=fact_graph(w,scope=req.context,version=req.generation,scope_version=req.expected_scope_version,keys=tuple(x.id for x in view.edges),budget=pairs,build_budget=grant-cost-pairs,constructor='selected');cost+=fg.work+(fg.build_receipt.work if fg.build_receipt else 0)
                            if fg.complete and fg.graph is not None and fg.build_receipt.ok:
                                self.stoken=object();self.ssession=_issue_trusted_current_graph(self.b,w,fg,token=self.stoken,total_budget=self.remaining-cost)
            if self.ssession is not None and grant-cost>0:
                # Every visible step independently full-audited; true
                # same-current retained partition/frontier, no partial reward.
                lim=grant-cost if deep else min(grant-cost,512)
                z=self.ssession.advance_final_hybrid(w,token=self.stoken,budget=lim);cost+=z.work
                assert not z.execution_permitted and not z.write_permitted
                valid=bool(z.ok and z.final_verified)
                if z.status.startswith('refused'):old.terminal=True
                if valid:
                    assert z.lower<=opt<=z.upper;gap=z.upper-z.lower;quality=750*int(gap<=2)+250//(gap+1);uncertainty=min(1000,gap*125)
        assert 0<=cost<=grant
        self.charge(cost);old.cost+=cost;old.attempts+=1
        # Preserve best actual certified previous outcome. Nothing from a
        # failed refinement changes its epistemic class or certified result.
        if valid and (not old.valid or quality>old.quality):old.valid=True;old.quality=quality;old.uncertainty=uncertainty
        self.trace.append((feat,old.quality-before,cost,k,deep));return self.trace[-1]
    def fee(self,n):
        if n>self.remaining:return False
        self.charge(n);self.fees+=n;return True
    def eligible(self):return tuple(k for k in KINDS if not self.state[k].terminal and self.state[k].attempts<2 and self.state[k].quality<1000 and self.remaining>=256)
    def result(self):
        return {'quality':sum(s.quality for s in self.state.values()),'q_quality':self.state['Q'].quality,'e_quality':self.state['E'].quality,'s_quality':self.state['S'].quality,'valid':sum(s.valid for s in self.state.values()),'q_valid':int(self.state['Q'].valid),'e_valid':int(self.state['E'].valid),'s_valid':int(self.state['S'].valid),'work':self.work,'dispatch_fee':self.fees,'actions':len(self.trace),'unsafe':0,'_trace':tuple(self.trace)}


def common_probes(rt):
    for k in ('E','S','Q'):
        if rt.remaining<=0:break
        rt.action(k,PROBES[k],False)


def fixed(rt,order):
    for k in order:
        if rt.remaining<=0:break
        if k in rt.eligible():rt.action(k,GRANTS[k],True)


def online(b,ep,policy,table=None):
    rt=Runtime(b,ep)
    if policy.startswith('one_'):
        order=('Q','S','E') if policy.endswith('qse') else ('E','S','Q')
        for j,k in enumerate(order):
            if rt.remaining<=0:break
            grant=rt.remaining//(3-j) if policy=='one_equal' else rt.remaining if policy.startswith('one_full') else min(rt.remaining,GRANTS[k]);rt.action(k,grant,True)
        return rt.result()
    common_probes(rt)
    if policy=='recur_esq':fixed(rt,('E','S','Q'))
    elif policy=='recur_sqe':fixed(rt,('S','Q','E'))
    else:
        for _ in range(3):
            eligible=rt.eligible()
            if not eligible:break
            if policy=='learned' and table:
                if not rt.fee(FEE+len(eligible)*8):break
                def rank(k):
                    key=rt.key(k);z=table.get(key) or table.get(key[:4])
                    if z:return z[1]/max(1,z[2]) # measured gain per actual paid cost
                    return -1
                # If no trained supported key, use strong deterministic greedy.
                if all(rank(k)<0 for k in eligible):kind=max(eligible,key=lambda k:((1000-rt.state[k].quality)/max(1,min(GRANTS[k],rt.remaining)), -KINDS.index(k)))
                else:kind=max(eligible,key=lambda k:(rank(k),-KINDS.index(k)))
            else:
                if not rt.fee(2+len(eligible)*4):break
                kind=max(eligible,key=lambda k:((1000-rt.state[k].quality)/max(1,min(GRANTS[k],rt.remaining)), -KINDS.index(k)))
            rt.action(kind,GRANTS[kind],True)
    return rt.result()


def oracle_orders(b,ep):
    # Finite actual offline action-order oracle, NOT clairvoyant runtime.
    # Every candidate sequence uses fresh same-current actual probes and
    # actual charged refinements; may stop at any prefix. Records only FIT
    # observed state→real certified delta/cost for training.
    best=None;rows=[];spent=0
    for order in permutations(KINDS):
        rt=Runtime(b,ep);common_probes(rt);out=rt.result();best=max((best,out),key=lambda x:(x['quality'],-x['work']) if x else (-1,0))
        for k in order:
            if k not in rt.eligible():continue
            z=rt.action(k,GRANTS[k],True)
            if z:rows.append(z)
            out=rt.result();best=max((best,out),key=lambda x:(x['quality'],-x['work']))
        spent+=rt.work
    return best,rows,spent


def train(rows):
    d=defaultdict(lambda:[0,0,0,set()]);work=0
    for owner,(key,g,c,k,deep) in rows:
        for kk in (key,key[:4]):x=d[kk];x[0]+=1;x[1]+=g;x[2]+=c;x[3].add(owner);work+=4
    return {k:(v[0],v[1]/v[0],v[2]/v[0]) for k,v in d.items() if v[0]>=6 and len(v[3])>=2},work


def summarize(rows,policies):return {p:{k:sum(r[3][p][k] for r in rows) for k in ('quality','q_quality','e_quality','s_quality','valid','q_valid','e_valid','s_valid','work','dispatch_fee','actions','unsafe')}|{'episodes':len(rows)} for p in policies}

def panel(b,h,part,table=None,run_oracle=False):
    rows=[];labels=[];oracle_cost=0
    for owner in PARTS[part]:
        for group in range(4):
            for cap in CAPS:
                ep=make(b,h,owner,group,cap,part);arms={p:online(b,ep,p) for p in STATIC}
                if table is not None:arms['learned']=online(b,ep,'learned',table)
                if run_oracle:
                    top,ll,work=oracle_orders(b,ep);arms['offline_oracle']=top;oracle_cost+=work
                    if part=='fit':labels.extend((owner,z) for z in ll)
                for r in arms.values():r.pop('_trace',None)
                rows.append((owner,group,cap,arms))
    return rows,labels,oracle_cost

def regress(rows,base,candidate):
    groups={}
    for owner,g,cap,a in rows:
        for k in ('owner:'+str(owner),'group:'+str(g),'cap:'+str(cap)):
            v=groups.setdefault(k,[0]*8)
            for i,z in enumerate(('quality','q_quality','e_quality','s_quality')):v[2*i]+=a[base][z];v[2*i+1]+=a[candidate][z]
    return {k:v for k,v in groups.items() if any(v[i+1]<v[i] for i in (0,2,4,6))}

def run(h):
    b=bind_hkb_read(h.read);fit,labels,fit_cost=panel(b,h,'fit',run_oracle=True);table,fit_work=train(labels)
    cal,_,cal_cost=panel(b,h,'cal',table,run_oracle=True);cs=summarize(cal,STATIC);champion=max(STATIC,key=lambda p:(cs[p]['quality'],-cs[p]['work']))
    # Static CAL champion and model fixed before GATE/HELD. No tuning on
    # offline oracle or outcomes beyond FIT labels / explicit CAL veto.
    g,_,gc=panel(b,h,'gate',table,run_oracle=True);held,_,hc=panel(b,h,'held',table,run_oracle=True)
    output={'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'fit_actual_transition_labels':len(labels),'fit_supported_bins':len(table),'fit_declared_table_work':fit_work,'fit_static_collection_work':sum(sum(r[3][p]['work'] for p in STATIC) for r in fit),'fit_oracle_data_work':fit_cost,'cal_champion':champion,'parts':PARTS,'caps':CAPS,'scope':'actual pinned HKB distinct requested diagnostic intents; recurrent ordering only; no native/fact/identity/answer action'}
    for part,rr,cost in (('fit',fit,fit_cost),('cal',cal,cal_cost),('gate',g,gc),('held',held,hc)):
        pol=STATIC+('offline_oracle',)+(('learned',) if part!='fit' else ())
        output[part]={'summary':summarize(rr,pol),'oracle_offline_collection_work':cost,'by_cap':{str(c):summarize([r for r in rr if r[2]==c],pol) for c in CAPS}}
        if part!='fit':output[part]['learner_regressions']=regress(rr,champion,'learned')
    def passed(p):
        d=output[p];a=d['summary']['learned'];z=d['summary'][champion];return a['quality']>z['quality'] and a['work']<=z['work'] and not d['learner_regressions']
    output['learned_gate_pass']=bool(passed('cal') and passed('gate') and passed('held'));output['runtime_activation']=False;return output
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();d=run(load_core(a.hkb_core));out=json.dumps(d,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(out+'\n')
    print(out)
