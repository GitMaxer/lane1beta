"""Fresh matched recurrent diagnostics with same-call question menu reuse.

Private episode-local depth runner exactly mirrors public depth-sequence
accounting. No external receipt/cross-revision state. E retry remains fresh.
Caller utility/diagnostic kinds identical to prior preregistered negative.
"""
from dataclasses import replace
from itertools import permutations
from collections import defaultdict,Counter
from hashlib import sha256
from pathlib import Path
import json
try:
    from .benchmark_recurrent_diagnostics import (Runtime,make,online,oracle_orders,train,regress,summarize,common_probes,fixed,CAPS,KINDS,PROBES,GRANTS,FEE,load_core,bind_hkb_read,question_oracle,verify_tree)
    from .clarification_depth_sequence import DepthOffer,DepthStage,clarify_depth_sequence
    from .navigation_clarification import _Meter,_Limit,_Invalid,_menu_views,_Model,_verify_conditional_tree,ClarificationBudget
    from .navigation_screen import read_screened_navigation,_identity
except ImportError:
    from benchmark_recurrent_diagnostics import (Runtime,make,online,oracle_orders,train,regress,summarize,common_probes,fixed,CAPS,KINDS,PROBES,GRANTS,FEE,load_core,bind_hkb_read,question_oracle,verify_tree)
    from clarification_depth_sequence import DepthOffer,DepthStage,clarify_depth_sequence
    from experiments.knowledge_core_unification.goa_yellow.navigation_clarification import _Meter,_Limit,_Invalid,_menu_views,_Model,_verify_conditional_tree,ClarificationBudget
    from experiments.knowledge_core_unification.goa_yellow.navigation_screen import read_screened_navigation,_identity

PARTS={k:tuple(range(s,s+4)) for k,s in [('fit',361101),('cal',361401),('gate',361701),('held',362001)]}
ONE=('one_full_esq','one_full_qse','one_equal','one_esq')
COLD=('recur_esq','greedy')
BLOCK=('fixed_seq_esq','fixed_seq_qse','fixed_seq_equal')
SHARED=('shared_recur_esq','shared_recur_sqe','shared_greedy')
STATIC=ONE+COLD+BLOCK+SHARED
_ISSUER=object()

class _PrivateDepthState:
    """Only a local object in one offline episode. Identical current guards
    and fresh independent replay to public `clarify_depth_sequence`.
    No public constructor/resume/import path; no cross-Map authority.
    """
    def __init__(self,issuer,b,ep):
        if issuer is not _ISSUER:raise ValueError('episode-local exact menu state only')
        self.b=b;self.w,self.i,self.navbatch,self.menu,_=ep.qcase;self.q=self.i.request;self.scope=self.w.scope_versions.get(self.q.context,'');self.pins=tuple((x.context,x.scope_version) for x in self.menu)
        self.nav=None;self.parts=None;self.candidates=();self.closed=False;self.limits=ClarificationBudget()
    def current(self):return _identity(self.b,self.w,self.q,self.navbatch,self.scope) and all(self.w.scope_versions.get(c,'')==p for c,p in self.pins)
    def advance(self,offer):
        if type(offer) is not DepthOffer:raise ValueError('bounded depth offer required')
        fee=4+len(self.menu);grant=offer.budget
        if self.closed:return DepthStage(offer.depth,offer.method,'refused','terminal_current_state',None,None,False,False,0,0,0,0,0,0,False,False)
        if grant<fee:return DepthStage(offer.depth,offer.method,'deferred','final_current_pin_reserve',None,None,False,False,0,0,0,0,0,0,self.nav is not None,self.parts is not None)
        m=_Meter(grant-fee);nw=mw=sw=vw=0;tree=None;worst=None;ok=False;status='deferred';why='work_budget';rn=self.nav is not None;rm=self.parts is not None
        try:
            if not self.current():raise _Invalid('stage_current_pin_mismatch')
            if self.nav is None:
                fresh=read_screened_navigation(self.b,self.w,self.i,self.navbatch,budget=m.rem,method='exact');nw=fresh.work_units;m.pay(nw)
                if not fresh.verified_candidate_set or not fresh.read.selected_batch_complete:
                    if fresh.read.status.startswith('refused'):raise _Invalid('current_candidate_refused:'+fresh.read.reason)
                    raise _Limit('complete_independent_candidate_batch_required')
                self.nav=fresh;self.candidates=tuple(a.subject for a in fresh.read.alternatives)
                if len(self.candidates)<=1:raise _Invalid('multiple_current_candidates_required')
            if self.parts is None:
                before=m.work
                try:parts,pins=_menu_views(self.w,self.q,self.menu,self.candidates,self.limits,m)
                finally:mw=m.work-before
                if any(self.w.scope_versions.get(c,'')!=p for c,p in pins):raise _Invalid('menu_current_pin_mismatch')
                self.parts=parts
            before=m.work
            try:
                model=_Model(self.parts,self.candidates,replace(self.limits,max_depth=offer.depth),m)
                worst=model.decide(offer.method);tree=model.tree(model.full,model.menu,offer.depth)
            finally:sw=m.work-before
            before=m.work
            try:replay=_verify_conditional_tree(self.w,self.menu,self.parts,tree,self.candidates,offer.depth,m)
            finally:vw=m.work-before
            if replay!=worst:raise _Invalid('clarification_tree_worst_mismatch')
            ok=True;status='clarification_complete' if tree.question_index is not None else 'no_informative_question';why='conditional_observed_response_only_no_identity'
        except _Limit as e:why=str(e);tree=None;worst=None
        except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:status='refused';why=str(e);tree=None;worst=None;ok=False
        used=m.work+fee
        if not self.current():status='refused';why='final_current_pin_mismatch';tree=None;worst=None;ok=False
        if status=='refused':self.closed=True;self.nav=None;self.parts=None
        assert used<=grant and used==nw+mw+sw+vw+fee
        return DepthStage(offer.depth,offer.method,status,why,tree,worst,ok,ok and offer.method in ('exact','bounded_exact'),used,nw,mw,sw,vw,fee,rn,rm)

class ReusedRuntime(Runtime):
    def __init__(self,b,ep):super().__init__(b,ep);self._qstate=_PrivateDepthState(_ISSUER,b,ep);self.reused_menu=0;self.reused_nav=0;self.q_work=0
    def _accept_q(self,stage,old):
        self.charge(stage.work);old.cost+=stage.work;old.attempts+=1;self.q_work+=stage.work;self.reused_menu+=int(stage.reused_menu);self.reused_nav+=int(stage.reused_navigation)
        w,i,nav,menu,n=self.ep.qcase
        if stage.status=='refused':old.terminal=True;old.quality=0;old.valid=False;old.uncertainty=1000
        if not stage.qualified:return
        count=len(stage.tree.candidates);assert count==n and verify_tree(w,menu,stage.tree)==stage.conditional_worst_remaining
        truth=question_oracle(w,menu,stage.tree.candidates,stage.depth);assert stage.conditional_worst_remaining>=truth and (not stage.optimal_conditional_minimax or stage.conditional_worst_remaining==truth)
        quality=250+750*(count-stage.conditional_worst_remaining)//max(1,count-1);unc=1000*(stage.conditional_worst_remaining-1)//max(1,count-1)
        if not old.valid or quality>old.quality:old.valid=True;old.quality=quality;old.uncertainty=unc
    def action(self,k,grant,deep):
        if k!='Q':return super().action(k,grant,deep)
        grant=min(grant,self.remaining)
        if grant<=0:return None
        old=self.state[k];feat=self.key(k);before=old.quality
        stage=self._qstate.advance(DepthOffer(3 if deep else 1,'bounded_exact' if deep else 'greedy',grant))
        self._accept_q(stage,old);self.trace.append((feat,old.quality-before,stage.work,k,deep));return self.trace[-1]
    def block_q(self,grant):
        grant=min(grant,self.remaining)
        if grant<=0:return
        w,i,nav,menu,_=self.ep.qcase;old=self.state['Q'];feat=self.key('Q');before=old.quality
        # Strong public fixed-depth sequence control, actual samecall API;
        # cannot interleave with other tasks inside this action.
        seq=clarify_depth_sequence(self.b,w,i,nav,menu=menu,offers=(DepthOffer(1,'greedy',min(PROBES['Q'],grant//2)),DepthOffer(3,'bounded_exact',grant)),total_work_units=grant)
        assert seq.work_units==sum(s.work for s in seq.stages)
        for s in seq.stages:self._accept_q(s,old)
        self.trace.append((feat,old.quality-before,seq.work_units,'Q',True))
    def result(self):return super().result()|{'reuse_menu':self.reused_menu,'reuse_nav':self.reused_nav,'q_work':self.q_work}


def run_policy(b,ep,policy,table=None):
    if policy in ONE or policy in COLD:return online(b,ep,policy)
    rt=ReusedRuntime(b,ep)
    if policy in BLOCK:
        order=('Q','S','E') if policy=='fixed_seq_qse' else ('E','S','Q')
        for j,k in enumerate(order):
            if rt.remaining<=0:break
            grant=rt.remaining//(3-j) if policy=='fixed_seq_equal' else rt.remaining
            if k=='Q':rt.block_q(grant)
            else:rt.action(k,grant,True)
        return rt.result()
    common_probes(rt)
    if policy=='shared_recur_esq':fixed(rt,('E','S','Q'))
    elif policy=='shared_recur_sqe':fixed(rt,('S','Q','E'))
    else:
        for _ in range(3):
            eligible=rt.eligible()
            if not eligible:break
            if policy=='learned_shared' and table:
                if not rt.fee(FEE+len(eligible)*8):break
                def rank(k):
                    key=rt.key(k);z=table.get(key) or table.get(key[:4])
                    return z[1]/max(1,z[2]) if z else -1
                kind=max(eligible,key=lambda k:(rank(k),-KINDS.index(k))) if any(rank(k)>=0 for k in eligible) else max(eligible,key=lambda k:((1000-rt.state[k].quality)/max(1,min(GRANTS[k],rt.remaining)),-KINDS.index(k)))
            else:
                if not rt.fee(2+len(eligible)*4):break
                kind=max(eligible,key=lambda k:((1000-rt.state[k].quality)/max(1,min(GRANTS[k],rt.remaining)),-KINDS.index(k)))
            rt.action(kind,GRANTS[kind],True)
    return rt.result()


def shared_oracle(b,ep):
    best=None;rows=[];cost=0
    for order in permutations(KINDS):
        rt=ReusedRuntime(b,ep);common_probes(rt);out=rt.result();best=max((best,out),key=lambda x:(x['quality'],-x['work']) if x else (-1,0))
        for k in order:
            if k not in rt.eligible():continue
            z=rt.action(k,GRANTS[k],True)
            if z:rows.append(z)
            out=rt.result();best=max((best,out),key=lambda x:(x['quality'],-x['work']))
        cost+=rt.work
    return best,rows,cost


def panel(b,h,part,table=None):
    rows=[];labels=[];oracle_cost=Counter()
    for owner in PARTS[part]:
        for g in range(4):
            for cap in CAPS:
                ep=make(b,h,owner,g,cap,part);arms={p:run_policy(b,ep,p) for p in STATIC}
                v,_,c=oracle_orders(b,ep);arms['cold_oracle']=v;oracle_cost['cold']+=c
                v,ll,c=shared_oracle(b,ep);arms['shared_oracle']=v;oracle_cost['shared']+=c
                if part=='fit':labels.extend((owner,z) for z in ll)
                if table is not None:arms['learned_shared']=run_policy(b,ep,'learned_shared',table)
                for r in arms.values():r.pop('_trace',None)
                rows.append((owner,g,cap,arms))
    return rows,labels,dict(oracle_cost)


def run(h):
    b=bind_hkb_read(h.read);fit,labels,fc=panel(b,h,'fit');cal,_,cc=panel(b,h,'cal');cs=summarize(cal,STATIC)
    # Strong CAL one-shot and shared recurrent champion frozen before held.
    one=max(ONE,key=lambda p:(cs[p]['quality'],-cs[p]['work']));shared=max(SHARED,key=lambda p:(cs[p]['quality'],-cs[p]['work']));champ=max(STATIC,key=lambda p:(cs[p]['quality'],-cs[p]['work']))
    qualifies=cs[shared]['quality']>cs[one]['quality'] and cs[shared]['work']<=cs[one]['work'] and not regress(cal,one,shared)
    # No gratuitous learned model when actual new cheap actions still lose
    # to strongest static cross-intent objective under same budget.
    table=None;fit_work=0
    if qualifies:
        table,fit_work=train(labels)
    g,_,gc=panel(b,h,'gate',table);held,_,hc=panel(b,h,'held',table)
    out={'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'depth_sequence_source_sha256':sha256(Path(__file__).with_name('clarification_depth_sequence.py').read_bytes()).hexdigest(),'fit_actual_transition_labels':len(labels),'learned_trial_run':table is not None,'fit_supported_bins':len(table) if table else 0,'fit_declared_table_work':fit_work,'cal_one_champion':one,'cal_shared_champion':shared,'cal_static_champion':champ,'cal_recurrent_qualifies':qualifies,'cal_shared_regressions':regress(cal,one,shared),'parts':PARTS,'caps':CAPS,'scope':'fresh actual pinned HKB three explicit diagnostic intents, private same-call question menu reuse and genuine structural continuation, evidence fresh retry, no native/fact/identity/answer action'}
    for part,rr,cost in (('fit',fit,fc),('cal',cal,cc),('gate',g,gc),('held',held,hc)):
        pol=STATIC+('cold_oracle','shared_oracle')+(('learned_shared',) if table is not None and part in ('gate','held') else ())
        result=summarize(rr,pol)
        for p in pol:
            for k in ('reuse_menu','reuse_nav','q_work'):result[p][k]=sum(r[3][p].get(k,0) for r in rr)
        out[part]={'summary':result,'offline_oracle_collection_work':cost,'by_cap':{str(c):summarize([r for r in rr if r[2]==c],pol) for c in CAPS},'shared_regressions_vs_one':regress(rr,one,shared),'shared_regressions_vs_cold_recur':regress(rr,'greedy','shared_greedy')}
    out['runtime_activation']=False;return out
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();d=run(load_core(a.hkb_core));out=json.dumps(d,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(out+'\n')
    print(out)
