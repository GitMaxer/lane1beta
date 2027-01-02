"""Final preregistered fresh recurrence: same-call Q+E qualified closure reuse.
No production controller, no identity, no HKB write. Same explicit utilities.
Private interleaved episode E state mirrors the public source sequence.
"""
from .benchmark_recurrent_reuse import *
from .benchmark_recurrent_diagnostics import Runtime
from .evidence_source_sequence import (EvidenceStage,EvidenceOffer,plan_evidence_sequence,_ISSUER as EISSUER,_frontier,_unknown_current,issue_law_catalog,qualify_nested_sources_once,CatalogBudget,NestedBudget,ExtractionBudget,IndependenceBudget,ObligationBudget,FusedSourceQualification,_binding_current)
from .law_catalog import caller_catalog_pin
PARTS={k:tuple(range(s,s+4)) for k,s in [('fit',363101),('cal',363401),('gate',363701),('held',364001)]}
PREVIOUS=('q_recur_esq','q_greedy','q_fixed_seq_esq','q_fixed_seq_equal')
BOTH=('qe_recur_esq','qe_recur_sqe','qe_greedy','qe_fixed_seq_esq','qe_fixed_seq_qse','qe_fixed_seq_equal')
STATIC=ONE+COLD+PREVIOUS+BOTH
MODE='projected_shared_frontier'
VB=ExtractionBudget(max_work_units=100000,max_seeds=1,max_roles=128,max_role_checks=4096,max_lookups=4096,max_rows=4096,max_edges=4096,max_nodes=2048)
CB=CatalogBudget(); NB=NestedBudget(); IB=IndependenceBudget(); OB=ObligationBudget()
_TOKEN=object()
class _PrivateEvidenceState:
    def __init__(self,token,b,ep):
        if token is not _TOKEN:raise ValueError('episode local only')
        self.b=b;self.w,self.laws,self.q,kw,_,self.truth=ep.ecase
        self.pin=kw['pin'];self.issued=False;self.catalog=None;self.source=None;self.closed=False
    def current(self):
        return _binding_current(self.b) and type(self.w) is self.b.map_type and self.w.version==self.pin.generation and self.w.scope_versions.get(self.pin.context,'')==self.pin.scope_version
    def advance(self,grant):
        if self.closed or not self.current():return EvidenceStage('frontier','refused','terminal_or_stale',None,None,False,0,0,0,0,False)
        cw=sw=fw=0; reused=self.source is not None
        def finish(status,why,r=None,qualified=False):
            if status=='refused':self.closed=True;self.source=None
            if not self.current():status='refused';why='final_current_pin_mismatch';self.closed=True;self.source=None;r=None;qualified=False
            assert cw+sw+fw<=grant
            return EvidenceStage('frontier',status,why,None,r if qualified else None,qualified,cw+sw+fw,cw,sw,fw,reused)
        if self.catalog is None:
            issued=issue_law_catalog(self.b,self.w,self.laws,self.pin,replace(CB,max_work_units=min(CB.max_work_units,grant)));cw=issued.work_units
            if issued.catalog is None:return finish(issued.status,issued.reason)
            self.catalog=issued.catalog
        if self.source is None:
            s=qualify_nested_sources_once(self.w,self.q,binding=self.b,catalog=self.catalog,pin=self.pin,laws=self.laws,total_work_units=grant-cw,catalog_budget=CB,nested_budget=NB,verification_budget=VB,independence_budget=IB,caller_exclusions=(),pairwise_distinct_leaves=False);sw=s.work_units
            if s.final_current_pin_verified and s.complete_negative_diagnostics and s.diagnostic is not None:self.source=s
            else:
                local=s.base.read.nested if s.base is not None and s.base.read is not None else None
                if s.status=='refused' or local is not None and (local.conflicts or local.stale_laws or local.status=='refused'):return finish('refused',s.reason)
                if local is not None and local.status=='unknown' and local.complete and not local.unresolved:
                    r=_unknown_current(EISSUER,self.b,self.w,self.q,self.catalog,self.pin,self.laws,s,grant-cw-sw,mode=MODE,caller_exclusions=(),pairwise_distinct_leaves=False,catalog_budget=CB,nested_budget=NB,verification_budget=VB,obligation_budget=OB);fw=r.work_units
                    return finish(r.status,r.reason,r,bool(r.complete_frontier and r.status=='unknown_questions_only'))
                return finish('deferred',s.reason)
        r=_frontier(EISSUER,self.b,self.w,self.q,self.catalog,self.pin,self.laws,self.source,grant-cw-sw,mode=MODE,caller_exclusions=(),pairwise_distinct_leaves=False,verification_budget=VB,independence_budget=IB,obligation_budget=OB);fw=r.work_units
        return finish(r.status,r.reason,r,bool(r.complete_frontier and r.frontier_independently_verified))

class BothRuntime(ReusedRuntime):
    def __init__(self,b,ep):
        super().__init__(b,ep);self._estate=_PrivateEvidenceState(_TOKEN,b,ep);self.pin_paid=False;self.e_work=0;self.reused_source=0
    def action(self,k,grant,deep):
        if k!='E':return super().action(k,grant,deep)
        grant=min(grant,self.remaining)
        if grant<=0:return None
        old=self.state[k];feat=self.key(k);before=old.quality
        pinfee=0
        if not self.pin_paid:
            # Cost of caller pin independently performed now, not a free fixture label.
            try:
                pin,pinfee=caller_catalog_pin(self.b,self._estate.w,self._estate.laws,owner='owner',context='scope',budget=replace(CB,max_work_units=min(grant,CB.max_work_units)))
            except ValueError:
                # The issuer's metered failed attempt cannot exceed grant.
                self.charge(grant);old.cost+=grant;old.attempts+=1;self.e_work+=grant;self.trace.append((feat,0,grant,k,deep));return self.trace[-1]
            assert pin==self._estate.pin and pinfee<=grant
            self.pin_paid=True
        stage=self._estate.advance(grant-pinfee);cost=stage.work+pinfee;self.charge(cost);old.cost+=cost;old.attempts+=1;self.e_work+=cost;self.reused_source+=int(stage.reused_source)
        if stage.status=='refused':old.terminal=True;old.quality=0;old.valid=False;old.uncertainty=1000
        if stage.qualified and stage.frontier.frontier_independently_verified:
            assert normalized(stage.frontier)==self._estate.truth
            old.valid=True;old.quality=1000;old.uncertainty=0
        self.trace.append((feat,old.quality-before,cost,k,deep));return self.trace[-1]
    def result(self):return super().result()|{'reuse_source':self.reused_source,'e_work':self.e_work}

from .benchmark_recurrent_diagnostics import normalized
from . import benchmark_recurrent_reuse as prev

def policy_run(b,ep,policy):
    if policy in ONE or policy in COLD:return online(b,ep,policy)
    if policy in PREVIOUS:
        return prev.run_policy(b,ep,{'q_recur_esq':'shared_recur_esq','q_greedy':'shared_greedy','q_fixed_seq_esq':'fixed_seq_esq','q_fixed_seq_equal':'fixed_seq_equal'}[policy])
    rt=BothRuntime(b,ep)
    if policy.startswith('qe_fixed_seq'):
        order=('Q','S','E') if policy.endswith('qse') else ('E','S','Q')
        for j,k in enumerate(order):
            if rt.remaining<=0:break
            grant=rt.remaining//(3-j) if policy.endswith('equal') else rt.remaining
            if k=='Q':rt.block_q(grant)
            elif k=='E':
                # Explicit frontier retries, no intermediate source utility.
                # All costs counted; remaining within this task's fixed grant.
                before=rt.work;rt.action(k,min(PROBES[k],grant//2),False)
                if rt.state[k].quality<1000 and not rt.state[k].terminal:rt.action(k,grant-(rt.work-before),True)
            else:rt.action(k,grant,True)
        return rt.result()
    common_probes(rt)
    if policy=='qe_recur_esq':fixed(rt,('E','S','Q'))
    elif policy=='qe_recur_sqe':fixed(rt,('S','Q','E'))
    elif policy=='qe_greedy':
        for _ in range(3):
            eligible=rt.eligible()
            if not eligible or not rt.fee(2+len(eligible)*4):break
            k=max(eligible,key=lambda k:((1000-rt.state[k].quality)/max(1,min(GRANTS[k],rt.remaining)),-KINDS.index(k)));rt.action(k,GRANTS[k],True)
    else:raise ValueError(policy)
    return rt.result()

def panel(b,h,part):
    rows=[]
    for owner in PARTS[part]:
        for g in range(4):
            for cap in CAPS:
                ep=make(b,h,owner,g,cap,part);arms={p:policy_run(b,ep,p) for p in STATIC}
                for r in arms.values():r.pop('_trace',None)
                rows.append((owner,g,cap,arms))
    return rows

def run(h):
    b=bind_hkb_read(h.read);fit=panel(b,h,'fit');cal=panel(b,h,'cal');cs=summarize(cal,STATIC)
    one=max(ONE,key=lambda p:(cs[p]['quality'],-cs[p]['work']));both=max(BOTH,key=lambda p:(cs[p]['quality'],-cs[p]['work']));champ=max(STATIC,key=lambda p:(cs[p]['quality'],-cs[p]['work']))
    qualified=cs[both]['quality']>cs[one]['quality'] and cs[both]['work']<=cs[one]['work'] and not regress(cal,one,both)
    if qualified:raise RuntimeError('positive CAL unexpectedly; independent preregistered learner required before held')
    g=panel(b,h,'gate');held=panel(b,h,'held')
    out={'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'evidence_sequence_source_sha256':sha256(Path(__file__).with_name('evidence_source_sequence.py').read_bytes()).hexdigest(),'parts':PARTS,'caps':CAPS,'cal_one_champion':one,'cal_both_champion':both,'cal_static_champion':champ,'cal_recurrent_qualifies':qualified,'learned_trial_run':False,'runtime_activation':False,'scope':'actual pinned HKB; explicit three distinct conditional utilities; samecall Q partitions and E independently qualified source only, actual S continuation; no HKB writes/runtime'}
    for part,rr in [('fit',fit),('cal',cal),('gate',g),('held',held)]:
        summary=summarize(rr,STATIC)
        for p in STATIC:
            for k in ('reuse_source','e_work','reuse_menu','q_work'):summary[p][k]=sum(r[3][p].get(k,0) for r in rr)
        out[part]={'summary':summary,'regressions_both_vs_one':regress(rr,one,both),'regressions_both_greedy_vs_q_greedy':regress(rr,'q_greedy','qe_greedy'),'by_cap':{str(c):summarize([r for r in rr if r[2]==c],STATIC) for c in CAPS}}
    return out

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();d=run(load_core(a.hkb_core));out=json.dumps(d,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(out+'\n')
    print(out)
