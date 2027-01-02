"""Offline cost-sensitive scheduling of explicitly requested multiple outputs.
Work-unit deadlines are caller synthetic accounting deadlines, not wall time.
No cross-epistemic comparison, fact promotion, answer memory or activation.
"""
from .benchmark_recurrent_both import *
from .benchmark_recurrent_both import _PrivateEvidenceState,_TOKEN
from .benchmark_recurrent_reuse import _PrivateDepthState,_ISSUER
from .benchmark_recurrent_diagnostics import question_oracle,verify_tree,extract_view,verify_current_view,fact_graph,_issue_trusted_current_graph
from dataclasses import dataclass
from itertools import permutations

PARTS={k:tuple(range(s,s+4)) for k,s in [('fit',365101),('cal',365401),('gate',365701),('held',366001)]}
CAPS=(24576,49152,98304)
IDS=('Q1','E1','S1','Q2','E2','S2')
GRANT={'Q1':20000,'Q2':32000,'E1':8192,'E2':16000,'S1':8192,'S2':16384}
POLICIES=('edf','slack','shortest','fair_stage','block_esq','block_qse','block_sqe','equal','urgency')
ORDERS=tuple(p for p in permutations(IDS) if all(p.index(k+'1')<p.index(k+'2') for k in ('Q','E','S')))

@dataclass(frozen=True)
class Request:
    key:str
    deadline:int
    max_work:int

def requests(ep):
    # Independent caller-defined deadline regimes, not measured solve costs.
    # Rotate first and second output urgency; all second deadlines >= first.
    cap=ep.cap;g=ep.group
    first=((2,3,4),(3,2,4),(4,3,2),(3,4,2))[g]
    second=((5,6,8),(8,5,6),(6,8,5),(5,8,6))[g]
    return tuple(Request(k,cap*(first if k[1]=='1' else second)[('Q','E','S').index(k[0])]//8,GRANT[k]) for k in IDS)

class _Evidence(_PrivateEvidenceState):
    def source_stage(self,grant):
        if self.closed or not self.current():return EvidenceStage('source','refused','terminal_or_stale',None,None,False,0,0,0,0,False)
        cw=sw=fw=0; reused=self.source is not None
        def finish(status,why,out=None,qualified=False):
            if status=='refused':self.closed=True;self.source=None
            if not self.current():status='refused';why='final_current_pin_mismatch';self.closed=True;self.source=None;out=None;qualified=False
            assert cw+sw+fw<=grant
            return EvidenceStage('source',status,why,out if qualified else None,None,qualified,cw+sw+fw,cw,sw,fw,reused)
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
                return finish('deferred',s.reason)
        if grant-cw-sw>=4:fw=4;return finish('source_diagnostic_complete','actual_current_independent_source_diagnostic',self.source,True)
        return finish('deferred','source_stage_final_pin_budget')

class DeadlineRuntime(ReusedRuntime):
    def __init__(self,b,ep):
        super().__init__(b,ep);self._estate=_Evidence(_TOKEN,b,ep);self.pin_paid=False;self.results={};self.req={r.key:r for r in requests(ep)}
    def submit(self,key,limit=None):
        r=self.req[key]
        if key in self.results or key[1]=='2' and key[0]+'1' not in self.results:raise ValueError('explicit stage order')
        start=self.work;grant=min(self.remaining,r.max_work,max(0,r.deadline-start),limit if limit is not None else self.remaining)
        qualified=False;partial=False;reason='expired_or_no_budget';cost=0
        if grant>0:
            k=key[0];deep=key[1]=='2';old=self.state[k]
            if k=='Q':
                stage=self._qstate.advance(DepthOffer(3 if deep else 1,'bounded_exact' if deep else 'greedy',grant));cost=stage.work;self._accept_q(stage,old);qualified=stage.qualified;reason=stage.status
                if qualified:assert stage.tree is not None and (not deep or stage.optimal_conditional_minimax)
            elif k=='E':
                fee=0
                if not self.pin_paid:
                    try:pin,fee=caller_catalog_pin(self.b,self._estate.w,self._estate.laws,owner='owner',context='scope',budget=replace(CB,max_work_units=min(grant,CB.max_work_units)))
                    except ValueError:
                        self.charge(grant);self.results[key]=(False,False,grant,start,self.work,'pin_budget');return
                    assert pin==self._estate.pin and fee<=grant
                    self.pin_paid=True
                stage=(self._estate.advance if deep else self._estate.source_stage)(grant-fee);cost=fee+stage.work;self.charge(cost);reason=stage.status
                if deep:
                    qualified=bool(stage.qualified and stage.frontier.frontier_independently_verified)
                    if qualified:assert normalized(stage.frontier)==self._estate.truth
                    partial=bool(stage.qualified and not qualified and stage.status=='unknown_questions_only')
                else:
                    qualified=stage.qualified
                    if qualified:assert stage.source.complete_negative_diagnostics and stage.source.final_current_pin_verified
            else:
                # Actual independent final interval audit, not a prior
                # state bit. No credit for a deferred current output.
                cost=0;z=None;w,req,opt=self.ep.scase
                if self.ssession is None:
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
                    lim=grant-cost if deep else min(grant-cost,512)
                    z=self.ssession.advance_final_hybrid(w,token=self.stoken,budget=lim);cost+=z.work
                    assert not z.execution_permitted and not z.write_permitted
                if z is not None and z.ok and z.final_verified:
                    assert z.lower<=opt<=z.upper;gap=z.upper-z.lower
                    qualified=gap<=(0 if deep else 2);partial=not qualified;reason='audited_interval'
                else:reason='deferred'
                self.charge(cost)
        assert self.work-start==cost and cost<=grant and self.work<=self.ep.cap
        if qualified or partial:assert self.work<=r.deadline
        self.results[key]=(qualified,partial,cost,start,self.work,reason)
    def report(self):
        return {'qualified':sum(z[0] for z in self.results.values()),'partial':sum(z[1] for z in self.results.values()),'work':self.work,'deadline_misses':sum(not z[0] for z in self.results.values()),'per_output':dict(self.results)}

def eligible(rt):
    return [k for k in IDS if k not in rt.results and (k[1]=='1' or k[0]+'1' in rt.results)]
def run_order(b,ep,order):
    rt=DeadlineRuntime(b,ep)
    for k in order:rt.submit(k)
    return rt.report()
def run_policy(b,ep,name):
    rt=DeadlineRuntime(b,ep)
    if name.startswith('block_'):
        order=tuple(k.upper()+s for k in name[-3:] for s in ('1','2'))
        return run_order(b,ep,order)
    while len(rt.results)<len(IDS):
        ee=eligible(rt);rem=rt.remaining
        fee=2+len(ee)*(4 if name=='urgency' else 2)
        if rem>=fee:rt.charge(fee)
        rem=rt.remaining
        if name=='edf':key=min(ee,key=lambda k:(rt.req[k].deadline,IDS.index(k)))
        elif name=='slack':key=min(ee,key=lambda k:(rt.req[k].deadline-rt.req[k].max_work,rt.req[k].deadline,IDS.index(k)))
        elif name=='shortest':key=min(ee,key=lambda k:(rt.req[k].max_work,rt.req[k].deadline,IDS.index(k)))
        elif name=='urgency':
            # Cheap deterministic rule, charge selection; score deadline
            # pressure only from declared max grant and remaining time.
            key=min(ee,key=lambda k:(max(0,rt.req[k].deadline-rt.work)/max(1,rt.req[k].max_work),rt.req[k].deadline,IDS.index(k)))
        else:key=min(ee,key=lambda k:(k[1],rt.req[k].deadline,IDS.index(k)))
        rt.submit(key,rem//(6-len(rt.results)) if name=='equal' else None)
    return rt.report()
def score(r):return (r['qualified'],r['partial'],-r['work'])
def summarize_panel(rows):
    out={}
    for p in POLICIES:
        ar=[r[3][p] for r in rows]
        out[p]={'qualified':sum(z['qualified'] for z in ar),'partial':sum(z['partial'] for z in ar),'work':sum(z['work'] for z in ar),'deadline_misses':sum(z['deadline_misses'] for z in ar),'per_output':{k:sum(z['per_output'][k][0] for z in ar) for k in IDS}}
    return out
def panel(b,h,part):
    rows=[];oracle=[]
    for owner in PARTS[part]:
        for g in range(4):
            for cap in CAPS:
                ep=make(b,h,owner,g,cap,part);ar={p:run_policy(b,ep,p) for p in POLICIES};rows.append((owner,g,cap,ar))
                if owner==PARTS[part][0]:
                    exact=max((run_order(b,ep,order) for order in ORDERS),key=score)
                    oracle.append({'g':g,'cap':cap,'exact_order':score(exact),'best_static':max(map(score,ar.values()))})
    return rows,oracle
def run(h):
    b=bind_hkb_read(h.read);d={'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'explicit six independently qualified outputs, declared synthetic work deadlines/caps; no cross-epistemic ranking, native claim, learning or runtime activation','parts':PARTS,'caps':CAPS,'oracle_orders':len(ORDERS),'oracle_cases_per_part':12}
    for part in PARTS:
        rows,oracle=panel(b,h,part);d[part]={'summary':summarize_panel(rows),'oracle':oracle,'by_cap':{str(c):summarize_panel([r for r in rows if r[2]==c]) for c in CAPS}}
    return d
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();d=run(load_core(a.hkb_core));out=json.dumps(d,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(out+'\n')
    print(out)
