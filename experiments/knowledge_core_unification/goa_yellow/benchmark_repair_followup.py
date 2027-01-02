"""Fresh detached actual HKB external-revision panel; no real HKB edit."""
import argparse,json,random
from dataclasses import replace
from collections import Counter
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_repair_reasoning import FULL,S,oracle,compare
from .benchmark_repair_questions import QB,multiplexer,decisions,independent_outputs
from .law_catalog import caller_catalog_pin
from .hkb_direct import bind_hkb_read
from .repair_reasoning import certified_repair_analysis
from .repair_questions import plan_questions
from .repair_followup import followup
def run(core):
    b=bind_hkb_read(core.read);qb=replace(QB,max_questions=2);rows=[];errors=[];caps=(1024,4096,16384,65536);pooled={cap:Counter() for cap in caps}
    families=[('mux',multiplexer(core,278000+i,('balanced','unknown','clash')[i%3])) for i in range(24)]+[('decisions',decisions(core,279000+i,3+i%2)) for i in range(28)]+[('independent',independent_outputs(core,i)) for i in range(3,8)]
    for i,(fam,(w,q,laws)) in enumerate(families):
        rng=random.Random(277000+i)
        # Some fresh fixtures explicitly fit their law to the current scope.
        if i%7==0:laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in laws)
        p,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        old=certified_repair_analysis(b,w,p,q,laws,total_work_units=1000000,budget=FULL,shared=True,indexed=True,completeness_mode='partition')
        if not old.complete:errors.append((i,'old',old.reason));continue
        plan=plan_questions(b,w,laws,old.result,pin=p,query=q,budget=qb,repair_budget=FULL,method='exact_capacity')
        if not plan.plan_complete:errors.append((i,'plan',plan.reason));continue
        k=plan.nodes[0].slot
        if k is None:continue
        rs=w.lookup(S,*k);vs=sorted({r.obj for r in rs});v=rng.choice(vs);alt=next(x for x in vs if x!=v);new=next(x for x in sorted(w.entities) if x not in vs)
        revisions={
            'resolved':w.revise(retract=tuple(r.key for r in rs if r.obj!=v)),
            'corroborating':w.revise(add=(core.Fact('external-c',S,*k,v,'external'),)),
            'missing':w.revise(retract=tuple(r.key for r in rs)),
            'new_alternative':w.revise(add=(core.Fact('external-n',S,*k,new,'external'),)),
            'resolved_plus_head':w.revise(retract=tuple(r.key for r in rs if r.obj!=v),add=(core.Fact('external-h',S,q.subject,q.predicate,next(x for x in sorted(w.entities) if x not in {f.obj for f in w.lookup(S,q.subject,q.predicate)}),'external'),))
        }
        for kind,nw in revisions.items():
            np,npc=caller_catalog_pin(b,nw,laws,owner=OWNER,context=S)
            kw=dict(pin=np,query=q,total_work_units=1000000,repair_budget=FULL,question_budget=qb)
            a=followup(b,w,laws,old.result,plan,nw,laws,**kw);c=followup(b,w,laws,old.result,plan,nw,laws,**kw,mode='cold')
            e=oracle(nw,q,laws)
            if a.current is not None and not compare(a.current,e):errors.append((i,kind,'current_oracle'))
            if e is None and (a.complete or a.answered):errors.append((i,kind,'stale_advanced'))
            if kind=='corroborating' and (a.answered or (e is not None and not a.complete)):errors.append((i,kind,'corroboration'))
            if kind=='missing' and a.answered:errors.append((i,kind,'missing_advanced'))
            if kind=='new_alternative' and a.complete:errors.append((i,kind,'new_alt_advanced'))
            if a.complete and (not c.complete or a.actual!=c.actual or a.answered!=c.answered):errors.append((i,kind,'cold_parity'))
            if kind=='resolved' and e is not None and (not a.complete or not a.answered):errors.append((i,kind,'resolved_unadvanced',a.reason))
            if a.complete:
                for cap in caps:
                    for m,full in (('validate',a),('cold',c)):
                        x=followup(b,w,laws,old.result,plan,nw,laws,**(kw|{'total_work_units':max(0,cap-npc)}),mode=m)
                        if x.work+min(cap,npc)>cap or (x.complete and (x.actual!=full.actual or x.answered!=full.answered)):errors.append((i,kind,cap,m,'pooled_mismatch'))
                        pooled[cap][m]+=x.complete
            rows.append(dict(i=i,family=fam,kind=kind,status=a.status,reason=a.reason,complete=a.complete,answered=len(a.answered),oracle_current=a.current is not None,stale=e is None,pin_cost=npc,validation=a.work,cold=c.work,current_only=a.current_work,cold_current_plus_plan=c.current_work+c.planning_work,old_verify=a.old_verification_work,replan=c.planning_work))
    ok=[r for r in rows if r['complete']]
    return dict(rows=rows,summary=dict(revisions=len(rows),fixtures=len({r['i'] for r in rows}),errors=errors,oracle_current=sum(r['oracle_current'] for r in rows),pooled_actual={str(k):dict(v) for k,v in pooled.items()},status=dict(Counter(r['status'] for r in rows)),reasons=dict(Counter(r['reason'] for r in rows)),qualified=len(ok),validated_work=sum(r['validation'] for r in ok),cold_work=sum(r['cold'] for r in ok),current_only_cold_total=sum(r['cold_current_plus_plan'] for r in ok),median_validation_vs_cold=median(r['validation']/r['cold'] for r in ok),median_validation_vs_cold_no_old_verify=median(r['validation']/r['cold_current_plus_plan'] for r in ok)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps(d['summary'],indent=2));assert not d['summary']['errors']
