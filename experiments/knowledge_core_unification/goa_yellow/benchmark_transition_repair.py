"""Fresh actual HKB relevant-change right-linear closure qualification."""
import argparse,json
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL
from .benchmark_revision_repair import oracle_scope,sem
from .benchmark_revision_slot_gate import sequence,complex_sequence
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_recursive import certified_regular_read
from .linear_recursive import certified_linear_read
from .recursive_transition_repair import repair_right_transitions
from .recursive_revision import revised_recursive_read
def run(c):
    b=bind_hkb_read(c.read);rows=[];errors=[];caps=(4096,16384,65536,262144);wins={str(x):Counter() for x in caps}
    fixtures=[(g,n,r) for g,n,r in product(('narrow','complex'),(24,72,144),('mixed','relevant_heavy'))]
    for i,(g,n,reg) in enumerate(fixtures):
        q,steps=(sequence if g=='narrow' else complex_sequence)(c,'right',n,reg,381291+i*779)
        handle=prior=None
        for j,(event,w,scope,laws) in enumerate(steps):
            pin,cost=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope)
            expect=oracle_scope(w,q,laws,scope)
            row=dict(grammar=g,n=n,regime=reg,step=j,event=event,expected=expect[0],values=len(expect[1]))
            def call(mode,cap):
                if cost>cap:return None,cap
                kw=dict(total_work_units=cap-cost,budget=FULL)
                if mode=='repair':r=repair_right_transitions(b,w,pin,q,laws,previous=handle,**kw)
                elif mode=='prior_tree':r=revised_recursive_read(b,w,pin,q,laws,prior,orientation='right',mode='repair',**kw)
                elif mode=='strong':r=certified_linear_read(b,w,pin,q,laws,**kw) if g=='narrow' and len(laws)==3 else certified_regular_read(b,w,pin,q,laws,**kw)
                else:r=certified_regular_read(b,w,pin,q,laws,**kw)
                assert r.work+cost<=cap
                if r.complete and sem(r.result)!=expect:errors.append((g,n,reg,j,mode,cap,'oracle_mismatch'))
                if not r.complete and r.result is not None:errors.append((g,n,reg,j,mode,cap,'partial_exposed'))
                return r,r.work+cost
            modes=('repair','cold','strong','prior_tree')
            newh=newp=None
            for m in modes:
                rr,used=call(m,FULL.max_work_units)
                if not rr.complete:errors.append((g,n,reg,j,m,'incomplete_full',rr.reason))
                row[m]=dict(work=used,complete=rr.complete)
                if m=='repair':
                    newh=rr.handle
                    row[m].update(reused=rr.reused,rebuilt=rr.rebuilt,stored_entries=rr.stored_entries)
                if m=='cold':newp=rr.result
                if j:
                    for cap in caps:
                        z,_=call(m,cap)
                        wins[str(cap)][m]+=int(z is not None and z.complete)
            handle,prior=newh,newp;rows.append(row)
    summary={}
    for g in ('narrow','complex'):
        same=[r for r in rows if r['grammar']==g];warm=[r for r in same if r['step']]
        summary[g]=dict(snapshots=len(same),full_work={m:sum(r[m]['work'] for r in same) for m in ('repair','cold','strong','prior_tree')},warm_median_ratio=median(r['repair']['work']/r['strong']['work'] for r in warm),warm_wins=sum(r['repair']['work']<r['strong']['work'] for r in warm),reused=sum(r['repair']['reused'] for r in warm))
    return dict(rows=rows,summary=summary,equal_caps=wins,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2));assert not d['errors']
