"""Final hardened symbolic replay on frozen benchmark inputs (not new data)."""
import argparse,json
from pathlib import Path
from itertools import product
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_hypothetical import minimal_hypothetical_completion,verify_hypothetical_completion
from .benchmark_regular_hypothetical import small,large
from .benchmark_hypothetical_typed_transfer import small as typed_small,large as typed_large

def run(c,prior,transfer):
    b=bind_hkb_read(c.read);cases=[]
    for i in range(48):
        count=(6,8,10)[i%3];w,q,laws,target,ps=small(c,2570087+i*131,count)
        cases.append(('base','small',str(i),w,q,laws,target,ps))
    for reg,count in product(('disjoint','guarded','chain','none'),(12,16,20,24,32,40)):
        w,q,laws,target,ps,_=large(c,reg,count);cases.append(('base',reg,str(count),w,q,laws,target,ps))
    for i in range(36):
        n=(6,8,10)[i%3];w,q,laws,t,ps=typed_small(c,2770131+i*313,n);cases.append(('transfer','typed-small',i,w,q,laws,t,ps))
    for i,(reg,n) in enumerate(product(('disjoint','guarded','conflict','none'),(14,18,22,28,36,48))):
        w,q,laws,t,ps,_=typed_large(c,reg,n,2990183+i*419);cases.append(('transfer',reg,n,w,q,laws,t,ps))
    ref={(series,r['group'],r['label']):r for series,p in (('base',prior),('transfer',transfer)) for r in p['rows']}
    errors=[];valid=0;plans=0
    for series,g,label,w,q,laws,t,ps in cases:
        p,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
        old=ref[series,g,label]['symbolic']
        r=minimal_hypothetical_completion(b,w,p,q,laws,target=t,proposals=ps,total_work_units=FULL.max_work_units-fee,budget=FULL,declared_universe=True)
        if not r.complete or (r.work+fee,r.subset_checks,len(r.plans),len(r.rejected_conflict_masks))!=(old['work'],old['checks'],old['plans'],old['conflicting_masks']):errors.append((series,g,label,'metric_parity'))
        v=verify_hypothetical_completion(b,w,p,q,laws,r,target=t,proposals=ps,declared_universe=True,total_work_units=FULL.max_work_units,budget=FULL)
        valid+=int(v.ok);plans+=len(r.plans)
        if not v.ok:errors.append((series,g,label,'final_verify',v.reason))
    return dict(cases=len(cases),symbolic_measured_work_and_plan_count_parity=len(cases)-sum(1 for x in errors if x[-1]=='metric_parity'),final_external_verifications=valid,plans=plans,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--prior',required=True);p.add_argument('--transfer',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core),json.loads(Path(a.prior).read_text()),json.loads(Path(a.transfer).read_text()));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2));assert not d['errors']
