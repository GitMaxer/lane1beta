"""Fresh canonical actual HKB ordinary parity for local exact data types.

Run unchanged in exact base and guarded package; byte-exact canonical
result/receipt/work digest comparison. No hostile hidden-index claim.
"""
import argparse,json,random
from itertools import combinations
from dataclasses import asdict,replace
from hashlib import sha256
from pathlib import Path
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .benchmark_regular_recursive import mixed
from .benchmark_transitive_copy_scc import fresh
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .recursive_reasoning import certified_recursive_read
from .regular_recursive import certified_regular_read
from .linear_recursive import certified_linear_read
from .transitive_copy_scc import certified_transitive_scc_read,expand_transitive_witness,verify_expanded_transitive_witness
from .regular_hypothetical import Proposal,minimal_hypothetical_completion
from .regular_goal_overlays import evaluate_hypothetical_goal_overlays
from .hypothetical_conflicts import minimal_hypothetical_conflicts
from .right_recursive_continuation import issue_right_continuation


def digest(x):return sha256(json.dumps(asdict(x),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def pack(z):return {'digest':digest(z),'work':z.work,'complete':z.complete,'status':getattr(z,'status',None),'reason':getattr(z,'reason',None)}

def run(c):
    b=bind_hkb_read(c.read);rows=[];checks=0
    def pin(w,laws):return caller_catalog_pin(b,w,laws,owner=OWNER,context=S)[0]
    for i in range(48):
        seed=17289317+337*i;rng=random.Random(seed+1);w,q,laws=mixed(c,seed);p=pin(w,laws)
        targets=tuple(v for v,k in w.entities.items() if k==w.schema[q.predicate].target)[:3]
        opts=[(a,r,z) for a,t in w.entities.items() for r,d in w.schema.items() if t==d.domain for z,u in w.entities.items() if u==d.target and not (a==q.subject and r==q.predicate and z in targets)];rng.shuffle(opts)
        ps=tuple(Proposal('p'+str(j),*x) for j,x in enumerate(opts[:6]));pairs=tuple((a.id,d.id) for a,d in combinations(ps,2) if (a.subject,a.predicate)!=(d.subject,d.predicate))[:4]
        a={'seed':seed,'kind':'right_overlay','regular':pack(certified_regular_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL)),'generic':pack(certified_recursive_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL))}
        for method in ('literal','packed','packed_reverse'):
            z=evaluate_hypothetical_goal_overlays(b,w,p,q,laws,targets=targets,proposals=ps,pairs=pairs,declared_universe=True,total_work_units=1000000,budget=FULL,method=method,evidence='witness');a[method]=pack(z)
        a['full_completion']=pack(minimal_hypothetical_completion(b,w,p,q,laws,target=targets[0],proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL,method='symbolic'))
        a['conflict']=pack(minimal_hypothetical_conflicts(b,w,p,q,laws,target=targets[0],proposals=ps,declared_universe=True,total_work_units=1000000,budget=FULL,method='projected'))
        rows.append(a);checks+=7
    for i in range(48):
        seed=18104231+311*i;w,q,laws,_=fresh(c,seed);p=pin(w,laws);z=certified_transitive_scc_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL)
        a={'seed':seed,'kind':'transitive','specialized':pack(z),'generic':pack(certified_recursive_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL))};checks+=2
        if z.complete and z.result.values:
            t=z.result.values[-1].object;x=expand_transitive_witness(z.result,t,total_work_units=1000000,budget=FULL);v=verify_expanded_transitive_witness(b,w,laws,z.result,x,pin=p,query=q,budget=FULL)
            a['expanded']=pack(x);a['expanded_verify']={'digest':digest(v),'work':v.work,'ok':v.ok};checks+=2
        rows.append(a)
    for i in range(16):
        seed=19078317+313*i;rng=random.Random(seed);n=rng.randrange(4,16);w,q,laws=fixture(c,n,[(a,b) for a in range(n) for b in range(n) if rng.random()<.14],direction='right',seed=i%2==0)
        p=pin(w,laws);t=object();issue=issue_right_continuation(b,w,p,q,laws,token=t,total_work_units=1000000,admission_budget=100000,verification_reserve=200000,budget=FULL)
        a={'seed':seed,'kind':'narrow','linear':pack(certified_linear_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL)),'regular':pack(certified_regular_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL)),'continuation_issue_work':issue.work,'continuation_issue_status':issue.status,'continuation_issue_reason':issue.reason};checks+=3
        if issue.session is not None:
            z=issue.session.advance_final(w,token=t,budget=1000000);a['continuation_final']={'digest':digest(z),'work':z.total_work,'complete':z.complete,'status':z.status,'reason':z.reason};checks+=1
        rows.append(a)
    return {'ordinary_worlds':len(rows),'exact_digest_and_work_checks':checks,'rows':rows,'scope':'canonical actual HKB only; query-local exact class check strengthens existing paid row/role validation, not hostile hidden-index integrity'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='rows'})
