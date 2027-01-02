"""Fresh actual canonical same-call reused/selected alternatives parity."""
import argparse,json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_portfolio import mk
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .samecall_logical_reuse import orchestrate_reused
from .logical_orchestration import LogicalTask,orchestrate
from .logical_alternatives import LogicalAlternativeTask,NavigationIntent,NavigationBatch,read_logical_alternatives
from .shared_logical_alternatives import read_shared_logical_alternatives
from .extraction import GraphRequest,NavigationSeed


def pack(x):return {'digest':sha256(json.dumps(asdict(x),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),'work':x.work,'status':x.status}

def run(c):
    b=bind_hkb_read(c.read);rows=[];num=0
    families=('narrow_left','narrow_right','left_regular','right_regular','both_regular','mixed_general')
    for i in range(48):
        seed=24117113+337*i;family=families[i%len(families)];n=7+i%10;w,q,laws=mk(c,family,n,seed);scope='scope'
        p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope);t=LogicalTask(p,laws,q)
        z={'seed':seed,'family':family,'reused':pack(orchestrate_reused(b,w,t,budget=100000)),'ordinary':pack(orchestrate(b,w,t,budget=100000))};num+=2
        same=[a for a,k in w.entities.items() if k==w.schema[q.predicate].domain and a!=q.subject]
        if same:
            cue=(1.,)+(0.,)*63;req=GraphRequest(OWNER,w.version,scope,(q.predicate,),cue=cue,active_zones=(0,),min_score=.9,expected_scope_version=w.scope_versions.get(scope,''));nav=NavigationBatch(OWNER,w.version,scope,(NavigationSeed(q.subject,0,cue),NavigationSeed(same[0],0,(1.,1.e-8)+(0.,)*62)))
            task=LogicalAlternativeTask(NavigationIntent(req),p,laws)
            z['sequential']=pack(read_logical_alternatives(b,w,task,nav,budget=200000))
            z['shared_sequential']=pack(read_shared_logical_alternatives(b,w,task,nav,budget=200000,policy='shared_sequential'))
            z['shared_fair']=pack(read_shared_logical_alternatives(b,w,task,nav,budget=200000,policy='shared_fair'));num+=3
        rows.append(z)
    return {'ordinary_worlds':len(rows),'exact_digest_and_work_checks':num,'rows':rows,'scope':'canonical actual same-call recursive and selected alternatives, exact prior package vs local type guards and private admission correction'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='rows'})
