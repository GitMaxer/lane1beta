"""Prospective actual typed central-linear panel, equal full proof/cert budget."""
from collections import Counter
from itertools import product
import random,json,argparse
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core
from .benchmark_recursive_reasoning import FULL,S,oracle,actual
from .test_central_linear_recursive import fixture,solve
from .hkb_direct import bind_hkb_read
from .recursive_reasoning import certified_recursive_read,verify_recursive

def cases(h):
    for i in range(72):
        seed=26163215+i*151;rng=random.Random(seed);n=rng.randrange(3,10);edges=[(a,p,z) for a,p,z in product(range(n),('p','q','t','u'),range(n)) if rng.random()<.14]
        w,q,laws=fixture(h,n,edges,guarded=i%3==0,guards=[(a,rng.choice(('yes','no'))) for a in range(n) if rng.random()<.8],terminal=i%7!=0,qrole='k' if i%2 else 'h')
        if i%4==0:laws=(*laws,h.Law('other-central',('q','k','p'),'h'),h.Law('left',('h','q'),'k'),h.Law('right',('p','k'),'h'))
        yield str(seed),'small',w,q,laws
    for n,kind,arm in product((12,24,48,80),('chain','cycle','branch','dense','guarded'),(0,1)):
        rng=random.Random(26170927+n*1759+arm*971+sum(map(ord,kind)));edges=[(i,'p',i+1) for i in range(n-1)]+[(i,'q',i+1) for i in range(n-1)]+[(n//2,'t',n//2+1)]
        if kind in ('cycle','dense'):edges.extend(((n-1,'p',0),(n-1,'q',0)))
        if kind in ('branch','dense','guarded'):edges.extend((i,p,i+2) for i in range(n-2) for p in ('p','q'))
        if kind=='dense':edges.extend((i,p,(i+off)%n) for i in range(n) for p in ('p','q') for off in (3,7))
        if arm:edges.extend((i,'t',(i+1)%n) for i in range(0,n,5));edges.extend((i,'u',(i+2)%n) for i in range(0,n,7))
        w,q,laws=fixture(h,n,edges,guarded=kind=='guarded',guards=[(i,'yes') for i in range(n) if i%7!=6],qrole='k' if arm else 'h')
        if arm:laws=(*laws,h.Law('other-central',('q','k','p'),'h'),h.Law('left',('h','q'),'k'))
        yield f'{n}-{kind}-{arm}',kind,w,q,laws

def run(h):
    b=bind_hkb_read(h.read);rows=[];counts=Counter();caps=(4096,16384,65536,262144,1000000);threshold={str(c):Counter() for c in caps}
    for name,kind,w,q,laws in cases(h):
        exp=oracle(w,q,laws);row={'name':name,'kind':kind,'expected':len(exp[1])};counts['worlds']+=1
        p=None
        for m in ('shared','scalar','delta','dirty_scan','scan'):
            if m in ('shared','scalar'):a,p=solve(b,w,q,laws,m)
            else:a=certified_recursive_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL,method=m)
            assert a.work<=1000000
            row[m]={'complete':a.complete,'work':a.work,'read':a.read_work,'verify':a.verification_work,'reason':a.reason}
            if a.complete:
                assert actual(a.result)==exp,(name,m,actual(a.result),exp);counts['exact']+=1
                row[m]['nodes']=len(a.result.nodes);row[m]['demands']=len(a.result.demand_keys);row[m]['rank']=max((n.rank for n in a.result.nodes),default=0)
                for cap in caps:
                    if a.work<=cap:threshold[str(cap)][m]+=1
                if m=='shared':
                    assert verify_recursive(b,w,laws,a.result,pin=p,query=q,budget=FULL,completeness_mode='closure').ok;counts['external_verify']+=1
                    z,_=solve(b,w,q,laws,m,cap=a.work-1);assert not z.complete and z.result is None and z.work<=a.work-1;counts['actual_cap_replay']+=1
            else:assert a.result is None
        rows.append(row)
    agg={}
    for k in ('small','chain','cycle','branch','dense','guarded'):
        r=[x for x in rows if x['kind']==k];q=[(x['shared']['work'],min(x[m]['work'] for m in ('delta','dirty_scan','scan') if x[m]['complete'])) for x in r if x['shared']['complete'] and any(x[m]['complete'] for m in ('delta','dirty_scan','scan'))];s=[(x['shared']['work'],x['scalar']['work']) for x in r if x['shared']['complete'] and x['scalar']['complete']]
        agg[k]={'n':len(r),'complete':{m:sum(x[m]['complete'] for x in r) for m in ('shared','scalar','delta','dirty_scan','scan')},'vs_best_n':len(q),'vs_best_wins':sum(a<b for a,b in q),'vs_best_median':median(a/b for a,b in q) if q else None,'vs_scalar_median':median(a/b for a,b in s) if s else None,'vs_best_work':[sum(a for a,b in q),sum(b for a,b in q)]}
    return {'counts':counts,'aggregate':agg,'threshold':threshold,'rows':rows}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
