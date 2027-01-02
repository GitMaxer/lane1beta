"""Independent fresh shifted typed/conflict-rich current finite menus."""
import argparse,json,random
from itertools import combinations
from pathlib import Path
from .benchmark_proofs_hkb import load_core
from .benchmark_recursive_reasoning import S
from .benchmark_regular_recursive import mixed
from .benchmark_regular_goal_overlays import run,menu,larger
from .proofs import Query
from .regular_hypothetical import Proposal


def conflict_world(c,seed,n,variant):
    rng=random.Random(seed);aa=[f'ca{i}' for i in range(n)];bb=[f'cb{i}' for i in range(n)];vals=[f'cv{i}' for i in range(6)]
    e={x:'A' for x in aa}|{x:'B' for x in bb}|{x:'V' for x in vals}|{'yes':'Flag','no':'Flag'}
    roles=(c.Role('h','A','V',False),c.Role('k','B','V',False),c.Role('e','A','B',False),c.Role('f','B','A',False),c.Role('t','A','V',False),c.Role('u','B','V',False),c.Role('g','A','Flag',True),c.Role('w','B','Flag',True))
    # ca2 is actual ambiguous but unvisited at current root. cb1 is the
    # only bridge to it; ca1 holds an actual independent terminal.
    rows=[(bb[0],'f',aa[1],'good-path'),(bb[1],'f',aa[2],'bad-path'),(bb[0],'w','yes','g0'),(bb[1],'w','yes','g1'),(aa[1],'g','yes','g2'),(aa[2],'g','yes','bad-y'),(aa[2],'g','no','bad-n'),(aa[1],'t',vals[1],'actual-seed')]
    if variant in (0,3):rows.append((aa[0],'g','yes','root-g'))
    if variant==2:rows.append((aa[0],'g','no','root-g'))
    if variant==1:rows.append((aa[0],'e',bb[0],'root-good-edge'))
    if variant==3:rows.append((aa[0],'h',vals[0],'current-observed'))
    for i in range(3,n):
        rows.append((bb[i],'f',aa[i],'hidden-edge'));rows.append((bb[i],'w','yes','hidden-g'))
        rows.append((aa[i],'t',rng.choice(vals),'hidden-t'));rows.append((aa[i],'g','yes','hidden-g2'))
        if i+1<n:rows.append((aa[i],'e',bb[i+1],'hidden-cycle'))
    w=c.Map(e,roles,tuple(c.Fact(f'f{i}',S,a,p,z,s) for i,(a,p,z,s) in enumerate(rows)))
    laws=(c.Law('AtoB',('e','k'),'h',guard=('g','yes')),c.Law('BtoA',('f','h'),'k',guard=('w','yes')),c.Law('Aterm',('t',),'h'),c.Law('Bterm',('u',),'k'))
    return w,Query(aa[0],'h'),laws


def transfer_menu(w,q,laws,seed,large):
    if q.subject!='ca0':return menu(w,q,laws,seed,large)
    rng=random.Random(seed);goals=('cv0','cv1','cv2');slots=(('ca0','g'),('ca0','e'),('ca0','t'),('ca2','g'),('cb1','u'))
    ps=[]
    for a,p in slots:
        for v in sorted(x for x,k in w.entities.items() if k==w.schema[p].target):ps.append(Proposal('p'+str(len(ps)),a,p,v))
    ps=tuple(ps);a=next(p.id for p in ps if (p.subject,p.predicate,p.object)==('ca0','g','yes'));b=next(p.id for p in ps if (p.subject,p.predicate,p.object)==('ca0','e','cb1'))
    possible=[(x.id,y.id) for x,y in combinations(ps,2) if (x.subject,x.predicate)!=(y.subject,y.predicate) and {x.id,y.id}!={a,b}];rng.shuffle(possible)
    return goals,ps,tuple([(a,b),*possible[:19]])


def protocol(c):
    cases=[]
    for i in range(36):
        seed=9827101+373*i;cases.append((seed,'shifted_mixed',False,*mixed(c,seed)))
    for i in range(12):
        seed=9918839+311*i;reg=('sparse','dense','guarded')[i%3];n=(14,18,26,34)[i//3];cases.append((seed,'shifted_'+reg,True,*larger(c,seed,n,reg)))
    for i in range(24):
        seed=10047121+293*i;cases.append((seed,'conflict_rich',True,*conflict_world(c,seed,8+i%7,i%4)))
    return cases

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();c=load_core(a.hkb_core);r=run(c,protocol(c),transfer_menu);Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
