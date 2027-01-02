"""Fresh actual finite observed-count algorithm selection, detached research."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
from fractions import Fraction as F
from math import prod
from benchmark_u16_tight_reach_voi import upper_cp
from experiments.knowledge_core_unification.goa_yellow.benchmark_extraction import load_core
from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
from experiments.knowledge_core_unification.goa_yellow.observed_conjunctive import _current
from experiments.knowledge_core_unification.goa_yellow.observed_cutset_pre_deterministic import CutsetIntent,CutsetBudget,read_cutset_count
from experiments.knowledge_core_unification.goa_yellow.test_observed_cutset_groups import group_fixture
from experiments.knowledge_core_unification.goa_yellow.test_observed_cutset import TOPO
from experiments.knowledge_core_unification.goa_yellow.benchmark_observed_treewidth import raw_count
SPLITS={'fit':881001,'cal':882001,'gate':883001,'held':884001}
CAPS=(32768,131072,524288);METHODS=('condition_bucket','condition_grouped','condition_stream','direct_stream')
CONTROLS=(*METHODS,'shape','probe')
REGIMES=('complete','duplicate_classes','duplicate_filtered','functional','sparse','dense','skew','conflict')
class Limit(Exception):pass
def probe(binding,w,p,cutset,cap=4096):
    used=0
    def pay(n):
        nonlocal used
        if n>cap-used:raise Limit
        used+=n
    try:
        pay(4)
        if not _current(binding,w,p):return dict(ok=False,work=used,reason='current')
        ds={}
        for v in p.variables:
            pay(1+len(v.subjects)*2);ds[v.name]=set(v.subjects)
            assert all(w.entities.get(x)==v.kind for x in v.subjects)
        by={v.name:v for v in p.variables};allowed=possible=dup=pair=0
        for atom in p.atoms:
            pay(4);r=w.schema[atom.role];var=by[atom.left];dom=ds[atom.right]
            assert (r.domain,r.target)==(var.kind,by[atom.right].kind)
            idxs=tuple(dict.fromkeys((0,len(var.subjects)//2,len(var.subjects)-1)));sets=[]
            for j in idxs:
                pay(2);s=var.subjects[j];rows=w.lookup(p.context,s,atom.role)
                pay(3*len(rows)+1)
                vals={f.obj for f in rows};out=set()
                if not ((r.functional or p.strict_singleton) and len(vals)>1):
                    for f in rows:
                        if f.obj in dom and (atom.source_group is None or f.source==atom.source_group) and (atom.left!=atom.right or f.obj==s):out.add(f.obj)
                allowed+=len(out);possible+=1 if atom.left==atom.right else len(dom);sets.append(out)
            # Duplicate sample projection can be meaningful even if both empty,
            # but low density takes priority; sample never certifies full group.
            for j in range(len(sets)):
                for k in range(j):
                    pay(1+len(sets[j])+len(sets[k]));pair+=1;dup+=sets[j]==sets[k]
        pay(4)
        if not _current(binding,w,p):return dict(ok=False,work=used,reason='final_current')
        return dict(ok=True,work=used,allowed=allowed,possible=possible,duplicates=dup,pairs=pair,cutsets=len(cutset),large=max(map(len,ds.values()))>8)
    except Limit:return dict(ok=False,work=used,reason='probe_limit')
def probe_method(f):
    if not f['ok'] or f['allowed']*4<=f['possible']:return 'direct_stream'
    if f['duplicates']*2>=f['pairs'] or f['allowed']*4>=3*f['possible']:return 'condition_grouped'
    return 'condition_bucket'
def signature(f):
    if not f['ok']:return None
    d=0 if 4*f['allowed']<=f['possible'] else 2 if 4*f['allowed']>3*f['possible'] else 1
    return (d, f['duplicates']*2>=f['pairs'], f['cutsets'],f['large'])
def solve(b,w,i,m,cap,fee,truth,slots):
    assert 0<=fee<=cap
    z=read_cutset_count(b,w,i,budget=cap-fee,method=m)
    assert z.work_units+fee<=cap and not (z.logical_proof or z.global_fact_completeness or z.execution_permitted or z.write_permitted)
    if z.count_independently_verified:
        assert z.current_pin_verified and z.pattern_count==truth and z.slots==slots
    else:assert z.pattern_count is None and not(z.conditions or z.current_edges or z.selected or z.expanded_patterns)
    return dict(ok=int(z.count_independently_verified),work=z.work_units+fee,method=m,feature_work=fee,reason=z.reason)
def evaluate(h,b,part):
    rows=[]
    for j in range(96):
        seed=SPLITS[part]+19*j;rng=random.Random(seed+809)
        kind=rng.choice(tuple(TOPO));regime=rng.choice(REGIMES if part!='held' else (*REGIMES,'sparse','conflict','skew'))
        n=rng.choice((4,6,8) if part!='held' else (5,9,12))
        w,p,cutset,order=group_fixture(h,seed,n,kind,regime);i=CutsetIntent(p,cutset,order)
        truth,slots,*_=raw_count(w,p,CutsetBudget().tree.pattern.max_patterns)
        f=probe(b,w,p,cutset);shape='direct_stream' if prod(len(v.subjects) for v in p.variables)<=4096 else 'condition_grouped';sf=2+len(p.variables)
        pf=f['work']+6
        results={}
        for cap in CAPS:
            fixed={m:solve(b,w,i,m,cap,0,truth,slots) for m in METHODS}
            paid={m:solve(b,w,i,m,cap,pf,truth,slots) for m in METHODS}
            fixed['shape']=solve(b,w,i,shape,cap,sf,truth,slots)
            fixed['probe']=paid[probe_method(f)]
            results[cap]={'static':fixed,'paid':paid}
        rows.append(dict(seed=seed,kind=kind,regime=regime,n=n,truth=truth,feature=f,results=results))
        if j%24==23:print(part,j+1,flush=True)
    return rows
def stats(z):return dict(n=len(z),complete=sum(x['ok'] for x in z),work=sum(x['work'] for x in z))
def rank(z):s=stats(z);return -s['complete'],s['work']
def compare(a,b,rows):
    old=stats(a);new=stats(b);groups=defaultdict(lambda:[0,0]);wins=loss=0;ma=mb=0
    for x,y,r in zip(a,b,rows):
        for g in ('kind:'+r['kind'],'regime:'+r['regime']):
            groups[g][0]+=x['ok'];groups[g][1]+=y['ok']
        wins+=y['ok']>x['ok'];loss+=y['ok']<x['ok']
        if x['ok']==y['ok']:ma+=x['work'];mb+=y['work']
    return dict(delta=new['complete']-old['complete'],wins=wins,loss=loss,matched_old=ma,matched_new=mb,matched_ratio=mb/ma if ma else 1,work_ratio=new['work']/old['work'] if old['work'] else 1,group_loss={g:v for g,v in groups.items() if v[1]<v[0]})
def rowscore(rs,cap,m,field='static'):
    return [r['results'][str(cap) if str(cap) in r['results'] else cap][field][m] for r in rs]
def best(rs,cap,field):
    out=[]
    for r in rs:
        z=r['results'][cap][field];out.append(min(z.values(),key=lambda x:(-x['ok'],x['work'],x['method'])))
    return out
def fit(rs,cap,champ):
    tab={};groups=defaultdict(list)
    for r in rs:
        s=signature(r['feature'])
        if s is not None:groups[s].append(r)
    for s,grp in groups.items():
        if len(grp)<8:continue
        # Compare actual paid challenger vs strongest uncharged FIT control;
        # where champion is shape/probe, use actual charged route. This is
        # stricter than dropping preflight cost from the challenger.
        base=rowscore(grp,cap,champ);eligible=[]
        for m in METHODS:
            z=rowscore(grp,cap,m,'paid');d=compare(base,z,grp)
            upper=float(upper_cp(len(grp),d['loss'],F(1,20*3*32*4)))
            if not d['loss'] and upper<=.20 and (d['delta']>=1 or d['delta']==0 and d['work_ratio']<=.9):
                eligible.append((rank(z),m,upper))
        if eligible:tab[s]=min(eligible)[1]
    return tab
def report(parts):
    summary={};champ={};tables={}
    for cap in CAPS:
        fitrs=parts['fit'];ch=min(CONTROLS,key=lambda m:(rank(rowscore(fitrs,cap,m)),m));champ[cap]=ch
        opp={}
        for part in ('fit','cal'):
            rs=parts[part];a=rowscore(rs,cap,ch);b=best(rs,cap,'paid');d=compare(a,b,rs);opp[part]=d['delta']>=3 or d['delta']==0 and d['work_ratio']<=.95
        tab=fit(fitrs,cap,ch) if all(opp.values()) else {};tables[cap]=dict(opportunity=opp,table=[(s,m) for s,m in sorted(tab.items())])
        active=bool(tab)
        for part,rs in parts.items():
            z={m:rowscore(rs,cap,m) for m in CONTROLS};z['oracle_paid']=best(rs,cap,'paid');z['oracle_free']=best(rs,cap,'static')
            out=dict(stats={m:stats(v) for m,v in z.items()},paired={m:compare(z[ch],v,rs) for m,v in z.items()})
            if active:
                vals=[];sw=[]
                for r,old in zip(rs,z[ch]):
                    s=signature(r['feature']);m=tab.get(s)
                    # In this detached diagnostic no free future-probe fallback.
                    # If champion already probes, its own charged result can be
                    # used; otherwise pay current probe and rerun champion's
                    # actual method under residual grant (paid equivalent).
                    fallback=r['results'][cap]['paid'][old['method']]
                    val=r['results'][cap]['paid'][m] if m else fallback
                    vals.append(val);sw.append(bool(m and m!=old['method']))
                ds={m:compare(v,vals,rs) for m,v in z.items() if m in CONTROLS};loss=sum(s and v['ok']<o['ok'] for s,v,o in zip(sw,vals,z[ch]));ns=sum(sw);upper=float(upper_cp(ns,loss,F(1,20*12)))
                gate=all(not d['group_loss'] and (d['delta']>=3 or d['delta']>=0 and d['work_ratio']<=.95) for d in ds.values()) and not loss and upper<=.2
                out['learn']=dict(stats=stats(vals),switches=ns,loss=loss,upper=upper,comparisons=ds,gate=gate)
                if part in ('cal','gate'):active=gate
            summary.setdefault(part,{})[cap]=out
    return dict(champion=champ,tables=tables,summary=summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    h=load_core(a.hkb_core);b=bind_hkb_read(h.read);parts={s:evaluate(h,b,s) for s in SPLITS}
    result=dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('COUNT_TIER_ROUTING_PROTOCOL.md').read_bytes()).hexdigest(),parts=parts,**report(parts),production_admitted=False)
    Path(a.output).write_text(json.dumps(result,sort_keys=True)+'\n');print(result['champion'],result['tables'])
