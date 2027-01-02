"""Prospective independent typed DAG revision transfer, fresh topology families."""
import argparse,json,random
from pathlib import Path
from statistics import median
from collections import Counter
from .benchmark_proofs_hkb import load_core
from .benchmark_nested_reasoning import FULL,VERIFY,SCOPE,oracle,actual
from .benchmark_nested_catalog_prefix import CB
from .benchmark_nested_revision_verify import candidate
from .hkb_direct import bind_hkb_read
from .proofs import Query
from .nested_revision_verify import verify_revision

def fixture(core,seed,width,branch):
    rng=random.Random(seed);levels=[['root'],[f'a{i}' for i in range(width+1)],[f'b{i}' for i in range(width)],[f'c{i}' for i in range(width)],[f'd{i}' for i in range(width)]]
    types={x:f'T{i}' for i,names in enumerate(levels) for x in names}|{'yes':'Flag','no':'Flag'}
    roles=[core.Role('start','T0','T1',False),core.Role('m0','T1','T3',False),core.Role('m1','T1','T4',False),core.Role('h','T0','T4',False),core.Role('g','T1','Flag',True)]
    edges=[]
    for j in range(3):
        for k in range(branch):
            pred=f'r{j}_{k}';roles.append(core.Role(pred,f'T{j+1}',f'T{j+2}',False))
            for x in levels[j+1]:
                for y in rng.sample(levels[j+2],rng.randint(1,min(3,width))):edges.append((x,pred,y,f's{rng.randrange(10)}'))
    for x in levels[1][:-1]:edges.append(('root','start',x,'root'))
    for x in levels[1][:-1]:
        if rng.random()<.78:edges.append((x,'g',rng.choice(('yes','no')),'guard'))
    laws=[]
    for k in range(branch):
        laws.append(core.Law(f'prefix{k}',(f'r0_{k}',f'r1_{rng.randrange(branch)}'),'m0',guard=('g',rng.choice(('yes','no'))) if rng.random()<.5 else None))
        laws.append(core.Law(f'suffix{k}',('m0',f'r2_{k}'),'m1',guard=('g','yes') if rng.random()<.2 else None))
    laws.append(core.Law('outer',('start','m1'),'h'))
    facts=tuple(core.Fact(f'f{i}',SCOPE,*row) for i,row in enumerate(edges))
    return core.Map(types,tuple(roles),facts),Query('root','h'),tuple(laws)

def run(core):
    b=bind_hkb_read(core.read);errors=[];rows=[];pooled={cap:Counter() for cap in (4096,8192,12288,16384,24576)}
    for i in range(30):
        w,q,laws=fixture(core,291000+i,(4,8,12)[i%3],(2,3)[i%2]);handle=None;rng=random.Random(292000+i)
        # Keep all initial and prior issue costs in total.
        for t in range(6):
            name=('initial','local_edge_remove','new_start_subject','source_replacement','guard_change','local_competing_path')[t]
            if t==1:
                f=rng.choice([x for x in w.facts if x.role.startswith('r0_') and x.subject=='a0']);w=w.revise(retract=(f.key,))
            if t==2:w=w.revise(add=(core.Fact('external-start',SCOPE,'root','start',f'a{(4,8,12)[i%3]}','external'),))
            if t==3:
                f=rng.choice([x for x in w.facts if x.role.startswith('r1_')]);w=w.revise(retract=(f.key,),add=(core.Fact(f.key,SCOPE,f.subject,f.role,f.obj,'changed_source'),))
            if t==4:
                rowsg=w.lookup(SCOPE,'a0','g');target='yes' if not rowsg or rowsg[0].obj=='no' else 'no'
                w=w.revise(retract=tuple(x.key for x in rowsg),add=(core.Fact('external-guard',SCOPE,'a0','g',target,'external'),))
            if t==5:
                old={x.obj for x in w.lookup(SCOPE,'a0','r0_0')};choice=next((x for x,k in w.entities.items() if k=='T2' and x not in old),None)
                if choice:w=w.revise(add=(core.Fact('external-edge',SCOPE,'a0','r0_0',choice,'external'),))
            p,s,r,common=candidate(b,w,q,laws);expect=oracle(w,q,laws)
            if r is None or actual(r)!=expect:errors.append((i,t,'oracle',None if r is None else actual(r),expect));continue
            kw=dict(total_work_units=1000000,verification_budget=VERIFY,closure_budget=FULL,catalog_budget=CB)
            u=verify_revision(b,w,laws,p,s,r,**kw,prior=handle);v=verify_revision(b,w,laws,p,s,r,**kw,method='full_trie',capture=False);z=verify_revision(b,w,laws,p,s,r,**kw,method='full_set',capture=False)
            if not u.ok or not v.ok or not z.ok or u.values!=v.values or u.values!=z.values:errors.append((i,t,'parity',u.reason,v.reason,z.reason))
            if handle is not None:
                for cap in pooled:
                    if common>cap:continue
                    for method,h in (('incremental',handle),('full_trie',None),('full_set',None)):
                        a=verify_revision(b,w,laws,p,s,r,**(kw|{'total_work_units':cap-common}),prior=h,method=method,capture=method=='incremental')
                        if a.work+common>cap or (a.ok and a.values!=u.values):errors.append((i,t,cap,method,'cap_parity'))
                        pooled[cap][method]+=a.ok
            handle=u.handle
            rows.append(dict(i=i,t=t,kind=name,common=common,warm=u.work,trie=v.work,set=z.work,changed=u.changed_slots,dirty=u.dirty_states,reused=u.reused_states,recomputed=u.recomputed_states,capture=u.capture_work))
    def stat(rs):
        return dict(n=len(rs),warm=sum(x['warm'] for x in rs),best_full=sum(min(x['trie'],x['set']) for x in rs),total_warm=sum(x['warm']+x['common'] for x in rs),total_best_full=sum(min(x['trie'],x['set'])+x['common'] for x in rs),wins=sum(x['warm']<min(x['trie'],x['set']) for x in rs),median=median(x['warm']/min(x['trie'],x['set']) for x in rs),median_total=median((x['warm']+x['common'])/(min(x['trie'],x['set'])+x['common']) for x in rs))
    return dict(rows=rows,summary=dict(errors=errors,pooled={str(k):dict(v) for k,v in pooled.items()},all=stat(rows),revisions=stat([x for x in rows if x['t']]),conditions={k:stat([x for x in rows if x['kind']==k]) for k in sorted({x['kind'] for x in rows})}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps(d['summary'],indent=2));assert not d['summary']['errors']
