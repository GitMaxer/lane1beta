"""Fresh long detached actual-HKB revision sequences: exact slot gate economics."""
import argparse,json,random
from itertools import product
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import fixture,FULL,S
from .benchmark_revision_repair import oracle_scope,sem
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .left_regular import certified_left_regular_read
from .regular_recursive import certified_regular_read
from .linear_recursive import certified_linear_read
from .proofs import Query
from .recursive_revision import revised_recursive_read
from .revision_slot_gate import certified_slot_read,refresh_slot_read

MODES=('cold','strong_cold','scope_gate','slot_gate')
PLANS={'unrelated_heavy':['other','disconnected','other','disconnected','head_add','other','disconnected','head_delete','other','disconnected','source_add','other','disconnected','source_delete','other','disconnected'],
       'mixed':['other','head_add','disconnected','edge_add','head_delete','other','source_add','disconnected','edge_delete','source_delete','other','active_delete','disconnected','active_restore','other','law_add'],
       'relevant_heavy':['head_add','edge_add','source_add','active_delete','head_delete','edge_delete','source_delete','active_restore','head_add','edge_add','source_add','head_delete','edge_delete','source_delete','other','law_add']}

def sequence(core,ori,n,regime,seed):
    rng=random.Random(seed);active=n-3;order=[0]+rng.sample(list(range(1,active)),active-1);edges={(a,b) for a,b in zip(order,order[1:])};edges.add((order[-1],0))
    density={'unrelated_heavy':.025,'mixed':.07,'relevant_heavy':.13}[regime]
    edges.update((a,b) for a,b in product(range(active),repeat=2) if a!=b and rng.random()<density)
    w,q,laws=fixture(core,n,sorted(edges),direction=ori,extra=[('x0','edge',f'x{order[1]}','extra_source')]);steps=[('initial',w,S,laws)];root_edge=f'x{order[1]}';new_heads=[];new_edges=[];counter=0
    # Fixed independent regime sequence lengths; no adaptive selection from outcomes.
    plans=PLANS[regime]
    srcs=[];deleted=[]
    def add(scope,a,p,b,src):
        nonlocal counter
        key=f'rev{counter}';counter+=1;return core.Fact(key,scope,a,p,b,src)
    for event in plans:
        if event=='other':w=w.revise(add=(add('background','x0','edge',root_edge,'other'),))
        elif event=='disconnected':w=w.revise(add=(add(S,f'x{n-1}','edge',f'x{n-1}','disconnected'),))
        elif event=='head_add':
            f=add(S,'x0','reach',f'x{n-3}','new_head');new_heads.append(f.key);w=w.revise(add=(f,))
        elif event=='head_delete':w=w.revise(retract=(new_heads.pop(),))
        elif event=='edge_add':
            f=add(S,'x0','edge',f'x{n-2}','new_edge');new_edges.append(f.key);w=w.revise(add=(f,))
        elif event=='edge_delete':w=w.revise(retract=(new_edges.pop(),))
        elif event=='source_add':
            f=add(S,'x0','edge',root_edge,'additional_source');srcs.append(f.key);w=w.revise(add=(f,))
        elif event=='source_delete':w=w.revise(retract=(srcs.pop(),))
        elif event=='active_delete':
            a,b=order[active//2-1],order[active//2];f=next(f for f in w.lookup(S,f'x{a}','edge') if f.obj==f'x{b}');deleted.append((f.subject,f.obj));w=w.revise(retract=(f.key,))
        elif event=='active_restore':
            a,b=deleted.pop();w=w.revise(add=(add(S,a,'edge',b,'restored'),))
        elif event=='law_add':
            laws=(*laws,core.Law('new_competitor',('jump',),'reach'));w=w.revise(add=(add(S,'x0','jump',f'x{n-3}','new_competing_fact'),))
        steps.append((event,w,S,laws))
    return q,steps

def complex_sequence(core,ori,n,regime,seed):
    rng=random.Random(seed);k=3+(seed%2);ds=[f'K{i}' for i in range(k)];entities={f'x{i}':ds[i%k] for i in range(n)}|{f'z{i}':ds[i%k] for i in range(k)}|{'yes':'Flag','no':'Flag'}
    if ori=='left':entities['a']='A'
    else:entities.update({f'v{i}':'V' for i in range(n)}|{'newv':'V','reservev':'V'})
    er={(a,b):f'e{a}_{b}' for a,b in product(ds,repeat=2)};hr={a:f'h{a}' for a in ds};tr={a:f'out{a}' for a in ds};gr={a:f'g{a}' for a in ds}
    roles=tuple(core.Role(p,a,b,False) for (a,b),p in er.items())
    roles+=tuple(core.Role(hr[a],'A' if ori=='left' else a,a if ori=='left' else 'V',False) for a in ds)
    roles+=tuple(core.Role(tr[a],'A' if ori=='left' else a,a if ori=='left' else 'V',False) for a in ds)
    roles+=tuple(core.Role(gr[a],'A' if ori=='left' else a,'Flag',True) for a in ds)
    buckets=[[i for i in range(n) if i%k==j] for j in range(k)]
    for xs in buckets:rng.shuffle(xs)
    order=[x for i in range(max(map(len,buckets))) for xs in buckets if i<len(xs) for x in (xs[i],)]
    density={'unrelated_heavy':.035,'mixed':.09,'relevant_heavy':.16}[regime];edges={(a,b) for a,b in zip(order,order[1:]+order[:1]) if a%k!=b%k}
    edges.update((a,b) for a,b in product(range(n),repeat=2) if a%k!=b%k and rng.random()<density)
    # Explicit root outgoing edge, cross typed.
    edges.add((0,1));rows=[(f'x{i}',er[ds[i%k],ds[j%k]],f'x{j}','edge') for i,j in sorted(edges)]
    if ori=='left':
        rows.extend(('a',tr[ds[i%k]],f'x{i}','seed') for i in rng.sample(range(n),min(5,n)));rows.append(('a',hr[ds[0]],'x0','direct'))
        rows.extend(('a',gr[d],'yes' if i%2 else 'no','guard') for i,d in enumerate(ds))
    else:
        rows.extend((f'x{i}',tr[ds[i%k]],f'v{i}','seed') for i in range(n));rows.extend([('x0',hr[ds[0]],'v0','direct'),('z1',tr[ds[1]],'reservev','reserve_seed')]);rows.extend((f'x{i}',gr[ds[i%k]],'yes' if i%5 else 'no','guard') for i in range(n) if i%7)
    rows.append(('x0',er[ds[0],ds[1]],'x1','extra_source'))
    facts=tuple(core.Fact(f'f{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows));w=core.Map(entities,roles,facts);laws=[]
    for i,d in enumerate(ds):
        laws.append(core.Law(f'term{i}',(tr[d],),hr[d]))
        for j,u in enumerate(ds):
            if i==j:continue
            guard=(gr[d],'yes') if (i-j)%k!=1 and rng.random()<.30 else None
            path=(hr[u],er[u,d]) if ori=='left' else (er[d,u],hr[u])
            laws.append(core.Law(f'alt{i}_{j}',path,hr[d],guard=guard))
        mid=ds[(i+1)%k];last=ds[(i+2)%k]
        path=(hr[last],er[last,mid],er[mid,d]) if ori=='left' else (er[d,mid],er[mid,last],hr[last])
        laws.append(core.Law(f'long{i}',path,hr[d]))
    laws=tuple(laws);q=Query('a' if ori=='left' else 'x0',hr[ds[0]]);steps=[('initial',w,S,laws)];counter=0;new_heads=[];new_edges=[];srcs=[];deleted=[]
    def add(scope,a,p,b,src):
        nonlocal counter
        key=f'rev{counter}';counter+=1;return core.Fact(key,scope,a,p,b,src)
    for event in PLANS[regime]:
        if event=='other':w=w.revise(add=(add('background','x0',er[ds[0],ds[1]],'x1','other'),))
        elif event=='disconnected':w=w.revise(add=(add(S,'z2',er[ds[2],ds[2]],'z2','disconnected'),))
        elif event=='head_add':
            f=add(S,q.subject,q.predicate,'z0' if ori=='left' else 'newv','new_head');new_heads.append(f.key);w=w.revise(add=(f,))
        elif event=='head_delete':w=w.revise(retract=(new_heads.pop(),))
        elif event=='edge_add':
            f=add(S,'x0',er[ds[0],ds[1]],'z1','new_edge');new_edges.append(f.key);w=w.revise(add=(f,))
        elif event=='edge_delete':w=w.revise(retract=(new_edges.pop(),))
        elif event=='source_add':
            f=add(S,'x0',er[ds[0],ds[1]],'x1','additional_source');srcs.append(f.key);w=w.revise(add=(f,))
        elif event=='source_delete':w=w.revise(retract=(srcs.pop(),))
        elif event=='active_delete':
            a,b=next((a,b) for a,b in zip(order,order[1:]) if a%k!=b%k);p=er[ds[a%k],ds[b%k]];f=next(f for f in w.lookup(S,f'x{a}',p) if f.obj==f'x{b}');deleted.append((f.subject,f.role,f.obj));w=w.revise(retract=(f.key,))
        elif event=='active_restore':
            a,p,b=deleted.pop();w=w.revise(add=(add(S,a,p,b,'restored'),))
        elif event=='law_add':
            path=(tr[ds[1]],er[ds[1],ds[0]]) if ori=='left' else (er[ds[0],ds[1]],tr[ds[1]]);laws=(*laws,core.Law('new_competitor',path,q.predicate))
        steps.append((event,w,S,laws))
    return q,steps

def run(core):
    b=bind_hkb_read(core.read);errors=[];rows=[];wins={str(c):Counter() for c in (1024,4096,16384,65536)};seqtot=[]
    panels=[('narrow',ori,n,regime) for ori,n,regime in product(('left','right'),(12,48,96),('unrelated_heavy','mixed','relevant_heavy'))]+[('complex',ori,n,regime) for ori,n,regime in product(('left','right'),(24,72),('unrelated_heavy','mixed','relevant_heavy'))]
    for i,(grammar,ori,n,regime) in enumerate(panels):
        q,steps=(sequence if grammar=='narrow' else complex_sequence)(core,ori,n,regime,104000+i*31);cold=certified_left_regular_read if ori=='left' else certified_regular_read;kw={'global_suffix':True} if ori=='left' else {}
        prior_scope=None;prior_handle=None;sumwork=Counter();complete_count=Counter()
        for step,(event,w,scope,laws) in enumerate(steps):
            pin,pincost=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope);expected=oracle_scope(w,q,laws,scope);row={'grammar':grammar,'orientation':ori,'n':n,'regime':regime,'step':step,'event':event,'pin_work':pincost,'expected_values':len(expected[1])};old_scope=prior_scope;old_handle=prior_handle
            def attempt(mode,cap):
                if cap<pincost:return None,cap
                remain=cap-pincost
                if mode=='cold':r=cold(b,w,pin,q,laws,total_work_units=remain,budget=FULL,**kw)
                elif mode=='strong_cold':
                    # Narrow exact grammar after additional relevant law is
                    # no longer eligible, use the general specialization.
                    r=certified_linear_read(b,w,pin,q,laws,total_work_units=remain,budget=FULL) if grammar=='narrow' and len(laws)==3 else cold(b,w,pin,q,laws,total_work_units=remain,budget=FULL,**kw)
                elif mode=='scope_gate':r=revised_recursive_read(b,w,pin,q,laws,old_scope,orientation=ori,total_work_units=remain,budget=FULL,mode='scope_gate')
                elif old_handle is None:r=certified_slot_read(b,w,pin,q,laws,orientation=ori,total_work_units=remain,budget=FULL)
                else:r=refresh_slot_read(b,w,pin,q,laws,old_handle,orientation=ori,total_work_units=remain,budget=FULL)
                return r,r.work+pincost
            for mode in MODES:
                r,total=attempt(mode,FULL.max_work_units);sumwork[mode]+=total;complete_count[mode]+=bool(r and r.complete)
                if not r or not r.complete or sem(r.result)!=expected:errors.append((ori,n,regime,step,mode,r.reason if r else None,expected))
                row[mode]={'work':total,'complete':bool(r and r.complete),'read_work':r.read_work,'verification_work':r.verification_work,'reason':r.reason}
                if mode=='slot_gate':
                    row[mode].update({'capture_work':r.capture_work,'gate_work':r.gate_work,'rebind_work':r.rebind_work,'issuance_work':r.issuance_work,'reused':r.reused,'checked_slots':r.checked_slots,'captured_slots':r.captured_slots});prior_handle=r.handle if r.complete else None
                if mode=='scope_gate':row[mode]['reused']=r.accepted_rebind;prior_scope=r.result if r.complete else None
                if step:
                    for cap in map(int,wins):
                        x,used=attempt(mode,cap);assert used<=cap
                        if x and x.complete:
                            wins[str(cap)][mode]+=1
                            if sem(x.result)!=expected:errors.append((ori,n,regime,step,mode,cap,'cap_mismatch'))
                        elif x and x.result is not None:errors.append((ori,n,regime,step,mode,cap,'partial_exposed'))
            rows.append(row)
        seqtot.append({'grammar':grammar,'orientation':ori,'n':n,'regime':regime,'work':sumwork,'completed':complete_count})
    groups={}
    for grammar,regime in product(('narrow','complex'),('unrelated_heavy','mixed','relevant_heavy')):
        sub=[r for r in seqtot if r['regime']==regime and r['grammar']==grammar];groups[f'{grammar}/{regime}']={m:{'work':sum(r['work'][m] for r in sub),'median_sequence_ratio_to_cold':median(r['work'][m]/r['work']['cold'] for r in sub)} for m in MODES}
    return {'fresh_sequences':len(seqtot),'snapshots':len(rows),'revised_snapshots':sum(r['step']>0 for r in rows),'equal_pooled_caps_including_pin':wins,'groups':groups,'rows':rows,'sequence_totals':seqtot,'errors':errors,'warning':'All issue, signature capture, private proof isolation, current exact slot comparison, rebind, fallback, current full verifier, caller-pin creation costs included. No persistent or cross-process handle.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('rows','sequence_totals')},indent=2));assert not r['errors']
if __name__=='__main__':main()
