"""Actual HKB detached revision sequences: cold vs rebind vs fresh re-grounding."""
import argparse,json,random
from itertools import product
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import fixture,oracle,FULL,S
from .benchmark_recursive_revision import cases
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .left_regular import certified_left_regular_read
from .regular_recursive import certified_regular_read
from .recursive_revision import revised_recursive_read

MODES=('cold','scope_gate','rebind_then_cold','repair')

def sem(r):return r.status,{v.object:v.status for v in r.values}

def oracle_scope(w,q,laws,scope):
    if scope==S:return oracle(w,q,laws)
    if any(w.scope_versions.get(s)!=v for l in laws for s,v in l.fit_versions):return 'refused',{}
    obs=defaultdict(set)
    for f in w.facts:
        if f.scope==scope:obs[f.subject,f.role].add(f.obj)
    rel={k:set(v) for k,v in obs.items()}
    for _ in range(1000):
        additions=defaultdict(set)
        for law in laws:
            for a,k in w.entities.items():
                if k!=w.schema[law.head].domain:continue
                if law.guard:
                    p,v=law.guard;g=obs[a,p]
                    if len(g)>1:return 'refused',{}
                    if v not in g:continue
                front={a}
                for p in law.path:front={b for u in front for b in rel.get((u,p),())}
                additions[a,law.head].update(front)
        changed=False
        for k,vs in additions.items():
            target=rel.setdefault(k,set());new=vs-target;changed|=bool(new);target.update(new)
        if not changed:break
    else:raise AssertionError('oracle bound')
    direct=obs[q.subject,q.predicate];values=rel.get((q.subject,q.predicate),set())
    return 'unknown' if not values else 'fact' if values<=direct else 'conditional_derived',{v:'observed' if v in direct else 'conditional_law' for v in values}

def seq(core,ori,n,variant,seed):
    rng=random.Random(seed);active=n-2;es=[(i,i+1) for i in range(active-1)]
    if variant=='cycle':es.append((active-1,0))
    if variant=='branch':es.extend((i,i+3) for i in range(active-3))
    w,q,laws=fixture(core,n,sorted(set(es)),direction=ori,extra=[('x0','edge','x1','corroborating')]);steps=[('initial',w,S,laws)]
    def add(name,scope,a,p,b,src):return core.Fact(name,scope,a,p,b,src)
    w=w.revise(add=(add('other_scope_row','background','x0','edge','x1','background'),));steps.append(('unrelated_scope_add',w,S,laws))
    w=w.revise(add=(add('disconnected',S,f'x{n-2}','edge',f'x{n-1}','external'),));steps.append(('disconnected_same_scope_add',w,S,laws))
    w=w.revise(add=(add('head_new',S,'x0','reach',f'x{n-2}','new_head'),));steps.append(('add_competing_head',w,S,laws))
    w=w.revise(retract=('head_new',));steps.append(('delete_head',w,S,laws))
    a=active//2-1;old=w.lookup(S,f'x{a}','edge');victim=next(x for x in old if x.obj==f'x{a+1}');w=w.revise(retract=(victim.key,));steps.append(('delete_active_edge',w,S,laws))
    w=w.revise(add=(add('bridge',S,f'x{a}','edge',f'x{a+1}','new_bridge'),));steps.append(('restore_bridge',w,S,laws))
    src=w.lookup(S,'x0','edge')[0];w=w.revise(retract=(src.key,));steps.append(('delete_one_edge_source',w,S,laws))
    # Changes in complete authorized grammar; still right/left linear.
    laws=(*laws,core.Law('new_competitor',('jump',),'reach'));w=w.revise(add=(add('new_jump',S,'x0','jump',f'x{n-1}','new_source'),));steps.append(('add_competing_law_and_fact',w,S,laws))
    w=w.revise(add=(add('other_query_edge','alternate','x0','edge','x1','alt_scope'),));steps.append(('switch_scope',w,'alternate',laws))
    return q,steps

def named(core,ori):
    for name,w,w2,q,laws in cases(core,ori):yield name,q,[('initial',w,S,laws),(name,w2,S,laws)]
    w,q,laws=fixture(core,6,[(0,1),(1,2)],direction=ori);laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) if l.key=='seed' else l for l in laws)
    w2=w.revise(add=(core.Fact('disconnected',S,'x4','edge','x5','ext'),));yield 'stale_law',q,[('initial',w,S,laws),('stale_law',w2,S,laws)]

def run(core):
    binding=bind_hkb_read(core.read);errors=[];rows=[];wins={str(c):Counter() for c in (1024,4096,16384,65536)};sequences=[]
    for ori in ('left','right'):
        cold=certified_left_regular_read if ori=='left' else certified_regular_read;kw={'global_suffix':True} if ori=='left' else {}
        panels=[(f'{n}-{variant}',*seq(core,ori,n,variant,93000+n)) for n,variant in product((8,32,96),('chain','cycle','branch'))]+list(named(core,ori))
        for label,q,steps in panels:
            prior={m:None for m in MODES};sumwork=Counter();complete_count=Counter()
            for index,(change,w,scope,laws) in enumerate(steps):
                pin,pinwork=caller_catalog_pin(binding,w,laws,owner=OWNER,context=scope);expected=oracle_scope(w,q,laws,scope);row={'orientation':ori,'sequence':label,'step':index,'change':change,'scope':scope,'pin_work':pinwork,'expected_status':expected[0],'expected_values':len(expected[1])}
                def attempt(mode,cap,old):
                    if cap<pinwork:return None,cap
                    budget=cap-pinwork
                    if mode=='cold':r=cold(binding,w,pin,q,laws,total_work_units=budget,budget=FULL,**kw)
                    else:r=revised_recursive_read(binding,w,pin,q,laws,old,orientation=ori,total_work_units=budget,budget=FULL,mode=mode)
                    return r,r.work+pinwork
                previous=dict(prior)
                for mode in MODES:
                    r,total=attempt(mode,FULL.max_work_units,previous[mode]);complete=bool(r and r.complete);sumwork[mode]+=total;complete_count[mode]+=complete
                    if expected[0]=='refused':
                        if complete or not r or r.status!='refused':errors.append((ori,label,change,mode,'refusal_mismatch',r.reason if r else None))
                    elif not complete or sem(r.result)!=expected:errors.append((ori,label,change,mode,'cold_or_repair_mismatch',r.reason if r else None,expected))
                    prior[mode]=r.result if complete else None
                    row[mode]={'work':total,'complete':complete,'status':r.status,'reason':r.reason,'read_work':r.read_work,'verification_work':r.verification_work}
                    if mode!='cold':row[mode].update({'hint_work':r.hint_work,'attempted_rebind':r.attempted_rebind,'accepted_rebind':r.accepted_rebind,'hint_examined':r.hint_examined,'hint_accepted':r.hint_accepted})
                    if index:
                        for cap in map(int,wins):
                            x,used=attempt(mode,cap,previous[mode]);assert used<=cap
                            if x and x.complete:
                                wins[str(cap)][mode]+=1
                                if sem(x.result)!=expected:errors.append((ori,label,change,mode,cap,'cap_mismatch'))
                            elif x and x.result is not None:errors.append((ori,label,change,mode,cap,'partial_exposed'))
                rows.append(row)
            sequences.append({'orientation':ori,'sequence':label,'steps':len(steps),'work':sumwork,'completed':complete_count})
    return {'sequences':len(sequences),'snapshots':len(rows),'revised_snapshots':sum(r['step']>0 for r in rows),'equal_pooled_caps_including_pin':wins,'rows':rows,'sequence_totals':sequences,'errors':errors,'warning':'All revisions are synthetic detached actual HKB Maps; no persistent warm state, old result only supplied transiently as candidate or structural hint. All current pin/revalidation/read/certificate costs included.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('rows','sequence_totals')},indent=2));assert not r['errors']
if __name__=='__main__':main()
