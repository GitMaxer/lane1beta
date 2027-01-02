"""Fresh actual HKB finite goal overlay menus vs full-minimal and direct controls."""
import argparse,json,random
from itertools import combinations,product
from collections import Counter,defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .benchmark_regular_recursive import mixed
from .test_regular_insertion_impact import raw
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .regular_recursive import certified_regular_read
from .regular_hypothetical import Proposal,minimal_hypothetical_completion,_Meter
from .recursive_reasoning import _Stop
from .hypothetical_conflicts import minimal_hypothetical_conflicts
from .regular_goal_overlays import evaluate_hypothetical_goal_overlays,verify_hypothetical_goal_overlays
from .benchmark_hypothetical_oracle import literal_oracle
from .benchmark_hypothetical_conflict_oracle import strict_conflict


def larger(c,seed,n,reg):
    rng=random.Random(seed);names=[f'a{i}' for i in range(n)];other=[f'b{i}' for i in range(n)];goals=[f'v{i}' for i in range(6)];entities={x:'A' for x in names}|{x:'B' for x in other}|{x:'V' for x in goals}|{'yes':'Flag','no':'Flag'}
    roles=(c.Role('h','A','V',False),c.Role('k','B','V',False),c.Role('e','A','B',False),c.Role('f','B','A',False),c.Role('j','A','A',False),c.Role('t','A','V',False),c.Role('u','B','V',False),c.Role('g','A','Flag',True),c.Role('w','B','Flag',True))
    rows=[]
    # Existing rooted cycle/branch in first half, hidden terminal seeds in second.
    half=n//2
    for i in range(half):
        rows.extend(((names[i],'e',other[i],'base-e'),(other[i],'f',names[(i+1)%half],'base-f')))
        if reg!='sparse' and i+2<half:rows.append((names[i],'j',names[i+2],'base-j'))
    for i in range(half,n):
        if i+1<n:rows.extend(((names[i],'e',other[i],'hidden-e'),(other[i],'f',names[i+1],'hidden-f')))
        rows.append((names[i],'t',rng.choice(goals),'hidden-t'));rows.append((other[i],'u',rng.choice(goals),'hidden-u'))
    for i in range(n):
        if reg!='guarded' or i%3:rows.append((names[i],'g','yes','gsrc'))
        if reg!='guarded' or i%4:rows.append((other[i],'w','yes','wsrc'))
    if reg=='dense':
        for a,b in product(range(half),repeat=2):
            if rng.random()<.18:rows.append((names[a],'e',other[b],'dense-e'))
            if rng.random()<.15:rows.append((other[a],'f',names[b],'dense-f'))
    # A nonreachable actual guard conflict exercises strict conflict only
    # when hypothetical new reach exposes it, or proposal touches it.
    if reg=='guarded':rows.append((names[-1],'g','no','hidden-conflict'))
    if seed%3==0:rows.append((names[0],'h',goals[0],'actual-root'))
    facts=tuple(c.Fact(f'f{i}',S,a,p,z,s) for i,(a,p,z,s) in enumerate(rows));w=c.Map(entities,roles,facts)
    laws=(c.Law('AtoB',('e','k'),'h',guard=('g','yes') if reg=='guarded' else None),c.Law('BtoA',('f','h'),'k',guard=('w','yes') if reg=='guarded' else None),c.Law('Aterm',('t',),'h'),c.Law('Bterm',('u',),'k'),c.Law('Aalt',('j','e','k'),'h'))
    return w,Query(names[0],'h'),laws


def menu(w,q,laws,seed,large):
    rng=random.Random(seed);status,vals,demands,_=raw(w,S,q,laws);assert status=='complete'
    goals=tuple(v for v,k in w.entities.items() if k==w.schema[q.predicate].target)[:3]
    h={l.head for l in laws};empty=[(a,p) for a,p in sorted(demands) if p not in h and not w.lookup(S,a,p)];rng.shuffle(empty)
    # Actual current demanded slots only plus occasional disconnected/conflict
    # slot to demonstrate no effect vs touched conflict. Caller object menus
    # explicitly all typed vocab alternatives, no actual future source labels.
    slots=empty[:(5 if large else 3)]
    if not slots or seed%4==0:
        extra=[(a,p) for p,r in w.schema.items() if p not in h for a,k in w.entities.items() if k==r.domain and (a,p) not in slots]
        if extra:slots.append(rng.choice(extra))
    ps=[]
    for a,p in slots:
        objects=sorted(v for v,k in w.entities.items() if k==w.schema[p].target)
        if len(ps)+len(objects)>64:continue
        ps.extend(Proposal('p'+str(len(ps)+i),a,p,v) for i,v in enumerate(objects))
    # Avoid accidental duplicate ids from dynamic len while extending generator.
    ps=tuple(replace(z,id='p'+str(i)) for i,z in enumerate(ps))
    candidates=[(a.id,b.id) for a,b in combinations(ps,2) if (a.subject,a.predicate)!=(b.subject,b.predicate)];rng.shuffle(candidates)
    pairs=tuple(candidates[:(12 if large else 8)]) if seed%3==0 else ()
    return goals,ps,pairs


def status_tuple(out):
    return tuple((z.proposal_ids,z.status,z.goals) for z in out.outcomes)


def full_baseline(b,w,pin,q,laws,targets,ps,pairs,cap,method='symbolic'):
    work=0
    base=certified_regular_read(b,w,pin,q,laws,total_work_units=cap,budget=FULL);work+=base.work
    if not base.complete:return None,work
    current={x.object:x.status for x in base.result.values};sets={}
    conflict=minimal_hypothetical_conflicts(b,w,pin,q,laws,target=targets[0],proposals=ps,declared_universe=True,total_work_units=cap-work,budget=FULL,method='projected');work+=conflict.work
    if not conflict.complete:return None,work
    cuts=[set(z.proposal_ids) for z in conflict.incompatible]
    for t in targets:
        if t in current:continue
        z=minimal_hypothetical_completion(b,w,pin,q,laws,target=t,proposals=ps,declared_universe=True,total_work_units=cap-work,budget=FULL,method=method);work+=z.work
        if not z.complete:return None,work
        sets[t]=[set(a.proposal_ids) for a in z.plans]
    idx={p.id:i for i,p in enumerate(ps)};scenarios=[(p.id,) for p in ps]+[tuple(sorted(x,key=idx.get)) for x in pairs];out=[]
    # Explicit bounded conversion charge: complete family may be larger than
    # requested singleton/pair rows, no unmetered postprocessing.
    m=_Meter(cap-work)
    try:
        m.charge(len(idx)+len(scenarios)+sum(len(x) for x in cuts)+sum(len(x) for a in sets.values() for x in a))
        for ids in scenarios:
            selected=set(ids);m.charge(len(ids));bad=False
            for x in cuts:
                m.charge(1+len(x))
                if x<=selected:bad=True;break
            if bad:out.append((ids,'conflicting_overlay',()));continue
            goals=[]
            for t in targets:
                m.charge()
                if t in current:status='already_current_'+current[t]
                else:
                    status='unavailable_in_declared_overlay'
                    for x in sets[t]:
                        m.charge(1+len(x))
                        if x<=selected:status='hypothetically_available';break
                goals.append((t,status))
            out.append((ids,'compatible_overlay',tuple(goals)))
        return tuple(out),work+m.work
    except _Stop:return None,work+m.work



def run(c,cases=None,menu_fn=menu):
    b=bind_hkb_read(c.read);rows=[];tot=Counter();caps=(4096,16384,65536,262144,1000000);coverage={str(cap):Counter() for cap in caps};fullcap=caps[-1]
    if cases is None:
        cases=[]
        for i in range(48):
            seed=9122817+i*337;cases.append((seed,'mixed',False,*mixed(c,seed)))
        for i in range(24):
            seed=9204131+i*313;reg=('sparse','guarded','dense')[i%3];n=(12,16,24,32)[(i//3)%4];cases.append((seed,reg,True,*larger(c,seed,n,reg)))
    for i,(seed,reg,large,w,q,laws) in enumerate(cases):
        targets,ps,pairs=menu_fn(w,q,laws,seed+7,large)
        if not ps:continue
        pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);r={'seed':seed,'regime':reg,'proposals':len(ps),'pairs':len(pairs),'targets':len(targets)}
        out={}
        for method in ('literal','packed','packed_reverse'):
            z=evaluate_hypothetical_goal_overlays(b,w,pin,q,laws,targets=targets,proposals=ps,pairs=pairs,declared_universe=True,total_work_units=fullcap,budget=FULL,method=method,evidence='membership');r[method]={'complete':z.complete,'work':z.work,'current':z.current_work,'search':z.search_work,'verify':z.verification_work,'packaging':z.witness_work,'reason':z.reason}
            if z.complete:out[method]=z
        # All complete methods exact same requested output; strongest literal
        # remains independent external replay of fast reverse qualification.
        assert out, (seed,r)
        x=next(iter(out.values()));expected=status_tuple(x)
        assert all(status_tuple(z)==expected and z.singleton_ranges==x.singleton_ranges for z in out.values())
        for method in ('symbolic','branch'):
            z,work=full_baseline(b,w,pin,q,laws,targets,ps,pairs,fullcap,method);r['full_'+method]={'work':work,'complete':z is not None}
            if z is not None:assert z==expected
        # Witness parity under same benchmark, both exact ordered replay arms.
        for method in ('literal','packed_reverse'):
            z=evaluate_hypothetical_goal_overlays(b,w,pin,q,laws,targets=targets,proposals=ps,pairs=pairs,declared_universe=True,total_work_units=fullcap,budget=FULL,method=method,evidence='witness');key=method+'_witness';r[key]={'complete':z.complete,'work':z.work,'current':z.current_work,'search':z.search_work,'verify':z.verification_work,'proof_packaging':z.witness_work,'reason':z.reason}
            if z.complete:assert status_tuple(z)==expected;out[key]=z
        if 'literal_witness' in out and 'packed_reverse_witness' in out:assert out['literal_witness'].outcomes==out['packed_reverse_witness'].outcomes
        if 'packed_reverse' in out:
            v=verify_hypothetical_goal_overlays(b,w,pin,q,laws,out['packed_reverse'],targets=targets,proposals=ps,pairs=pairs,declared_universe=True,total_work_units=fullcap,budget=FULL,evidence='membership')
            assert v.ok;tot['external_membership_replay']+=1
        if 'packed_reverse_witness' in out:
            v=verify_hypothetical_goal_overlays(b,w,pin,q,laws,out['packed_reverse_witness'],targets=targets,proposals=ps,pairs=pairs,declared_universe=True,total_work_units=fullcap,budget=FULL,evidence='witness');assert v.ok;tot['external_witness_replay']+=1
        # Independent literal raw oracle for *every* requested overlay/goal;
        # independently replay actual external detached reveals in a fixed
        # bounded sample of menu rows (first/last/sampled, plus one conflict).
        by={p.id:p for p in ps};ids_list=[];conf_idx=[];valid_idx=[]
        for j,z in enumerate(x.outcomes):
            selected=[by[p] for p in z.proposal_ids];conf=strict_conflict(w,q,laws,selected);assert (z.status=='conflicting_overlay')==conf;tot['literal_scenarios']+=1;tot['conflicting_scenarios']+=conf
            if conf:conf_idx.append(j);assert not z.goals
            else:
                valid_idx.append(j)
                for t,status in z.goals:
                    assert literal_oracle(w,q,laws,t,selected)==(status!='unavailable_in_declared_overlay');tot['goal_membership_checks']+=1
                    tot['newly_available_goal_instances']+=status=='hypothetically_available'
            ids_list.append(selected)
        sample=sorted({*valid_idx[:2],*valid_idx[-2:],*conf_idx[:2],*conf_idx[-1:]})
        for j in sample:
            z=x.outcomes[j];selected=ids_list[j];new=w.revise(add=tuple(c.Fact(f'actual-reveal-{j}-{k}',S,p.subject,p.predicate,p.object,f'actual-external-{j}-{k}') for k,p in enumerate(selected)))
            np,_=caller_catalog_pin(b,new,laws,owner=OWNER,context=S);a=certified_regular_read(b,new,np,q,laws,total_work_units=fullcap,budget=FULL)
            if z.status=='compatible_overlay':
                assert a.complete and {t for t,status in z.goals if status!='unavailable_in_declared_overlay'}=={v.object for v in a.result.values}&set(targets);tot['actual_compatible_reveals']+=1
            else:
                assert (not a.complete and a.status=='refused') or any(new.schema[p.predicate].functional and len({f.obj for f in new.lookup(S,p.subject,p.predicate)})>1 for p in selected)
                tot['actual_conflict_reveals']+=1;tot['actual_reachable_conflict_refusals']+=not a.complete
        for cap in caps:
            for k,v in r.items():
                if isinstance(v,dict) and 'complete' in v and v['complete'] and v['work']<=cap:coverage[str(cap)][k]+=1
        # Actual cap lattice on separately selected representative worlds;
        # do not confuse measured threshold with all lower cap runs.
        if i%6==0:
            for method in ('literal','packed','packed_reverse'):
                for cap in caps[:-1]:
                    z=evaluate_hypothetical_goal_overlays(b,w,pin,q,laws,targets=targets,proposals=ps,pairs=pairs,declared_universe=True,total_work_units=cap,budget=FULL,method=method,evidence='membership');assert z.complete==(r[method]['complete'] and r[method]['work']<=cap)
                    assert z.work<=cap and (z.complete or not z.outcomes and not z.current_goals);tot['actual_cap_replays']+=1
        rows.append(r);tot['worlds']+=1
    ratios={}
    for reg in sorted({x['regime'] for x in rows}):
        rr=[x for x in rows if x['regime']==reg];ratios[reg]={}
        for method in ('packed','packed_reverse','full_symbolic','full_branch','packed_reverse_witness'):
            ctrl='literal_witness' if method.endswith('witness') else 'literal';paired=[x for x in rr if x[method]['complete'] and x[ctrl]['complete']]
            ratios[reg][method]={'both':len(paired),'wins':sum(x[method]['work']<x[ctrl]['work'] for x in paired),'median_ratio':median(x[method]['work']/x[ctrl]['work'] for x in paired) if paired else None,'work':sum(x[method]['work'] for x in paired),'control_work':sum(x[ctrl]['work'] for x in paired)}
    return {'summary':dict(tot),'rows':rows,'ratios':ratios,'measured_work_cap_completion':{k:dict(v) for k,v in coverage.items()},'scope':'actual pinned HKB, all current closure/independent verification/overlay packaging work, explicit finite typed singleton menus and selected distinct-slot pairs, no full minimal family claim from bounded solver, fit scopes frozen'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
