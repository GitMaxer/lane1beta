"""Fresh sequential arbitrary actual Map revisions from caller-held base receipt."""
import argparse,json,random
from itertools import product
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .benchmark_regular_recursive import mixed
from .benchmark_multi_root_transfer import cluster
from .benchmark_multi_root_regular import scaling,cold_batch,shared_decl_batch
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .benchmark_multi_root_revision import raw_sem,sem
from .multi_root_regular import certified_multi_root_regular_read,verify_multi_root_regular
from .multi_root_slot_refresh import issue_multi_root_slots,refresh_multi_root_slots

def cases(h):
    for i in range(24):
        seed=26230611+i*619;w,q,laws=mixed(h,seed);qs=tuple(Query(a,q.predicate) for a,t in w.entities.items() if t==w.schema[q.predicate].domain);yield seed,'mixed',w,qs,laws
    for i,(n,reg) in enumerate(product((8,24,64),('converge','disjoint','offset','guarded'))):
        seed=26247131+i*547;yield seed,reg,*scaling(h,seed,n,reg)
    for i,(n,reg,typ) in enumerate(product((8,32),('clusters','staggered','dense'),('A','B'))):
        seed=26259811+i*709;yield seed,reg,*cluster(h,seed,n,reg,typ)

def sequence(h,w,qs,seed):
    rng=random.Random(seed+1);q=rng.choice(qs);r=w.schema[q.predicate];target=rng.choice(sorted(a for a,k in w.entities.items() if k==r.target));row=h.Fact('external-add',S,q.subject,q.predicate,target,'external-source')
    n=w.revise(add=(replace(row,scope='other-scope'),));yield 'outside_add',n
    n=n.revise(add=(replace(row,key='actual-new-root'),));yield 'outside_and_root_add',n
    if w.facts:
        f=rng.choice(w.facts);n=n.revise(retract=(f.key,),add=(replace(f,source=f.source+'-new'),));yield 'source_relabel',n
        n=n.revise(retract=(f.key,));yield 'retract',n
        # New current slot plus additional actual independent row in same
        # step; both are deliberately independent of old proof decisions.
        targets=[a for a,t in w.entities.items() if t==w.schema[f.role].target and a!=f.obj]
        if targets:
            nr=replace(f,obj=rng.choice(sorted(targets)));n=n.revise(add=(nr,h.Fact('another-row',S,q.subject,q.predicate,target,'second-actual-source')));yield 'multi_relabel_add',n
    candidates=[f for f in n.facts if n.schema[f.role].functional]
    if candidates:
        f=rng.choice(candidates);targets=[a for a,t in n.entities.items() if t==n.schema[f.role].target and a!=f.obj]
        if targets:
            nr=replace(f,key='external-conflict',obj=rng.choice(sorted(targets)),source='contrary');n=n.revise(add=(nr,));yield 'guard_conflict',n
    # Return exact old content in an independently externally constructed Map;
    # current actual local proof re-read required even equal canonical digest.
    n=h.Map(w.entities,w.roles,w.facts);assert n is not w and n.version==w.version;yield 'ABA_same_content',n

def signature(w,key):return tuple((f.key,f.obj,f.source) for f in w.lookup(S,*key))

def run(h):
    b=bind_hkb_read(h.read);rows=[];counts=Counter();caps=(4096,16384,65536,262144,1000000);threshold={str(c):Counter() for c in caps};episodes=[]
    for seed,reg,w,qs,laws in cases(h):
        p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);a=issue_multi_root_slots(b,w,p,qs,laws,total_work_units=1000000,budget=FULL);assert a.complete,a.reason;counts['worlds']+=1
        base=certified_multi_root_regular_read(b,w,p,qs,laws,method='packed',total_work_units=1000000,budget=FULL);assert base.complete and semantics_equal(a.result,base.result)
        old=tuple(raw_sem(w,q,laws) for q in qs);assert tuple(x[:3] for x in old)==tuple(sem(x) for x in a.result.roots)
        ep={'seed':seed,'reg':reg,'roots':len(qs),'issue':a.work,'base':base.work,'issue_capture':a.capture_work,'issue_isolation':a.issuance_work,'refresh_work':0,'cold_best_work':0,'cold_packed_work':0,'all_refresh_complete':True,'all_cold_complete':True,'valid_turns':0}
        for kind,n in sequence(h,w,qs,seed):
            np,_=caller_catalog_pin(b,n,laws,owner=OWNER,context=S);cur=tuple(raw_sem(n,q,laws) for q in qs);counts['revisions']+=1
            z=refresh_multi_root_slots(b,n,np,qs,laws,a.receipt,total_work_units=1000000,budget=FULL);fit=any(t[0]=='stale' for t in cur)
            if fit:assert not z.complete and z.reason=='stale_law';counts['fit_invalidated_roots']+=len(qs)
            else:
                affected=tuple(i for i,t in enumerate(old) if any(signature(w,k)!=signature(n,k) for k in t[3]));unaffected=tuple(i for i in range(len(qs)) if i not in affected)
                counts['possibly_changed_roots']+=len(affected);counts['unaffected_roots']+=len(unaffected)
                for i in unaffected:assert old[i]==cur[i]
                for i in affected:
                    counts['affected_actual_logical_changes']+=old[i][:3]!=cur[i][:3]
                    counts['affected_new_demand_roots']+=bool(cur[i][3]-old[i][3])
                    if cur[i][0]=='conflict':counts['affected_conflict_roots']+=1
                    else:
                        counts['endpoint_gains']+=len(dict(cur[i][1]).keys()-dict(old[i][1]).keys());counts['endpoint_losses']+=len(dict(old[i][1]).keys()-dict(cur[i][1]).keys())
                if z.complete:assert z.possibly_changed==affected and z.unchanged_logical==unaffected
            valid=all(t[0] not in ('conflict','stale') for t in cur);ep['valid_turns']+=valid
            row={'seed':seed,'reg':reg,'kind':kind,'roots':len(qs),'valid':valid,'refresh':{'complete':z.complete,'work':z.work,'gate':z.gate_work,'rebind':z.rebind_work,'current_verify':z.current_verification_work,'affected_cold':z.affected_work,'checked':z.checked_slots,'changed':z.changed_slots,'reason':z.reason}}
            if z.complete:
                assert valid;out={r.query:sem(r) for g in (z.unaffected,z.affected) if g for r in g.roots};assert tuple(out[q] for q in qs)==tuple(t[:3] for t in cur);counts['fresh_selective_roots']+=len(qs)
                for g in (z.unaffected,z.affected):
                    if g:assert verify_multi_root_regular(b,n,laws,g,pin=np,queries=g.queries,budget=FULL).ok;counts['fresh_external_group_verify']+=1
            else:assert z.unaffected is None and z.affected is None
            if n.version!=w.version:assert not verify_multi_root_regular(b,n,laws,a.result,pin=np,queries=qs,budget=FULL).ok;counts['old_receipt_rejected']+=1
            else:counts['ABA_reread']+=1;assert z.checked_slots>0
            for method in ('packed','scalar'):
                c=certified_multi_root_regular_read(b,n,np,qs,laws,method=method,total_work_units=1000000,budget=FULL);row[method]={'complete':c.complete,'work':c.work,'reason':c.reason}
                if c.complete:assert valid and tuple(sem(r) for r in c.result.roots)==tuple(t[:3] for t in cur);counts['fresh_cold_roots']+=len(qs)
            for method,fn in [('cold_single',cold_batch),('shared_declarations',shared_decl_batch)]:
                d,res=fn(b,n,np,qs,laws,1000000);row[method]=d
                if res is not None:assert valid and res==tuple(t[:3] for t in cur);counts['fresh_single_control_roots']+=len(qs)
            if z.complete and counts['revisions']%11==0:
                cap=z.work-1;r=refresh_multi_root_slots(b,n,np,qs,laws,a.receipt,total_work_units=cap,budget=FULL);assert not r.complete and r.unaffected is None and r.affected is None and r.work<=cap;counts['actual_cap_replay']+=1
            for cap in caps:
                for m in ('refresh','packed','scalar','cold_single','shared_declarations'):
                    if row[m]['complete'] and row[m]['work']<=cap:threshold[str(cap)][m]+=1
            if valid:ep['all_refresh_complete']&=z.complete;ep['all_cold_complete']&=row['packed']['complete'] or row['scalar']['complete']
            ep['refresh_work']+=z.work;ep['cold_best_work']+=min(row[m]['work'] for m in ('packed','scalar') if row[m]['complete']) if any(row[m]['complete'] for m in ('packed','scalar')) else min(row[m]['work'] for m in ('packed','scalar'));ep['cold_packed_work']+=row['packed']['work']
            rows.append(row)
        episodes.append(ep)
    aggregate={}
    for reg in sorted({r['reg'] for r in rows}):
        rr=[r for r in rows if r['reg']==reg];q=[(r['refresh']['work'],min(r[m]['work'] for m in ('packed','scalar') if r[m]['complete'])) for r in rr if r['refresh']['complete'] and any(r[m]['complete'] for m in ('packed','scalar'))];ee=[e for e in episodes if e['reg']==reg and e['all_refresh_complete'] and e['all_cold_complete']];seq=[(e['issue']+e['refresh_work'],e['base']+e['cold_best_work']) for e in ee]
        aggregate[reg]={'n':len(rr),'complete':{m:sum(r[m]['complete'] for r in rr) for m in ('refresh','packed','scalar','cold_single','shared_declarations')},'paired':len(q),'refresh_wins':sum(a<b for a,b in q),'refresh_median':median(a/b for a,b in q) if q else None,'work':[sum(a for a,b in q),sum(b for a,b in q)],'sequence_paired':len(seq),'sequence_wins':sum(a<b for a,b in seq),'sequence_median':median(a/b for a,b in seq) if seq else None,'full_sequence_work':[sum(a for a,b in seq),sum(b for a,b in seq)]}
    return {'counts':counts,'aggregate':aggregate,'threshold':threshold,'episodes':episodes,'rows':rows}
def semantics_equal(a,b):return tuple(sem(x) for x in a.roots)==tuple(sem(x) for x in b.roots)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ('rows','episodes')},indent=2))
