"""Exact A72 audit plus independent event-geometry, row scope and revocation checks."""
import argparse,hashlib,importlib.util,inspect,json,textwrap
from pathlib import Path
from collections import Counter
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256
import torch
P=Path(__file__).resolve().parents[1]/'y08'/'audit.py'
PIN='b3a0bf9ab913651d253b20ea7d444386fe31e38e0a6dddaed715524de969b4a3'
if hashlib.sha256(P.read_bytes()).hexdigest()!=PIN:raise RuntimeError('exact completed Y08 audit required')
spec=importlib.util.spec_from_file_location('y08_event_independent_reference',P);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
req,sha=base.req,base.sha
MODES=('stable','leaf_only','leaf_geometry','leaf_swap')
SEEDS=(3203,3217)
def leaf_key(d,arm):
    key=list(d['address'])
    if arm!='stable':key[0]+='|operation:'+d['operation']+'|event_context:'+d['context']['literal']
    return key
def core_audit(path):
    src=textwrap.dedent(inspect.getsource(base.audit))
    changes=(
      ("mode=start['regime'];seed=start['seed'];req(mode in ('stock','protect','dose')and seed in (2963,2971),'fixed prospective arm')","arm=start['regime'];mode='protect';seed=start['seed'];req(arm in ('stable','leaf_only','leaf_geometry','leaf_swap')and seed in (3203,3217),'fixed event arm')"),
      ("w['key']==d['address']","w['key']==leaf_key(d,arm) and w['stable_key']==d['address']"),
      ("len(keys_to_row)==8 and terminal['rows']==8","len(keys_to_row)==(8 if arm=='stable' else 12) and terminal['rows']==(8 if arm=='stable' else 12)"),
      ("{('negative','fact',k)for k in neg}","{('negative','fact',k)for k in neg}|{('query-revoked','fact',k)for k in ('held-0-0-giver','held-1-0-giver')}|{('stored-revoked','fact',k)for k in ('held-0-1-giver','held-1-1-giver')}"),
      ("len(panels)==54 and len(st(rows,'panel'))==54","len(panels)==58 and len(st(rows,'panel'))==58"),
      ("fact=(tuple(d['address']),d['context']['literal'],d['operation'])","fact=(tuple(leaf_key(d,arm)),d['context']['literal'],d['operation'])"),
      ("regime=mode,initial_anchor=","regime=arm,initial_anchor="),
    )
    for a,b in changes:req(src.count(a)==1,'exact completed Y08 audit seam');src=src.replace(a,b)
    ns=dict(vars(base),leaf_key=leaf_key);exec(compile(src,'<exact Y08 audit with event leaf keys and revocation inventory>', 'exec'),ns)
    return ns['audit'](path)
def geometry_audit(path):
    with open(path)as f:rows=[json.loads(l)for l in f]
    start,terminal=rows[0],rows[-1];arm=start['regime'];decl={d['source_id']:d for d in start['source_declaration']}
    req(terminal['status']=='COMPLETE','complete actual owner only')
    inv=Counter();anchors={};presented={};write_geom={};stored={};global_trace={}
    def check(r,train):
        f=r['event_leaf'];req(f['binding']==arm and f['training']==train and not f['execution_permitted'],'actual fixed arm and scope')
        sid=r['source'];d=decl.get(sid);p=r['source_proposal'];inv['cleanup']+=1
        if not p:
            req(not r['authority'] and f['anchor'] is None and f['geometry'] is None and not f['rotated'],'no geometry or row authority from missing current leaf');inv['refused_proposal']+=1
            return
        req(d is not None and d['source_status']=='witnessed' and d['operation']=='partner','declared true observed source')
        ctx=d['context']['literal'];key=leaf_key(d,arm);stable=d['address']
        req(f['stable_key']==stable and f['leaf_key']==key,'independent hierarchical source address')
        cue=d['cue'];req(f['leaf_receipt']==(''if arm=='stable'else'leaf:')+sid+':cue:'+str(cue['start']),'exact current occurrence')
        a=base.arr(f['anchor']);q=base.arr(f['geometry']);req(a.shape==q.shape==(64,)and data_sha256(torch.from_numpy(a.copy()))==r['anchor_sha']and data_sha256(torch.from_numpy(q.copy()))==r['actual_q_sha'],'actual source geometry digest')
        if arm!='stable':req(ctx in ('north archive','east archive'),'known event context only')
        rot=(arm in ('leaf_geometry','leaf_swap') and ctx=='east archive')
        if arm=='leaf_swap' and train:rot=not rot
        expected=a.copy()
        if rot:
            expected[::2]=-a[1::2];expected[1::2]=a[::2]
            req(abs(float(a.astype(np.float64)@q.astype(np.float64)))<1e-7 and abs(np.linalg.norm(a.astype(np.float64))-np.linalg.norm(q.astype(np.float64)))<1e-10,'actual skew orthogonal event action')
        req(rot==f['rotated']and np.array_equal(expected,q),'independent exact event geometry')
        inv['valid_proposals']+=1;inv['rotated']+=rot;inv['train_rotated']+=rot and train;inv['eval_rotated']+=rot and not train
        if r['authority']:req(r['row'] in f['eligible'],'actual selected eligible native row');inv['authority']+=1
        if train:
            selected=torch.from_numpy(stored[r['row']].copy()) if r['authority'] else torch.nn.functional.normalize(torch.from_numpy(q.copy()),dim=0)
            req(data_sha256(selected)==r['selected_sha'],'exact selected native tensor from previous stored row or normalized geometry')
            # Original banks.py normalizes the actual selected memory query before imprint.
            normalized=torch.nn.functional.normalize(selected,dim=0)
            write_geom.setdefault(sid,[]).append(data_sha256(normalized))
        anchors.setdefault(tuple(stable),set()).add(r['anchor_sha'])
    for r in rows:
        if r['stage']=='relation_cleanup':check(r,True)
        if r['stage']=='panel':
            for e in r['scoped']:
                if e['stage']=='relation_cleanup':check(e,False)
            presented[(r['tag'],r['mode'],r['key'])]=r
            if r['tag']=='post-A'and r['mode']=='fact':
                for e in r['scoped']:
                    if e['stage']=='relation_apical'and e['trace_status']=='unique':
                        inv['normal_fact_onset' if e['pos']==0 else 'normal_fact_continuation']+=1
                inv['normal_fact_selected']+=int(any(e['stage']=='relation_selected'and e['authority']for e in r['scoped']))
                if r['split']=='held_inverse_combo':req(not any(e['stage']=='relation_apical'and e['trace_status']=='unique'for e in r['scoped']),'no acquired event for withheld inverse')
        if r['stage']=='relation_ca3_write':
            hits=write_geom.pop(r['source'],[])
            req(hits and r['q_sha'] in hits,'actual written native query joined to exact observed normalized geometry in same wave');inv['writer_geometry_join']+=1
        if r['stage']=='ca3_write':stored[r['selected']]=base.arr(r['pole_after'])
        if r['stage']=='relation_native_trace':
            row=r['row'];payload=tuple(r['actual_training_target_ids']);req(len(payload)==2,'actual represented two-token trace')
            previous=global_trace.get(row,('missing',None))
            state='unique' if previous[0]=='missing' or previous==('unique',payload) else 'ambiguous'
            global_trace[row]=(state,payload if state=='unique'else None)
            req(r['status']==state,'independent global native trace status');inv['actual_global_trace_'+state]+=1
        if r['stage']=='wave_anchor':req(not write_geom,'all current-wave source geometry consumed by actual writer')
    # True context leaf geometry preserves source identity anchors across all
    # raw training/held wrappers and contexts within each actual owner.
    req(all(len(v)==1 for v in anchors.values()),'stable identity anchor not changed by context')
    rev=[r for r in rows if r['stage']=='revocation'];req(len(rev)==2 and rev[0]['kind']=='query_context' and rev[1]['kind']=='stored_context','two independent location revocations')
    writes=[r for r in rows if r['stage']=='relation_ca3_write'];q0=rev[0];q1=rev[1]
    d0=decl[q0['source']];d1=decl[q1['source']]
    req(q0['receipt']==q0['source']+':context:'+str(d0['context']['start']),'query location-only revocation')
    req(q1['receipt']==(''if arm=='stable'else'leaf:')+q1['source']+':context:'+str(d1['context']['start']),'stored location-only revocation')
    parent=next(r for r in writes if r['source']==q1['source']);req(parent['admission']=='APPEND'and parent['key']==leaf_key(decl[q1['query']],arm),'actual stored first-source event row')
    def deny(r):
        return not any(x['stage']=='relation_selected'and x['authority'] or x['stage']=='relation_apical'and x['trace_status']=='unique'for x in r['scoped'])
    def unchanged(a,b):
        req(all(a[k]==b[k]for k in ('actual','ranks','receipts','events','owner_after','sidecar_after')),'unrelated sibling actual physical/logit/owner parity')
    for tag,q,s in [('query-revoked',q0['source'],q0['sibling']),('stored-revoked',q1['query'],q1['sibling'])]:
        a=presented[tag,'fact',q];b=presented[tag,'fact',s]
        req(deny(a),'revoked location refused native row/trace');inv['revoked_denials']+=1
        if tag=='stored-revoked'and arm=='stable':
            req(deny(b),'stable shared row revocation also blocks other context');inv['shared_row_collateral_denial']+=1
        else:
            unchanged(presented['post-A','fact',s],b);inv['sibling_exact_parity']+=1
    inv['global_final_unique']=sum(v[0]=='unique'for v in global_trace.values());inv['global_final_ambiguous']=sum(v[0]=='ambiguous'for v in global_trace.values())
    req(len(global_trace)==terminal['rows'] and inv['global_final_ambiguous']==(4 if arm=='stable' else 0),'global native row collision inventory')
    return dict(stats=dict(inv),stable_identity_anchors=len(anchors),physical_row_count=terminal['rows'],execution_permitted=False)
def audit(path):
    r=core_audit(path)
    if r['status']!='INDEPENDENT_Y08_A72_AUDIT_PASS':return r
    r['event_geometry']=geometry_audit(path);r['status']='INDEPENDENT_Y21_EVENT_AUDIT_PASS';return r
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=audit(a.raw)
    with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    print(result['status'],result.get('seed'),result.get('regime'),result.get('panels'),result.get('event_geometry'))
if __name__=='__main__':main()
