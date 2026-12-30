#!/usr/bin/env python3
"""Actual donor evidence adapter for V17 prerequisites, never constructs fixture/native owner."""
import argparse,base64,collections,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;PERF=HERE.parent
sys.path[:0]=[str(PERF/'P16'),str(PERF/'P14')]
from audit_v12e import lesson,free_first,req,sha,canon
# Explicitly pinned actual completed donor archives and independent audits.
V12E_SHA='384035d3d63a71d58a98a446dbe4537c570e4a9b8208048f9833ad3547c24650'
ASK_SHA='43b4d43c74a2df2d660f2c11b86fbe6af19dc93c3f83b7c1b44ccd8db36c010e'
P14_SHA='77ca5dc34891fb6733d736ce3d673948f3abf0764c16369528639dc0814a95b7'
P16_SHA='dcabad849b8550f894c3ab11caa8e20a3d041972b542d4c24a7a091539203f40'
V17_SHA='b567dd921a92d130a0f128988bbac4198949878c7c7372eed5fa927405d641a5'
ARMS=('slack_compensated','slack_capped','phase_capped','sham_capped');PH=('ONSET','STOP')
def raw_error(r):
    """Stock ordinary error is independently recoverable only when actual native hash agrees."""
    req(r['scored'] is True and type(r['teacher_target']) is int and r['target_col']==r['teacher_target'],'actual scored ordinary target')
    b=base64.b64decode(r['scores_b64'],validate=True);a=np.frombuffer(b,dtype='<f4').copy()
    req(a.shape==(50257,)and np.isfinite(a).all()and sha(b)==r['scores_sha'],'actual full-vocab score bytes')
    err=-torch.softmax(torch.from_numpy(a),dim=0);err[r['target_col']]+=1.
    raw=err.numpy().tobytes()
    req(sha(raw)==r['error_sha'] and float(err[r['target_col']])==r['teacher_error'],'exact actual native error SHA and target component')
    return raw
def validate_v12e(path):
    rows=[];h=hashlib.sha256()
    for line in path.open('rb'):h.update(line);rows.append(json.loads(line))
    req(h.hexdigest()==V12E_SHA and len(rows)==100 and rows[-1]['status']=='SCOPED_SAME_OWNER_PHASE_WITNESS_COMPLETE' and rows[-1]['active_credit'] is False,'exact completed P16 actual donor, no activation')
    source={x['key']:x for x in rows[0]['probe']};free={(x['source'],x['mode']):x['panel']for x in rows if x['stage']=='free_phase'}
    out=[]
    for p in rows:
        if p['stage']!='phase_pair':continue
        k=(p['source'],p['mode']);x=source[k[0]];f=free[k];t=p['teacher'];parsed=lesson(t,x,p['starting_raw'],p['actual_teacher_post_before_discard']);ff=free_first(f)
        req(p['starting_raw']==f['owner_before']==f['owner_after'] and p['raw_historical_rollback_exact'] is True and p['teacher_original_writer'] is True and ff is not None,'actual source-scoped pre-W teacher/free join')
        for r,z in zip(t['writer'],parsed['positions']):
            err=raw_error(r);req(z['actual_read_cap_join'] is True,'actual teacher read joins cap')
            out.append(dict(source=k[0],source_sha=x['raw_sha'],mode=k[1],phase='ONSET'if r['position']==0 else'STOP',position=r['position'],teacher_target=r['teacher_target'],teacher_score_sha=r['scores_sha'],actual_teacher_read_sha=r['teacher_read_sha'],actual_native_error_sha=sha(err),actual_error_bytes_verified=True,actual_native_error_norm=float(np.linalg.norm(np.frombuffer(err,dtype='<f4').astype(np.float64))),native_receipt_sha=r['receipt_sha'],rounded_delta_sha=r['delta_certificate']['rounded_delta_sha'],actual_W_norm=r['w_applied'],start_W=r['w_before'],end_W=r['w_after'],teacher_physical=z['physical'],source_role_authority='not V17 cue/row proof',strict_Write_admitted=False))
    req(len(out)==16,'actual 16 stock phase positions')
    return dict(raw_sha=V12E_SHA,stock_positions=out,stock_actual_error_bytes_verified=len(out),native_owner_created=False,active_credit=False,scope='pre-write stock witness only; no V17 candidate or old guard')
def validate_ask(path,expected_sha,p14):
    # Raw native writer/query/pair records stream; panel score bytes already independently audited P14.
    h=hashlib.sha256();first=collections.defaultdict(dict);wr=collections.defaultdict(list);live=collections.defaultdict(list);pan=collections.defaultdict(dict);owner={};terminal=None;start=None;anchor=None;checkpoints=[]
    for line in path.open('rb'):
        h.update(line);r=json.loads(line);s=r['stage'];a=r.get('credit_arm')
        if s=='start':start=r
        elif s=='A_checkpoint':checkpoints.append(r)
        elif s=='same_owner_anchor':anchor=r
        elif s in ('arm_start','arm_restored'):owner.setdefault(r['arm'],{})[s]=r
        elif s=='terminal':terminal=r
        elif a:
            if s in ('train_query','native_pair_credit','live_W'):first[a].setdefault(s,r)
            if s=='writer':wr[a].append(r['receipt'])
            elif s=='live_W':live[a].append(r)
            elif s=='panel' and r['tag'] in ('final-A','final-B'):pan[(a,r['tag'])][r['key']]=dict(split=r['split'],exact=r['exact'],expected=r['expected'],actual=r['actual']['decision_ids'])
    req(h.hexdigest()==expected_sha==p14['raw_sha'] and terminal['status']=='COMPLETE' and terminal['release_permitted'] is False and p14['same_owner'] is True,'exact audited actual complete Ask repeat')
    req(set(first)==set(ARMS) and set(owner)==set(ARMS) and anchor,'actual four donor phase trajectories')
    base=first[ARMS[0]];q0=base['train_query'];w0=base['live_W'];p0=base['native_pair_credit']['actual'][0];first_evidence={}
    for a in ARMS:
        b=first[a];q=b['train_query'];w=b['live_W'];p=b['native_pair_credit']['actual'][0];prior=w.get('phase_error',{}).get('original_error_sha',w['error_sha'])
        req(q['source_ids']==q0['source_ids'] and q['key']==q0['key'] and q['q']==q0['q'] and q['q_raw']==q0['q_raw'] and q['events']==q0['events'] and q['poles']==q0['poles'],'actual source prep query and physical bytes same before any B writer')
        req(w['position']==0 and w['target']==w0['target'] and w['w_before']==w0['w_before'] and w['actual_input_sha']==w0['actual_input_sha'] and w['candidate_sha']==w0['candidate_sha'] and prior==w0['error_sha'] and p==p0,'actual first pre-write read input/original error hash and native credit parity')
        req(owner[a]['arm_start']['owner']==owner[a]['arm_restored']['owner']==anchor['owner'] and owner[a]['arm_start']['rng']==owner[a]['arm_restored']['rng']==anchor['rng'],'actual donor A owner restore')
        first_evidence[a]=dict(source=q['key'],source_ids=q['source_ids'],physical_query_payload_sha=sha(canon(q['events'])),raw_query_sha=q['q_raw']['sha256'],selected_query_sha=q['q']['sha256'],actual_input_sha=w['actual_input_sha'],original_error_sha=prior,w_before=w['w_before'],native_precredit=p,full_score_bytes_before_write=False,actual_read_bytes_before_write=False,actual_original_modified_error_bytes=False)
    dose={};ref=wr[ARMS[0]]
    def sums(rows):return {p:math.fsum(r['w_applied']for r in rows if r['role']==p)for p in PH}
    target={p:.65*x for p,x in sums(ref).items()}
    for a in ARMS:
        w=wr[a];l=live[a];req(len(w)==len(l)==192,'192 actual slots')
        req(all(x['w_applied']==y['applied_native_norm'] and x['w_before']==y['w_before'] and x['w_after']==y['w_after'] for x,y in zip(w,l)),'actual represented scalar/hash receipt joins')
        dose[a]=dict(total=sums(w),wave_per_phase=[sums(w[i:i+64])for i in (0,64,128)],eventful_by_wave_phase=[{p:sum(r['scored']for r in w[i:i+64]if r['role']==p)for p in PH}for i in (0,64,128)])
    matched=ARMS[1:];spreads={p:max(dose[a]['total'][p]for a in matched)-min(dose[a]['total'][p]for a in matched)for p in PH}
    req(all(spreads[p]<=max(.0002,1e-5*target[p])for p in PH),'actual total phase caps matched')
    wave_spreads=[{p:max(dose[a]['wave_per_phase'][i][p]for a in matched)-min(dose[a]['wave_per_phase'][i][p]for a in matched)for p in PH}for i in range(3)]
    prefix_max={}
    for p in PH:
        seq={a:np.cumsum([r['w_applied'] if r['role']==p else 0. for r in wr[a]],dtype=np.float64)for a in matched}
        z=np.stack(list(seq.values()));prefix_max[p]=float(np.max(z.max(axis=0)-z.min(axis=0)))
    retention={a:dict(old_held_exact=sorted(k for k,x in pan[(a,'final-A')].items()if x['split']=='heldout' and x['exact']),old_held_lost=sorted(k for k,x in pan[(a,'final-A')].items()if x['split']=='heldout' and not x['exact']),old_all_exact=sum(x['exact'] for x in pan[(a,'final-A')].values()),B_exact=sum(x['exact']for x in pan[(a,'final-B')].values()),strict_prepost_held_gains=p14['B_held_gains'][a],intermediate_B_wave_A_retention=None)for a in matched}
    old_sets=[set(retention[a]['old_held_exact'])|set(retention[a]['old_held_lost'])for a in matched];req(all(x==old_sets[0]for x in old_sets),'same old held instance roster')
    return dict(raw_sha=expected_sha,seed=start['seed'],prior_A_gate=checkpoints,first_same_source_prewrite_partial_proof=first_evidence,dose_target=target,actual_dose=dose,total_phase_spread=spreads,per_wave_phase_spread=wave_spreads,cumulative_slot_phase_max_spread=prefix_max,temporally_matched=False,held_old_retention=retention,scope='actual phase-only donor with no V17 source 2x2, no full pre-update scores/errors raw, no intermediate old A checkpoints')
def run(v12e,ask):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    f14=(PERF/'P14/result3679.json').read_bytes();f16=(PERF/'P16/result.json').read_bytes();v17=(PERF.parent/'blue_hmce_engineering/source_phase_factorial_v17.py').read_bytes()
    req(sha(f14)==P14_SHA and sha(f16)==P16_SHA and sha(v17)==V17_SHA,'exact frozen independent prior and V17 schema pins')
    s=validate_v12e(v12e);a=validate_ask(ask,ASK_SHA,json.loads(f14))
    return dict(scope='actual donor partial prerequisite witness adapter, never a V17 fixture or candidate',actual_native_owner_created=False,V17_schema_sha=V17_SHA,P14_sha=P14_SHA,P16_sha=P16_SHA,V12e=s,Ask3679=a,V17_objects_constructed=[],factorial_computed=False,native_activation=False,production=False,release_permitted=False,missing=['V17 exact 76-source cohort and source-only registry/enrollment','whole V17 owner stamp including chemistry/CA3/Mesh/source lease/assets/RNG','actual live occurrence/row/epoch authority and protected 64D cue before and after cleanup','four same-owner factorial cells (no source factor in Ask donor)','full actual first native teacher score/read bytes and modified/original full error arrays for phase treatment and sham (Ask raw hashes only)','actual old A guard train-only basis and margin full receipt mapped to V17 cohort','actual A old held instance retention at each B checkpoint, B pair/grammar/both independent held strata','matching temporal W path not achieved by equal total dose','independent Ask3681 terminal replication and other V17 prerequisites'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('v12e',type=Path);p.add_argument('ask',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.v12e,a.ask);a.out.write_text(json.dumps(d,indent=2,allow_nan=False));print('stock actual error bytes verified',d['V12e']['stock_actual_error_bytes_verified'],'V17 native_activation',d['native_activation'])
