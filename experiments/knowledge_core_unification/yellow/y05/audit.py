#!/usr/bin/env python3
"""Independent actual local projector protection audit; no fitted decoder."""
from __future__ import annotations
import argparse,importlib.util,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from y02_audit import arr,req,sha
spec=importlib.util.spec_from_file_location('y04_independent_audit',BASE/'y04'/'audit.py');a4=importlib.util.module_from_spec(spec);spec.loader.exec_module(a4)

def expect(x,prior,mode):
    n=np.asarray(x,dtype=np.float64);norm=np.linalg.norm(n)
    if mode=='stock'or not prior:return n,0,norm
    a=np.stack(prior).astype(np.float64);a/=np.linalg.norm(a,axis=1,keepdims=True)
    _,s,v=np.linalg.svd(a,full_matrices=False);rank=int(np.sum(s>s[0]*1e-8));q=v[:rank].T;guard=n-q@(q.T@n);budget=np.linalg.norm(guard)
    if mode=='stop_guard':return guard,rank,budget
    rng=np.random.default_rng(71037+4099*rank+11*x.size);q,_=np.linalg.qr(rng.normal(size=(x.size,rank)),mode='reduced');z=n-q@(q.T@n);z*=budget/np.linalg.norm(z);return z,rank,budget

def check_B(rows,base):
    br=base.get('B_result')
    if br is None:return
    d=rows[0]['design'];a=base['A_result'];panels={(r['tag'],r['key']):r for r in rows if r['stage']=='panel'}
    req(br['old_acquired']==len(a['gained']) and br['old_all_exact']==sum(panels['post-B-A',k]['exact']is True for k in d['held_a']) and br['new_exact']==sum(panels['post-B-B',k]['exact']is True for k in d['held_b']),'independent B exact inventory')
    req(br['new_gained']==sum(panels['pre-B',k]['exact']is False and panels['pre-B',k]['ranks'][0]['eventful']and panels['post-B-B',k]['exact']is True for k in d['held_b']),'independent B newly acquired answers')

def audit(path):
    base=a4.audit(path);blob=Path(path).read_bytes();rows=[json.loads(line)for line in blob.splitlines()];mode=rows[0]['projector_regime'];req(mode in ('stock','stop_guard','mass_sham'),'fixed projector regime')
    if base['status']!='INDEPENDENT_NATIVE_ACQUISITION_AUDIT_PASS':return dict(status='NOT_QUALIFIED',projector_regime=mode,acquisition_audit=base)
    req(all(r['projector_regime']==mode for r in rows),'single projector regime');check_B(rows,base)
    writers={r['receipt']['lesson_id']+':'+str(r['receipt']['position']):r['receipt']for r in rows if r['stage']=='writer'}
    updates=[r for r in rows if r['stage']=='projector_guard'];req(len(updates)==sum(r['scored']for r in writers.values()),'actual scored writer inventory')
    bank={};summary=defaultdict(Counter);ratios=[];drifts=[];pred_errors=[];guard_count=0;seen=set();phase_ratios=defaultdict(list);phase_drifts=defaultdict(list)
    for r in updates:
        role=r['role'];pos=0 if role=='ONSET'else 1;k=r['lesson_id']+':'+str(pos);req(k not in seen and k in writers,'unique actual teacher position');seen.add(k);w=writers[k]
        req(w['scored']and w['target']==r['target']and w['role']==role and w['w_before']==r['teacher_w_before']and w['ticks']==r['ticks'],'actual native teacher/writer join')
        req(abs(w['w_applied']-r['native_applied_norm'])<=1e-5 and abs(r['native_applied_norm']-r['native_update_norm'])<=2e-4*max(1.,r['native_update_norm']),'actual native rank-one W receipt')
        x=arr(r['feature']);z=arr(r['projected']);prior=[v[0]for v in bank.values()];protected=r['protected']
        req(len(protected)==len(prior)==len(r['prior_margins'])==len(r['after_margins'])==len(r['margin_drift']),'causal protected bank inventory')
        for recorded,(src,(v,target))in zip(protected,bank.items()):req(recorded['source']==src and recorded['target']==target and recorded['feature_sha']==sha(v.tobytes()),'exact prior observed ONSET feature inventory')
        expected,rank,budget=expect(x,prior,mode if role=='STOP'else'stock');tol=2e-6*max(1.,np.linalg.norm(x))
        req(float(np.max(np.abs(expected-z)))<tol and r['math']['rank']==rank,'independent represented projection')
        req(abs(float(np.linalg.norm(z.astype(np.float64)))-r['math']['requested_norm'])<tol,'actual requested norm receipt')
        req(abs(r['native_update_norm']-r['gain']*r['native_error_norm']*np.linalg.norm(z.astype(np.float64)))<2e-4*max(1.,r['native_update_norm']),'actual gain and update norm')
        summary[role]['updates']+=1;summary[role]['native_applied_sum']+=r['native_applied_norm']
        if role=='STOP':
            phase=r['lesson_id'].split('-',2)[2].split('-')[0];phase_ratios[phase].append(r['math']['ratio']);ratios.append(r['math']['ratio']);guard_count+=int(rank>0);reported=np.asarray(r['margin_drift']);before=np.asarray(r['prior_margins']);after=np.asarray(r['after_margins']);req(np.allclose(after-before,reported,rtol=0,atol=1e-12),'recorded actual prior margin arithmetic')
            predicted=np.array([r['gain']*float(np.dot(p.astype(np.float64),z.astype(np.float64)))*(v['error_target']-v['error_eos'])for p,v in zip(prior,protected)])
            if len(predicted):
                delta=np.abs(predicted-reported);req(np.max(delta)<=3e-5*max(1.,float(np.max(np.abs(before))),float(np.max(np.abs(predicted)))),'actual margin drift vs native rank-one update')
                pred_errors.extend(delta.tolist());drifts.extend(reported.tolist());phase_drifts[phase].extend(reported.tolist())
                if mode=='stop_guard':req(np.max(np.abs(reported))<=3e-5*max(1.,float(np.max(np.abs(before)))),'represented STOP protection')
        if role=='ONSET':bank[r['lesson_id'].split('-',2)[2]]=(x.copy(),r['target']);req(len(bank)<=12,'causal bank cap')
    return dict(status='INDEPENDENT_STOP_PROJECTOR_AUDIT_PASS',projector_regime=mode,seed=base['seed'],raw_sha256=base['raw_sha256'],raw_bytes=len(blob),actual_scored_updates=len(updates),STOP_ranked_events=guard_count,per_role={k:dict(v)for k,v in summary.items()},STOP_mean_native_norm_ratio=float(np.mean(ratios))if ratios else None,protected_margin_instances=len(drifts),STOP_mean_actual_margin_drift=float(np.mean(drifts))if drifts else None,STOP_negative_margin_instances=sum(v< -1e-6 for v in drifts),STOP_max_abs_margin_drift=max(map(abs,drifts),default=None),STOP_max_prediction_vs_actual_error=max(pred_errors,default=None),STOP_by_phase={k:dict(events=len(v),mean_norm_ratio=float(np.mean(v)),protected_margin_instances=len(phase_drifts[k]),negative_margin_instances=sum(x< -1e-6 for x in phase_drifts[k]),mean_drift=float(np.mean(phase_drifts[k]))if phase_drifts[k]else None,max_abs_drift=max(map(abs,phase_drifts[k]),default=None))for k,v in phase_ratios.items()},acquisition_audit=base,execution_permitted=False,release_permitted=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=audit(a.raw)
    with a.out.open('x')as f:json.dump(r,f,sort_keys=True,indent=2);f.write('\n')
    print(r['status'],r['projector_regime'],r.get('seed'),r.get('STOP_mean_actual_margin_drift'),r.get('acquisition_audit',{}).get('A_result'))
if __name__=='__main__':main()
