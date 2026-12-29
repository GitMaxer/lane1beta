#!/usr/bin/env python3
"""Independent actual context pair and STOP projector audit."""
from __future__ import annotations
import argparse,importlib.util,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from y02_audit import arr,req,sha
spec=importlib.util.spec_from_file_location('yellow_y05_independent',BASE/'y05'/'audit.py');a5=importlib.util.module_from_spec(spec);spec.loader.exec_module(a5)

def group(source):
    p=source.split('-');req(len(p)==4 and p[-1]=='train'and p[0]in('A','B')and p[1]in('0','1','2','3'),'actual anchor grouping');return p[1]

def audit(path):
    base=a5.a4.audit(path);blob=Path(path).read_bytes();rows=[json.loads(line)for line in blob.splitlines()];mode=rows[0]['pair_regime'];req(mode in ('pair_guard','pair_mass_sham'),'fixed context protection regime')
    if base['status']!='INDEPENDENT_NATIVE_ACQUISITION_AUDIT_PASS':return dict(status='NOT_QUALIFIED',pair_regime=mode,acquisition_audit=base)
    req(all(r['pair_regime']==mode for r in rows),'single regime');a5.check_B(rows,base)
    writers={r['receipt']['lesson_id']+':'+str(r['receipt']['position']):r['receipt']for r in rows if r['stage']=='writer'}
    updates=[r for r in rows if r['stage']=='pair_guard'];req(len(updates)==sum(r['scored']for r in writers.values()),'actual scored writer inventory')
    bank={};summary=defaultdict(Counter);ratios=defaultdict(list);drifts=defaultdict(list);pred_errors=defaultdict(list);seen=set()
    for r in updates:
        role=r['role'];pos=0 if role=='ONSET'else 1;k=r['lesson_id']+':'+str(pos);req(k not in seen and k in writers,'unique actual teacher position');seen.add(k);w=writers[k]
        req(w['scored']and w['target']==r['target']and w['role']==role and w['w_before']==r['teacher_w_before']and w['ticks']==r['ticks'],'actual native teacher/writer join')
        req(abs(w['w_applied']-r['native_applied_norm'])<=1e-5 and abs(r['native_applied_norm']-r['native_update_norm'])<=2e-4*max(1.,r['native_update_norm']),'actual native rank-one W receipt')
        source=r['lesson_id'].split('-',2)[2];g=group(source);req(r['source']==source and r['anchor_group']==g,'actual source context grouping')
        eligible=list(bank.items())if role=='STOP'else[(s,v)for s,v in bank.items()if group(s)==g and v[1]!=r['target']];prior=[v[0]for _,v in eligible];rival=50256 if role=='STOP'else r['target'];projection='stop_guard'if role=='STOP'or mode=='pair_guard'else'mass_sham'
        req(r['rival_token']==rival and r['projection']==projection,'actual context rival and arm')
        x=arr(r['feature']);z=arr(r['projected']);protected=r['protected'];req(len(protected)==len(prior)==len(r['prior_margins'])==len(r['after_margins'])==len(r['margin_drift']),'causal eligible bank inventory')
        for recorded,(src,(v,target))in zip(protected,eligible):req(recorded['source']==src and recorded['target']==target and recorded['feature_sha']==sha(v.tobytes()),'exact prior observed context feature inventory')
        expected,rank,budget=a5.expect(x,prior,projection);tol=2e-6*max(1.,np.linalg.norm(x));req(float(np.max(np.abs(expected-z)))<tol and r['math']['rank']==rank,'independent represented projection')
        req(abs(float(np.linalg.norm(z.astype(np.float64)))-r['math']['requested_norm'])<tol,'actual requested norm receipt')
        req(abs(r['native_update_norm']-r['gain']*r['native_error_norm']*np.linalg.norm(z.astype(np.float64)))<2e-4*max(1.,r['native_update_norm']),'actual gain and update norm')
        summary[role]['updates']+=1;summary[role]['native_applied_sum']+=r['native_applied_norm'];summary[role]['ranked_events']+=int(rank>0);ratios[role].append(r['math']['ratio'])
        reported=np.asarray(r['margin_drift']);before=np.asarray(r['prior_margins']);after=np.asarray(r['after_margins']);req(np.allclose(after-before,reported,rtol=0,atol=1e-12),'recorded actual prior margin arithmetic')
        predicted=np.array([r['gain']*float(np.dot(p.astype(np.float64),z.astype(np.float64)))*(v['error_target']-v['error_rival'])for p,v in zip(prior,protected)])
        if len(predicted):
            delta=np.abs(predicted-reported);req(np.max(delta)<=3e-5*max(1.,float(np.max(np.abs(before))),float(np.max(np.abs(predicted)))),'actual margin drift vs native rank-one update');pred_errors[role].extend(delta.tolist());drifts[role].extend(reported.tolist())
            if projection=='stop_guard':req(np.max(np.abs(reported))<=3e-5*max(1.,float(np.max(np.abs(before)))),'represented context/STOP protection')
        if role=='ONSET':bank[source]=(x.copy(),r['target']);req(len(bank)<=12,'causal bank cap')
    metrics={}
    for role,values in summary.items():
        d=drifts[role];metrics[role]=dict(values,mean_native_norm_ratio=float(np.mean(ratios[role])),protected_margin_instances=len(d),mean_actual_margin_drift=float(np.mean(d))if d else None,negative_margin_instances=sum(v< -1e-6 for v in d),max_abs_margin_drift=max(map(abs,d),default=None),max_prediction_vs_actual_error=max(pred_errors[role],default=None))
    return dict(status='INDEPENDENT_CONTEXT_PAIR_PROJECTOR_AUDIT_PASS',pair_regime=mode,seed=base['seed'],raw_sha256=base['raw_sha256'],raw_bytes=len(blob),actual_scored_updates=len(updates),per_role=metrics,acquisition_audit=base,execution_permitted=False,release_permitted=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=audit(a.raw)
    with a.out.open('x')as f:json.dump(r,f,sort_keys=True,indent=2);f.write('\n')
    print(r['status'],r['pair_regime'],r.get('seed'),r.get('per_role'),r.get('acquisition_audit',{}).get('A_result'),r.get('acquisition_audit',{}).get('B_result'))
if __name__=='__main__':main()
