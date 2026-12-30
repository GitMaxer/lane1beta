#!/usr/bin/env python3
"""Verify archives, bounds and native decision receipt counts independent of fit."""
import argparse,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_source_state_admission import eventful_keys,source_state_admission

def need(ok,msg):
    if not ok:raise ValueError(msg)

def verify(path,assets):
    oldpath=path.parent.parent/'native_refined_guard_replication_v674'/'verify_results.py'
    spec=importlib.util.spec_from_file_location('v674_verifier',oldpath);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    base=mod.verify(path,assets)
    d=json.loads(path.read_text());prior=json.loads((oldpath.parent/'seed-6741.json').read_text());s=d['terminal_study']
    a=d['arms']['aligned_refined'];b=prior['arms']['aligned_refined']
    parity={k:a[k]==b[k] for k in ('pins','replay_ticks','actual_updates','pair_receipts','local_receipts','source_gate')}
    parity.update(weights=a['pins']['weights']==b['pins']['weights'],source=a['pins']['source']==b['pins']['source'],all_raw_free_rows=all(c['reports'][g]['rows']==prior['refined_study']['cells'][n]['reports'][g]['rows'] for n,c in d['refined_study']['cells'].items() for g in c['reports']))
    need(s['anchor_restored'] and s['training_only'] and s['heldout_not_used_for_fit'] and not s['release_permitted'],'terminal study not closed')
    need(s['anchor']==a['pins'],'wrong terminal anchor')
    arc=s['archive'];X,Y=load_teacher_features(path.parent/arc['file'],arc,s['receipts'],expected_anchor_sha256=s['anchor']['weights']['projector'],expected_archive_sha256=arc['sha256'])
    need(tuple(map(tuple,s['keys']))==eventful_keys(s['receipts']) and tuple(k[2] for k in s['keys'])==Y,'teacher key mismatch')
    G=[r['lesson_kind'] for r in s['receipts'] for row in r['positions'] if row['eventful']]
    need(G==s['groups'] and all(r['physical_source_record']==(r['lesson_kind']!='T') for r in s['receipts']),'teacher provenance mix')
    stop=np.array(Y)==50256;x=X.double().numpy();R=np.array(s['role']);A=x*np.where(stop,1.,-1.)[:,None];C=np.array(s['content'])
    need(abs(s['budget']-sum(r['local']['actual_eos_norm'] for r in a['local_receipts'] if r['local'] is not None))<1e-12,'budget mismatch')
    result=dict(historical_raw_parity=parity,baseline=base,teacher=dict(rows=len(Y),declared=s['expected_positions'],ticks=s['capture_ticks'],stop=int(stop.sum()),content_wrong=int(((C<=0)&~stop).sum()),role_wrong=int((R<=0).sum()),groups=G,budget=s['budget']),arms={})
    for name,q in s['arms'].items():
        mask=np.asarray(q['mask'],dtype=bool)
        known=np.array(G)!='T';expected=np.ones(len(Y),dtype=bool) if name=='all_train_roles' else known|(~stop&(R>0))
        need(np.array_equal(mask,expected),'fit mask drift')
        b=q['floor']-R[mask];cert=q['solver'];mat=A[mask];row=dict(selected=int(mask.sum()),solver=cert)
        if 'farkas' in cert:
            lam=np.array(cert['farkas']);err=np.linalg.norm(lam@mat);rhs=float(lam@b)
            need(np.min(lam)>=0 and abs(lam.sum()-1)<1e-7 and abs(rhs-cert['farkas_required_change'])<1e-8,'invalid Farkas witness')
            need(cert['bounded_contradiction']==bool(rhs>s['budget']*err+1e-7),'unverified bounded infeasibility')
            row['explicit_farkas_norm']=float(err)
        if 'rounded_delta' in q:
            delta=np.array(q['rounded_delta']);role=R+A@delta
            need(np.allclose(role,q['rounded_role'],atol=1e-12,rtol=0) and abs(np.linalg.norm(delta)-q['rounded_norm'])<1e-10,'rounded correction mismatch')
        if name in s['fitted_candidates']:
            need(q['anchor_restored'] and q['rounded_norm']<=s['budget']+1e-7 and q['rounded_shortfall']<=1e-6,'candidate budget or rollback')
            m=q['source_capture'];cell=q['cell'];p=cell['pins'];ar=m['archive'];xx,yy=load_teacher_features(path.parent/ar['file'],ar,m['receipts'],expected_anchor_sha256=p['weights']['projector'],expected_archive_sha256=ar['sha256'])
            pre=d['capture']['pre'];t=lambda v:torch.tensor(v,dtype=torch.float64)
            gate=source_state_admission(tuple(map(tuple,pre['keys'])),t(pre['content']),t(pre['role']),eventful_keys(m['receipts']),t(m['content']),t(m['role']),eos_token=50256)
            need(json.loads(json.dumps(gate))==q['source_gate'] and cell['exact_owner_restored'] and not cell['heldout_used_for_choice'] and p['source']==s['anchor']['source'],'source gate or owner mismatch')
            row['source_gate']=gate;row['reports']={}
            for g,r in cell['reports'].items():
                n=0;im=0;ticks=0;reads=0;prefix=0
                for declared,v,obs in zip(d['declared_cases'][g],r['rows'],cell['reads'][g],strict=True):
                    need(v['case_id']==declared['case_id'] and v['native_surface_verified'] and len(obs)==len(v['raw_decisions']),'free receipt mismatch')
                    selected=[]
                    for x,raw in zip(obs,v['raw_decisions'],strict=True):
                        need(x['prefix']==selected and x['physical_tick_ids']==raw['physical_observation']['frame_ticks'] and x['eventful']==raw['raw_eos']['available'],'native physical decision mismatch')
                        need(data_sha256(torch.tensor(x['feature'],dtype=torch.float32))==x['feature_sha256'],'native feature hash')
                        if x['eventful']:need(x['parts']['margin']==raw['raw_eos']['eos_margin'] and x['parts']['winner']==raw['raw_eos']['winner_token_id'],'native raw winner mismatch')
                        if raw['selected'] is not None:selected.append(raw['selected'])
                    need(selected==v['decision_ids'],'native decision trajectory mismatch')
                    correct=bool(v['observed_output'].strip()) and v['observed_output'].strip() in {z.strip() for z in declared['accepted']} and v['finish_reason']=='learned_eos' and not v['eventless_decisions']
                    need(correct==v['completed_correct'],'native output rescoring mismatch')
                    n+=correct;im+=v['immediate_eos'];ticks+=v['physical_ticks'];reads+=len(obs);prefix+=selected[:5]==[314,836,470,760,13]
                need(n==r['completed_correct'] and im==r['immediate_eos'] and ticks==r['physical_ticks'],'native summary mismatch')
                row['reports'][g]=dict(correct=n,cases=len(r['rows']),immediate=im,ticks=ticks,reads=reads,refusal_prefixes=prefix)
        result['arms'][name]=row
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(verify(a.path,a.assets),indent=2)+'\n')
