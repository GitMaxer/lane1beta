#!/usr/bin/env python3
"""Audit actual native lesson receipts and recompute signed EOS geometry."""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.native_eos_cone import cone_project
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_source_state_admission import eventful_keys,source_state_admission


def need(ok,msg):
    if not ok:raise ValueError(msg)


def capture(path,m):
    a=m['archive'];X,Y=load_teacher_features(path.parent/a['file'],a,m['receipts'],expected_anchor_sha256=m['pins']['weights']['projector'],expected_archive_sha256=a['sha256'])
    keys=eventful_keys(m['receipts']);need(keys==tuple(map(tuple,m['keys'])) and tuple(k[2] for k in keys)==Y and m['pin_before_after_each'],'bad physical source archive')
    return X,Y,keys


def behavior(d,key):
    b=d['behavior'][key];expected=d['behavior']['pre']['declared_cases'];out={}
    need(b['exact_owner_restored'] and not b['heldout_used_for_choice'] and b['declared_cases']==expected,'behavior inventory/owner drift')
    for k,g in b['reports'].items():
        rows=g['rows'];cases=expected[k];need(len(rows)==len(cases)==g['case_count'],'case count')
        counts=dict(correct=0,immediate=0,learned=0,empty=0,ticks=0,correct_later_STOP=0)
        for r,c in zip(rows,cases,strict=True):
            need(r['case_id']==c['case_id'] and r['native_surface_verified'],'invalid native case')
            selected=[x['selected'] for x in r['raw_decisions'] if x['selected'] is not None];need(selected==r['decision_ids'],'native decision ledger')
            eos=r['finish_reason']=='learned_eos';need(eos==bool(selected and selected[-1]==50256),'native STOP contradiction')
            imm=eos and len(selected)==1;correct=bool(r['observed_output'].strip()) and r['observed_output'].strip() in {v.strip() for v in c['accepted']} and eos and not r['eventless_decisions']
            need(imm==r['immediate_eos'] and eos==r['learned_eos'] and correct==r['completed_correct'],'behavior score contradiction')
            counts['correct']+=correct;counts['immediate']+=imm;counts['learned']+=eos;counts['empty']+=not r['observed_output'].strip();counts['ticks']+=r['physical_ticks'];counts['correct_later_STOP']+=correct and not imm
        need(counts['correct']==g['completed_correct'] and counts['immediate']==g['immediate_eos'] and counts['learned']==g['learned_eos'] and counts['empty']==g['empty'] and counts['ticks']==g['physical_ticks'],'aggregate mismatch')
        out[k]=counts
    return out


def verify(path):
    d=json.loads(path.read_text());c=d['lesson_comparison'];arms=c['arms'];names=('stock','no_projector_write','cone','scaled_stock')
    need(d['status']=='complete' and d['fitted_owner_restored'] and c['exact_candidate_rollback'] and c['training_only'] and not c['release_permitted'] and not d['heldout_used'],'incomplete/unsafe V669')
    need(set(arms)==set(names),'missing lesson arm')
    pre=d['capture']['pre'];X,Y,K=capture(path,pre);need(len(Y)==12 and c['source_feature_archive']==pre['archive'],'pre source mismatch')
    fixed=[x if y==50256 else -x for x,y in zip(X,Y,strict=True)];preW=d['behavior']['pre']['pins']['weights']['projector'];stock=d['behavior']['candidate']['pins']
    need(arms['stock']['pins']==stock and arms['stock']['same_stock_owner'] and arms['stock']['ticks']==d['candidate_replay_ticks'] and arms['stock']['pair_receipts']==d['pair_receipts'],'stock replay parity failed')
    out=dict(seed=d['seed'],arms={},baseline_behavior=behavior(d,'pre'),root_restored=True)
    t=lambda z:torch.tensor(z,dtype=torch.float64)
    for name in names:
        a=arms[name];need(a['exact_root_rollback'] and a['source_unchanged'] and a['pins']['source']==d['behavior']['pre']['pins']['source'],'root/source failed')
        need(sum(r['native_updated'] for r in a['local_receipts'])==a['actual_updates'],'actual local credit count')
        seen=[];total_prop=total_write=total_cone=0.;held=nonzero=violations=0;worst=0.;dose_error=0.;role_counts={'continue':0,'stop':0};stop_write=0
        for row in a['local_receipts']:
            need(len(row['ticks']) and len(row['ticks'])==len(set(row['ticks'])) and row['native_receipt']['updated']==row['native_updated'],'invalid native physical receipt')
            loc=row['local'];expected=int(row['native_updated'] and name!='no_projector_write')
            need(row['calls']==expected and (loc is not None)==bool(expected),'unexpected local update')
            if not expected:
                if name=='no_projector_write':need(float(row['native_receipt'].get('readout_applied_delta_norm',0.))==0.,'no-write sham altered projector')
                continue
            x=torch.tensor(loc['feature'],dtype=X.dtype);p=torch.tensor(loc['proposed_eos_delta'],dtype=X.dtype);w=torch.tensor(loc['applied_eos_delta'],dtype=X.dtype)
            need(data_sha256(x)==loc['feature_sha256'] and x.shape==p.shape==w.shape==(X.shape[1],) and row['target']==loc['target'],'wrong feature or role')
            signed=x if row['target']==50256 else -x;normals=torch.stack(fixed+seen+[signed]);q,cert=cone_project(p,normals)
            need(loc['normals']==len(normals) and all(cert[k]==loc['cone'][k] for k in cert),'projection computation mismatch')
            n=normals.double()/normals.double().norm(dim=1,keepdim=True);low=float((n@w.double()).min());pn=float(p.double().norm());wn=float(w.double().norm());qn=float(q.double().norm())
            need(abs(low-loc['constraint_min_normalized'])<1e-10 and abs(pn-loc['stock_eos_norm'])<1e-10 and abs(wn-loc['actual_eos_norm'])<1e-10 and abs(qn-loc['matched_norm_target'])<1e-10,'rounded delta geometry mismatch')
            if name=='stock':need(torch.equal(p,w),'stock EOS delta not exact')
            if name=='cone':need(low>=-2e-7 and wn<=pn+2e-7,'cone breach')
            if name=='scaled_stock':
                # Minor per-component float32 rounding on actual W writes is allowed.
                expected_delta=p*(float(q.norm())/max(float(p.norm()),1e-30));need(torch.allclose(w,expected_delta,rtol=0.,atol=2e-7),'scaled control drift')
                dose_error=max(dose_error,abs(wn-qn))
            role='stop' if row['target']==50256 else 'continue';role_counts[role]+=1;stop_write+=int(role=='stop' and wn>1e-8)
            seen.append(signed);total_prop+=pn;total_write+=wn;total_cone+=qn;nonzero+=wn>1e-8;violations+=low < -2e-7;worst=min(worst,low);held+=bool(loc['cone'].get('held_infeasible_numerical') or loc['cone'].get('rounded_held'))
        if name=='no_projector_write':need(a['projector_unchanged'] and a['pins']['weights']['projector']==preW and a['eos_delta_norm']==0.,'sham W changed')
        name_capture='original' if name=='stock' else 'lesson_'+name;m=d['capture'][name_capture];_,_,J=capture(path,m)
        gate=source_state_admission(K,t(pre['content']),t(pre['role']),J,t(m['content']),t(m['role']),eos_token=50256)
        need(json.loads(json.dumps(gate))==a['source_gate'] and m['pins']==a['pins'] and d['behavior'][a['behavior_key']]['pins']==a['pins'],'source gate/owner mismatch')
        out['arms'][name]=dict(ticks=a['ticks'],actual_updates=a['actual_updates'],projector_calls=sum(r['calls'] for r in a['local_receipts']),roles=role_counts,source_gate=dict(admitted=gate['admitted'],protected=gate['protected'],lost=gate['lost']),behavior=behavior(d,a['behavior_key']),eos_final_delta_norm=a['eos_delta_norm'],sum_proposed_norm=total_prop,sum_applied_norm=total_write,sum_projected_norm=total_cone,nonzero_eos_writes=nonzero,nonzero_STOP_writes=stop_write,negative_signed_constraint_calls=violations,worst_normalized_delta=worst,numerical_holds=held,max_scaled_norm_error=dose_error,nonW_sha256=a['nonW'])
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();s=json.dumps(verify(a.path),indent=2)+'\n'
    if a.out:a.out.write_text(s)
    else:print(s,end='')
