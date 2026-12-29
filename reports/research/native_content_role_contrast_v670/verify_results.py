#!/usr/bin/env python3
"""Independent evidence checks for four fresh native content-role arms."""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_content_role_contrast_v670 import inventory
from tools.probes.deep_research.native_eos_cone import cone_project
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_source_state_admission import eventful_keys,source_state_admission
from tools.probes.deep_research.native_balanced_margin import exact_collision_ceiling
from dataclasses import asdict


def need(ok,msg):
    if not ok:raise ValueError(msg)


def capture(path,m):
    a=m['archive'];X,Y=load_teacher_features(path.parent/a['file'],a,m['receipts'],expected_anchor_sha256=m['pins']['weights']['projector'],expected_archive_sha256=a['sha256'])
    K=eventful_keys(m['receipts']);need(K==tuple(map(tuple,m['keys'])) and tuple(k[2] for k in K)==Y and m['pin_before_after_each'],'bad actual source archive')
    return X,Y,K


def score(d,key):
    b=d['behavior'][key];need(b['exact_owner_restored'] and not b['heldout_used_for_choice'],'behavior changed owner or used reserves')
    groups={}
    for g,cases in d['declared_cases'].items():
        r=b['reports'][g];rows=r['rows'];need(len(rows)==len(cases)==r['case_count'],'case counts')
        totals=dict(correct=0,immediate=0,learned=0,empty=0,ticks=0,correct_later_STOP=0,first_content_correct=0)
        surfaces={}
        for row,case in zip(rows,cases,strict=True):
            need(row['case_id']==case['case_id'] and row['native_surface_verified'],'receipt identity')
            ids=[j['selected'] for j in row['raw_decisions'] if j['selected'] is not None];need(ids==row['decision_ids'],'native decision mismatch')
            eos=row['finish_reason']=='learned_eos';need(eos==bool(ids and ids[-1]==50256),'native STOP contradiction')
            imm=eos and len(ids)==1;content=bool(row['observed_output'].strip()) and row['observed_output'].strip() in {v.strip() for v in case['accepted']};ok=content and eos and not row['eventless_decisions']
            need(imm==row['immediate_eos'] and eos==row['learned_eos'] and content==row['content_exact'] and ok==row['completed_correct'],'score mismatch')
            totals['correct']+=ok;totals['immediate']+=imm;totals['learned']+=eos;totals['empty']+=not row['observed_output'].strip();totals['ticks']+=row['physical_ticks'];totals['correct_later_STOP']+=ok and not imm
            first=bool(row['observed_output'].strip()) and any(row['observed_output'].strip().split()[0]==v.strip().split()[0] for v in case['accepted']);totals['first_content_correct']+=first;surfaces[row['case_id']]=row['observed_output']
        for k,v in [('completed_correct','correct'),('immediate_eos','immediate'),('learned_eos','learned'),('empty','empty'),('physical_ticks','ticks')]:need(r[k]==totals[v],'group total mismatch')
        groups[g]=dict(totals,outputs=surfaces)
    return groups


def verify(path):
    d=json.loads(path.read_text());facts,alt,cases,lessons=inventory()
    need(d['status']=='complete' and d['root_restored'] and not d['release_permitted'] and not d['heldout_used'] and d['vocab_count']==50257,'incomplete or unsafe experiment')
    need(d['declared_cases']==json.loads(json.dumps({g:[asdict(c) for c in v] for g,v in cases.items()})) and d['lessons']==json.loads(json.dumps(lessons)),'preregistered inventory drift')
    need({x['key']:x['source_record_sha256'] for x in d['source_inventory']}=={k:f.digest() for k,f in facts},'source record mismatch')
    pre=d['capture']['pre'];X,Y,K=capture(path,pre);need(len(Y)==d['pre_positive']==d['declared_source_positions']==sum(len(r['expected_ids']) for r in pre['receipts']) and pre['pins']==d['root_pin'],'unqualified source root')
    fixed=[x if y==50256 else -x for x,y in zip(X,Y,strict=True)];A=d['arms'];names=('contrast_stock','repeat_cone','contrast_cone','contrast_pair');need(set(A)==set(names),'missing arms')
    result=dict(seed=d['seed'],source_inventory=d['source_inventory'],baseline=score(d,'pre'),arms={},root_restored=True)
    t=lambda v:torch.tensor(v,dtype=torch.float64)
    for name in names:
        a=A[name];need(a['root_restored'] and a['pins']['source']==d['root_pin']['source'] and a['sequence']==('repeat' if name=='repeat_cone' else 'contrast'),'root/source/lesson mismatch')
        token_credit=[(i,r) for i,pair in enumerate(a['pair_receipts']) for r in pair['token_credit_receipts']]
        need(len(a['pair_receipts'])==6 and len(token_credit)==len(a['local_receipts']), 'lesson token credit inventory mismatch')
        first_known=[];first_unknown=[];eventless=[]
        for (i,c),r in zip(token_credit,a['local_receipts'],strict=True):
            need(c['target_token_id']==r['target'] and c['mesh_event_available']==r['native_updated'] and c['loss_status']==r['native_status'],'native pair credit mismatch')
            if not r['native_updated']:eventless.append(dict(pair=i,position=c['target_position'],target=c['target_token_id']))
            if c['target_position']==0 and r['local'] is not None:
                (first_known if i<4 else first_unknown).append(torch.tensor(r['local']['feature'],dtype=X.dtype).double())
        locs=[r['local'] for r in a['local_receipts'] if r['local'] is not None];need(len(locs)==a['actual_updates']==sum(r['native_updated'] for r in a['local_receipts']),'credit count')
        seen=[];features=[];labels=[];violations=0;worst=0.;eosnorm=0.;budget=0.;pair_requested=0.;pair_applied=0.;pair_calls=0;guard_holds=0;stop_writes=0
        for row in a['local_receipts']:
            need(row['native_updated']==row['native_receipt']['updated'] and len(row['ticks'])>0 and row['calls']==int(row['native_updated']),'physical credit receipt mismatch')
            loc=row['local']
            if loc is None:continue
            x=torch.tensor(loc['feature'],dtype=X.dtype);p=torch.tensor(loc['proposed_eos_delta'],dtype=X.dtype);w=torch.tensor(loc['applied_eos_delta'],dtype=X.dtype);need(data_sha256(x)==loc['feature_sha256'] and x.shape==p.shape==w.shape==(X.shape[1],),'actual credit feature identity')
            target=row['target'];need(target==loc['target'],'native target mismatch');signed=x if target==50256 else -x
            normals=torch.stack(fixed+seen+[signed]);q,cert=cone_project(p,normals);need(loc['normals']==len(normals) and all(cert[k]==loc['cone'][k] for k in cert),'cone computation mismatch')
            n=normals.double()/normals.double().norm(dim=1,keepdim=True);low=float((n@w.double()).min());wn=float(w.double().norm());pn=float(p.double().norm());need(abs(low-loc['constraint_min_normalized'])<1e-10 and abs(wn-loc['actual_eos_norm'])<1e-10 and abs(pn-loc['stock_eos_norm'])<1e-10,'rounded EOS delta mismatch')
            if name=='contrast_stock':need(torch.equal(p,w),'stock EOS mismatch')
            else:need(low>=-2e-7 and wn<=pn+2e-7,'signed cone violation')
            if name=='contrast_pair':
                b=loc['paired_content'];g=b['guard'];need(not loc['non_eos_uses_stock'] and b['target']==target and b['requested_content_norm']<=b['stock_content_budget']+1e-8,'paired proposal out of budget')
                need(max(g['content_shortfall'],g['role_shortfall'])<=2e-6 and 0<=g['scale']<=1,'source guard violation')
                if target==50256:need(b['rival'] is None and b['requested_content_norm']==0.,'STOP content update')
                else:
                    need(b['rival'] not in (target,50256) and all(0<=c<50257 for c in g['requested_columns']),'rival/column identity')
                    # Prefix role/teacher IDs are BPE token IDs; fresh vocabulary is sorted contiguous.
                    need(set(g['requested_columns'])<={target,b['rival'],50256},'unexpected column')
                    expected=min(b['stock_content_budget'],max(0.,.1-b['gap_before'])/(math.sqrt(2)*float(x.double().norm())))
                    need(abs(expected-b['requested_content_norm'])<2e-7,'paired scalar budget mismatch')
                budget+=b['stock_content_budget'];pair_requested+=b['requested_content_norm'];pair_applied+=g['actual_delta_norm'];pair_calls+=int(b['requested_content_norm']>0);guard_holds+=int(g['scale']==0 and g['requested_columns']!=[])
            else:need(loc['non_eos_uses_stock'],'stock content mode drift')
            seen.append(signed);features.append(x);labels.append(target);violations+=low < -2e-7;worst=min(worst,low);eosnorm+=wn;stop_writes+=int(target==50256 and wn>1e-8)
        collision=exact_collision_ceiling(torch.stack(features),tuple(labels));need(json.loads(json.dumps(collision))==a['local_collision'],'actual teacher collision audit')
        m=d['capture'][name];_,_,J=capture(path,m);gate=source_state_admission(K,t(pre['content']),t(pre['role']),J,t(m['content']),t(m['role']),eos_token=50256)
        need(json.loads(json.dumps(gate))==a['source_gate'] and m['pins']==a['pins'] and d['behavior'][name]['pins']==a['pins'],'source state gate/pin mismatch')
        first_geometry=dict(known=len(first_known),unknown=len(first_unknown),min_cross_role_distance=float(torch.cdist(torch.stack(first_known),torch.stack(first_unknown)).min()) if first_known and first_unknown else None,scope='sequential_teacher_credit_not_fixed_owner')
        result['arms'][name]=dict(eventless_positions=eventless,first_teacher_role_geometry=first_geometry,ticks=a['replay_ticks'],actual_updates=a['actual_updates'],source_gate=dict(admitted=gate['admitted'],protected=gate['protected'],lost=gate['lost']),behavior=score(d,name),local_collision=collision,local_geometry_summary={k:a['local_geometry'][k] for k in ('rows','rank','exact_conflicting_pairs','strongest_pair_upper_bound','impossible_pair_count')},signed_violations=violations,worst_normalized_eos_delta=worst,sum_eos_delta_norm=eosnorm,nonzero_stop_writes=stop_writes,paired_budget=budget,paired_requested_content_norm=pair_requested,paired_total_applied_transaction_norm=pair_applied,paired_nonzero_proposals=pair_calls,paired_guard_holds=guard_holds)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();s=json.dumps(verify(a.path),indent=2)+'\n'
    if a.out:a.out.write_text(s)
    else:print(s,end='')
