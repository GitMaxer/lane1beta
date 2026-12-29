#!/usr/bin/env python3
"""Independent native read, fixed-owner mode and missing credit result checks."""
from __future__ import annotations
import argparse,json,math,statistics,struct,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_read_credit_localization_v671 import TRACKED,KNOWN_EXPECTED,REFUSAL_IDS,extra_cases
from tools.probes.native_content_role_contrast_v670 import inventory
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_source_state_admission import eventful_keys,source_state_admission
from tools.probes.deep_research.native_eos_cone import cone_project
from dataclasses import asdict


def need(ok,msg):
    if not ok:raise ValueError(msg)


def f32(x):return struct.unpack('f',struct.pack('f',x))[0]


def capture(path,m):
    a=m['archive'];X,Y=load_teacher_features(path.parent/a['file'],a,m['receipts'],expected_anchor_sha256=m['pins']['weights']['projector'],expected_archive_sha256=a['sha256'])
    K=eventful_keys(m['receipts']);need(K==tuple(map(tuple,m['keys'])) and tuple(k[2] for k in K)==Y and m['pin_before_after_each'],'bad actual source archive')
    return X,Y,K


def med(values):return statistics.median(values) if values else None


def verify(path):
    d=json.loads(path.read_text());study=d['study'];cells=study['cells'];facts,alt,base_cases,lessons=inventory();extra=extra_cases();full={**base_cases,**extra}
    need(d['status']=='complete' and d['root_restored'] and not d['heldout_used'] and not d['release_permitted'] and not study['release_permitted'] and d['vocab_count']==50257,'incomplete or unsafe study')
    need(set(cells)=={'pre__phase','contrast_cone__phase','contrast_cone__consistent','contrast_cone_cap3__phase'} and set(d['arms'])=={'contrast_cone','contrast_cone_cap3'},'unexpected cell set')
    need(tuple(study['tracked_ids'])==TRACKED and {int(k):tuple(v) for k,v in study['known_expected'].items()}==KNOWN_EXPECTED and tuple(study['refusal_ids'])==REFUSAL_IDS,'tracked inventory mismatch')
    need(d['lessons']==json.loads(json.dumps(lessons)) and {x['key']:x['source_record_sha256'] for x in d['source_inventory']}=={k:f.digest() for k,f in facts},'source/lesson inventory drift')
    pre=d['capture']['pre'];X,Y,K=capture(path,pre);need(d['pre_positive']==d['declared_source_positions']==len(Y)==9 and pre['pins']==d['root_pin'],'unqualified source root')
    fixed=[x if y==50256 else -x for x,y in zip(X,Y,strict=True)];summary=dict(seed=d['seed'],root_restored=True,training={},cells={},fixed_owner_mode={});t=lambda x:torch.tensor(x,dtype=torch.float64)
    observed_event_keys={}
    for key,cap in (('contrast_cone',1),('contrast_cone_cap3',3)):
        a=d['arms'][key];m=d['capture'][key];_,_,J=capture(path,m)
        gate=source_state_admission(K,t(pre['content']),t(pre['role']),J,t(m['content']),t(m['role']),eos_token=50256)
        need(a['recovery_cap']==cap and a['root_restored'] and a['pins']['source']==d['root_pin']['source'] and m['pins']==a['pins'] and json.loads(json.dumps(gate))==a['source_gate'],'arm state/source gate mismatch')
        token_credit=[(i,r) for i,pair in enumerate(a['pair_receipts']) for r in pair['token_credit_receipts']];need(len(a['pair_receipts'])==6 and len(token_credit)==len(a['local_receipts'])==21,'actual declared teacher position count')
        seen=[];events={};missing=[];violations=0;worst=0.;stops=0;total_delta=0.;observed_ticks=0
        for (i,c),r in zip(token_credit,a['local_receipts'],strict=True):
            target=c['target_token_id'];pos=c['target_position'];need(target==r['target'] and c['mesh_event_available']==r['native_updated'] and c['loss_status']==r['native_status'] and r['calls']==int(r['native_updated']),'native physical credit disagreement')
            need(bool(r['ticks']) and len(r['ticks'])==len(set(r['ticks'])),'missing observed physical credit ticks');observed_ticks+=len(r['ticks']);events[(i,pos,target)]=r['native_updated']
            if not r['native_updated']:missing.append(dict(pair=i,position=pos,target=target,physical_ticks=r['ticks']));need(r['local'] is None,'eventless projected write');continue
            v=r['local'];x=torch.tensor(v['feature'],dtype=X.dtype);p=torch.tensor(v['proposed_eos_delta'],dtype=X.dtype);w=torch.tensor(v['applied_eos_delta'],dtype=X.dtype)
            need(data_sha256(x)==v['feature_sha256'] and v['target']==target,'actual teacher feature/role mismatch');signed=x if target==50256 else -x;normals=torch.stack(fixed+seen+[signed]);q,cert=cone_project(p,normals)
            need(v['normals']==len(normals) and all(cert[k]==v['cone'][k] for k in cert),'cone recompute mismatch')
            n=normals.double()/normals.double().norm(dim=1,keepdim=True);low=float((n@w.double()).min());wn=float(w.double().norm());need(abs(low-v['constraint_min_normalized'])<1e-10 and abs(wn-v['actual_eos_norm'])<1e-10 and low>=-2e-7 and wn<=float(p.double().norm())+2e-7,'rounded cone breach')
            seen.append(signed);violations+=low< -2e-7;worst=min(worst,low);stops+=target==50256 and wn>1e-8;total_delta+=wn
        need(sum(events.values())==a['actual_updates'],'actual credit count');observed_event_keys[key]=events
        summary['training'][key]=dict(cap=cap,ticks=a['replay_ticks'],observed_credit_frame_ticks=observed_ticks,actual_updates=a['actual_updates'],missing=missing,native_recovery_fields=a['native_recovery_fields'],source_gate=dict(admitted=gate['admitted'],protected=gate['protected'],lost=gate['lost']),signed_violations=violations,worst_normalized_eos_delta=worst,nonzero_stop_writes=stops,sum_eos_delta_norm=total_delta)
    a,b=observed_event_keys.values();need(set(a)==set(b),'teacher identity mismatch');summary['training_transition']=dict(recovered=[list(k) for k in a if not a[k] and b[k]],lost=[list(k) for k in a if a[k] and not b[k]],unchanged_eventful=sum(a[k] and b[k] for k in a),unchanged_eventless=sum(not a[k] and not b[k] for k in a))
    all_first={}
    for name,cell in cells.items():
        label,mode=name.split('__');expected=base_cases if label=='pre' else full
        pin=d['root_pin'] if label=='pre' else d['arms'][label]['pins'];need(cell['pins']==pin and cell['exact_owner_restored'] and not cell['heldout_used_for_choice'] and cell['query_mode']==mode,'frozen evaluation owner/mode mismatch')
        need(cell['declared_cases']==json.loads(json.dumps({g:[asdict(c) for c in r] for g,r in expected.items()})),'case drift')
        groups={};all_first[name]={}
        for g,items in expected.items():
            r=cell['reports'][g];rows=r['rows'];reads=cell['reads'][g];need(len(rows)==len(reads)==len(items)==r['case_count'],'case counts')
            records=[];firsts=[];ticks=0;correct=immediate=0;ni=ns=ne=0;first_margin=[];first_vs_i=[];second_margin=[];second_rank=[];second_content=[];max_error=0.
            for row,obs,case in zip(rows,reads,items,strict=True):
                need(row['case_id']==case.case_id and row['native_surface_verified'] and len(obs)==row['decision_count']==len(row['raw_decisions']) and obs,'native receipt mismatch')
                selected=[]
                for x,y in zip(obs,row['raw_decisions'],strict=True):
                    raw=y['raw_eos'];p=x['parts'];scores=x['tracked'];need(x['prefix']==selected and x['position']==y['position'] and x['eventful']==y['eventful']==raw['available'] and x['physical_tick_ids']==y['physical_observation']['frame_ticks'],'raw physical read mismatch')
                    need(data_sha256(torch.tensor(x['feature'],dtype=X.dtype))==x['feature_sha256'] and data_sha256(torch.tensor(x['query'],dtype=X.dtype))==x['query_sha256'] and len(x['score_sha256'])==64,'feature/query identity mismatch')
                    need(set(scores)==set(map(str,TRACKED)) and p['eos']==scores['50256']['score'] and f32(p['eos']-p['rival'])==p['margin'],'score part mismatch')
                    for v in scores.values():need(1<=v['rank']<=50257 and all(math.isfinite(v[k]) for k in ('score','versus_eos','best_other_content_score','versus_content')) and f32(v['score']-p['eos'])==v['versus_eos'] and f32(v['score']-v['best_other_content_score'])==v['versus_content'],'tracked margin mismatch')
                    if x['eventful']:need(p['margin']==raw['eos_margin'] and p['winner']==raw['winner_token_id'] and scores['50256']['rank']==raw['eos_rank'],'actual scored read mismatch');max_error=max(max_error,x['reconstruct_max_abs'])
                    if y['selected'] is not None:selected.append(y['selected'])
                need(selected==row['decision_ids'],'selected native history mismatch');eos=row['finish_reason']=='learned_eos';content=bool(row['observed_output'].strip()) and row['observed_output'].strip() in {v.strip() for v in case.accepted};ok=content and eos and not row['eventless_decisions'];imm=eos and len(selected)==1
                need(ok==row['completed_correct'] and imm==row['immediate_eos'],'behavior score mismatch');ticks+=row['physical_ticks'];correct+=ok;immediate+=imm
                f=obs[0];firsts.append(f);n=int(case.case_id.split('-')[-1]);target=KNOWN_EXPECTED[n][0] if g in ('K','B','R','S') else REFUSAL_IDS[0];s=f['tracked'][str(target)]['score'];fi=f['tracked']['314']['score']
                if f['eventful']:first_margin.append(f['tracked'][str(target)]['versus_eos']);first_vs_i.append(f32(s-fi))
                chosen_I=bool(f['eventful'] and row['raw_decisions'][0]['selected']==314);ni+=chosen_I;b=obs[1] if chosen_I and len(obs)>1 and obs[1]['prefix']==[314] else None
                if b is not None and b['eventful']:
                    ns+=1;ne+=row['raw_decisions'][1]['selected']==50256;second_margin.append(b['tracked']['836']['versus_eos']);second_rank.append(b['tracked']['836']['rank']);second_content.append(b['tracked']['836']['versus_content'])
                records.append(dict(case=case.case_id,output=row['observed_output'],first_target=target,first_eventful=f['eventful'],first_selected=row['raw_decisions'][0]['selected'],first_target_rank=f['tracked'][str(target)]['rank'] if f['eventful'] else None,first_target_vs_eos=f['tracked'][str(target)]['versus_eos'] if f['eventful'] else None,first_target_vs_I=f32(s-fi) if f['eventful'] else None,second_after_I=None if b is None or not b['eventful'] else dict(selected=row['raw_decisions'][1]['selected'],continuation_rank=b['tracked']['836']['rank'],continuation_vs_eos=b['tracked']['836']['versus_eos'],continuation_vs_content=b['tracked']['836']['versus_content'])))
            need(correct==r['completed_correct'] and immediate==r['immediate_eos'] and ticks==r['physical_ticks'],'group totals mismatch')
            groups[g]=dict(correct=correct,immediate=immediate,ticks=ticks,first_eventful=sum(z['eventful'] for z in firsts),distinct_first_query_hashes=len({z['query_sha256'] for z in firsts}),distinct_first_feature_hashes=len({z['feature_sha256'] for z in firsts}),median_first_target_vs_eos=med(first_margin),median_first_target_vs_I=med(first_vs_i),first_I=ni,eventful_second_after_I=ns,second_EOS_after_I=ne,median_continuation_rank=med(second_rank),median_continuation_vs_eos=med(second_margin),median_continuation_vs_content=med(second_content),max_reconstruct_error=max_error,records=records)
            all_first[name][g]=firsts
        summary['cells'][name]=groups
        from tools.probes.deep_research.native_balanced_margin import exact_collision_ceiling
        role_geometry={}
        for left,right in (('B','T'),('R','U'),('S','V')):
            if left not in groups or right not in groups:continue
            left_rows=all_first[name][left];right_rows=all_first[name][right];pair_dist=[];qdist=[];fc=qc=0
            for u in left_rows:
                for v in right_rows:
                    if not (u['eventful'] and v['eventful']):continue
                    pair_dist.append(float((torch.tensor(u['feature'],dtype=torch.float64)-torch.tensor(v['feature'],dtype=torch.float64)).norm()));qdist.append(float((torch.tensor(u['query'],dtype=torch.float64)-torch.tensor(v['query'],dtype=torch.float64)).norm()));fc+=u['feature_sha256']==v['feature_sha256'];qc+=u['query_sha256']==v['query_sha256']
            Xr=[];Yr=[]
            for g in (left,right):
                for v,r in zip(all_first[name][g],groups[g]['records'],strict=True):
                    if v['eventful']:Xr.append(torch.tensor(v['feature'],dtype=X.dtype));Yr.append(r['first_target'])
            role_geometry[left+'_'+right]=dict(eventful_cross_pairs=len(pair_dist),identical_query_pairs=qc,identical_feature_pairs=fc,min_query_distance=min(qdist) if qdist else None,min_feature_distance=min(pair_dist) if pair_dist else None,median_feature_distance=med(pair_dist),first_token_collision_ceiling=exact_collision_ceiling(torch.stack(Xr),tuple(Yr)) if Xr else None)
        summary.setdefault('fixed_owner_role_geometry',{})[name]=role_geometry
    pa,co=all_first['contrast_cone__phase'],all_first['contrast_cone__consistent']
    for g in full:
        summary['fixed_owner_mode'][g]=dict(cases=len(pa[g]),query_changed=sum(a['query_sha256']!=b['query_sha256'] for a,b in zip(pa[g],co[g],strict=True)),feature_changed=sum(a['feature_sha256']!=b['feature_sha256'] for a,b in zip(pa[g],co[g],strict=True)),first_winner_changed=sum(a['parts']['winner']!=b['parts']['winner'] for a,b in zip(pa[g],co[g],strict=True)))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();s=json.dumps(verify(a.path),indent=2)+'\n'
    if a.out:a.out.write_text(s)
    else:print(s,end='')
