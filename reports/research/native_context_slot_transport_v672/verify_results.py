#!/usr/bin/env python3
"""Independent input-only landmark and native off/on/off result checks."""
from __future__ import annotations
import argparse,hashlib,json,math,statistics,struct,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
from tools.probes.native_context_slot_transport_v672 import CAL_IDS,CAL_FORMS,CONTROLS
from tools.probes.native_content_role_contrast_v670 import inventory,KNOWN
from tools.probes.native_read_credit_localization_v671 import TRACKED,KNOWN_EXPECTED,REFUSAL_IDS,extra_cases
from tools.probes.deep_research.native_context_slot_transport import fit_context_slot,locate,signature
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_source_state_admission import eventful_keys,source_state_admission
from tools.probes.deep_research.native_balanced_margin import exact_collision_ceiling
from tools.probes.native_full_vocab_retention import LOCAL_ASSET_SHA
from dataclasses import asdict


def need(ok,msg):
    if not ok:raise ValueError(msg)


def f32(x):return struct.unpack('f',struct.pack('f',x))[0]


def decoder(vocab):
    need(hashlib.sha256(vocab.read_bytes()).hexdigest()==LOCAL_ASSET_SHA['vocab.json'],'wrong public BPE vocabulary')
    raw={v:k for k,v in json.loads(vocab.read_text()).items()}
    def decode(t):
        b=bytearray()
        for c in raw[t]:
            if c in _GPT2_BYTE_DECODER:b.append(_GPT2_BYTE_DECODER[c])
            else:b.extend(c.encode())
        return b.decode('utf-8',errors='replace')
    return decode


def source(path,m):
    a=m['archive'];X,Y=load_teacher_features(path.parent/a['file'],a,m['receipts'],expected_anchor_sha256=m['pins']['weights']['projector'],expected_archive_sha256=a['sha256']);K=eventful_keys(m['receipts'])
    need(K==tuple(map(tuple,m['keys'])) and tuple(k[2] for k in K)==Y and m['pin_before_after_each'],'bad source receipt')
    return X,Y,K


def verify(path,vocab):
    d=json.loads(path.read_text());s=d['transport_study'];cells=s['cells'];facts,alt,base,lessons=inventory();groups={**base,**extra_cases()};cal=s['calibration'];decode=decoder(vocab)
    need(d['status']=='complete' and d['root_restored'] and not d['heldout_used'] and not s['release_permitted'] and not d['release_permitted'] and d['vocab_count']==50257,'incomplete or unsafe experiment')
    need(set(cells)=={k+'__'+a for k in ('pre','contrast_cone') for a in ('off','on','off_repeat')},'incomplete causal matrix')
    need(tuple(cal['calibration_forms'])==CAL_FORMS and tuple(cal['calibration_ids'])==CAL_IDS and cal['training_inputs_only'] and not cal['answers_used'],'calibration precondition')
    model=fit_context_slot(cal['calibration_token_rows'],decode,cal['model']['reference_slot']);need(json.loads(json.dumps(asdict(model)))==cal['model'],'refit learned anchors mismatch')
    for r,(k,p) in zip(cal['control_results'],CONTROLS,strict=True):
        j,status,n=locate(r['ids'],model,decode);need(r['key']==k and r['prompt']==p and (j,status,n)==(r['position'],r['status'],r['matches']) and r['selected_text']==(decode(r['ids'][j]) if j is not None else None),'input-only control mismatch')
    need(d['lessons']==json.loads(json.dumps(lessons)) and {r['key']:r['source_record_sha256'] for r in d['source_inventory']}=={k:f.digest() for k,f in facts},'training/source drift')
    pre=d['capture']['pre'];X,Y,K=source(path,pre);need(d['pre_positive']==d['declared_source_positions']==len(Y)==9 and pre['pins']==d['root_pin'],'source root unqualified')
    post=d['capture']['contrast_cone'];_,_,J=source(path,post);arm=d['arms']['contrast_cone'];t=lambda x:torch.tensor(x,dtype=torch.float64)
    gate=source_state_admission(K,t(pre['content']),t(pre['role']),J,t(post['content']),t(post['role']),eos_token=50256)
    need(json.loads(json.dumps(gate))==arm['source_gate'] and arm['root_restored'] and post['pins']==arm['pins'] and arm['pins']['source']==d['root_pin']['source'],'actual source gate mismatch')
    result=dict(seed=d['seed'],model=cal['model'],controls=cal['control_results'],root_restored=True,training=dict(ticks=arm['replay_ticks'],actual_updates=arm['actual_updates'],source_retained=gate['protected']-gate['lost'],source_protected=gate['protected']),cells={},paired={})
    for label in ('pre','contrast_cone'):
        pin=d['root_pin'] if label=='pre' else arm['pins'];matched={};geometry={}
        for mode in ('off','on','off_repeat'):
            name=label+'__'+mode;c=cells[name];case_groups=groups if mode!='off_repeat' else {g:groups[g] for g in ('K','R','U')};needed=[v.prompt for seq in case_groups.values() for v in seq];tr=c['transport'];need([v['prompt'] for v in tr]==needed and c['pins']==pin and c['exact_owner_restored'] and not c['heldout_used_for_choice'] and c['transport_enabled']==(mode=='on'),'frozen owner or trace inventory mismatch')
            for r in tr:
                j,status,n=locate(r['prompt_ids'],model,decode);mapped=model.reference_slot+r['stock_shift'];changed=mode=='on' and j is not None and j!=mapped
                need((j,status,n)==(r['resolved_position'],r['status'],r['match_count']) and r['stock_position']==mapped and r['stock_token']==(r['prompt_ids'][mapped] if 0<=mapped<len(r['prompt_ids']) else None) and r['actual_token']==(r['prompt_ids'][j] if j is not None else None) and r['sensory_ids']==r['prompt_ids'] and r['changed']==changed,'context transport trace disagreement')
                need(changed==(r['actual_residual_sha256']!=r['stock_residual_sha256']),'residual transport mismatch')
            results={};first={};at=0
            for g,items in case_groups.items():
                reports=c['reports'][g];rrows=reports['rows'];reads=c['reads'][g];need(len(rrows)==len(reads)==len(items)==reports['case_count'],'case count');first[g]=[];records=[];ngood=imm=ticks=0;changes=0
                for row,obs,case in zip(rrows,reads,items,strict=True):
                    trace=tr[at];at+=1;changes+=trace['changed'];need(row['case_id']==case.case_id and row['native_surface_verified'] and len(obs)==row['decision_count']==len(row['raw_decisions']) and obs,'actual native receipt')
                    selected=[]
                    for x,y in zip(obs,row['raw_decisions'],strict=True):
                        raw=y['raw_eos'];p=x['parts'];scores=x['tracked'];need(x['prefix']==selected and x['position']==y['position'] and x['eventful']==y['eventful']==raw['available'] and x['physical_tick_ids']==y['physical_observation']['frame_ticks'],'actual native physical receipt mismatch')
                        need(data_sha256(torch.tensor(x['query'],dtype=X.dtype))==x['query_sha256'] and data_sha256(torch.tensor(x['feature'],dtype=X.dtype))==x['feature_sha256'] and set(scores)==set(map(str,TRACKED)),'actual feature or score inventory')
                        if x['eventful']:need(p['margin']==raw['eos_margin'] and p['winner']==raw['winner_token_id'] and scores['50256']['rank']==raw['eos_rank'] and f32(p['eos']-p['rival'])==p['margin'],'raw native score mismatch')
                        if y['selected'] is not None:selected.append(y['selected'])
                    need(selected==row['decision_ids'],'native decision history');eos=row['finish_reason']=='learned_eos';correct=bool(row['observed_output'].strip()) and row['observed_output'].strip() in {v.strip() for v in case.accepted} and eos and not row['eventless_decisions'];early=eos and len(selected)==1;need(correct==row['completed_correct'] and early==row['immediate_eos'],'native scoring')
                    n=int(case.case_id.split('-')[-1]);target=KNOWN_EXPECTED[n][0] if g in ('K','B','R','S') else REFUSAL_IDS[0];f=obs[0];first[g].append((f,target));ngood+=correct;imm+=early;ticks+=row['physical_ticks'];records.append(dict(case=case.case_id,output=row['observed_output'],correct=correct,immediate=early,first_target=target,first_winner=f['parts']['winner'],first_target_rank=f['tracked'][str(target)]['rank'] if f['eventful'] else None,first_target_vs_eos=f['tracked'][str(target)]['versus_eos'] if f['eventful'] else None,stock_token=trace['stock_token'],resolved_token=trace['actual_token'],transported=trace['changed']))
                need(ngood==reports['completed_correct'] and imm==reports['immediate_eos'] and ticks==reports['physical_ticks'],'native group total mismatch')
                results[g]=dict(correct=ngood,immediate=imm,ticks=ticks,changed=changes,distinct_first_query=len({x['query_sha256'] for x,_ in first[g]}),distinct_first_feature=len({x['feature_sha256'] for x,_ in first[g]}),records=records)
            result['cells'][name]=results;matched[mode]=first
            if mode=='off_repeat':
                prev=cells[label+'__off'];need(c['off_repeat_exact'] and all(c['reads'][g]==prev['reads'][g] and c['reports'][g]['rows']==prev['reports'][g]['rows'] for g in case_groups),'off repeat parity')
            else:
                geom={}
                for g,h in (('B','T'),('R','U'),('S','V')):
                    pairs=[(u,v) for u,_ in first[g] for v,_ in first[h] if u['eventful'] and v['eventful']];q=sum(u['query_sha256']==v['query_sha256'] for u,v in pairs);f=sum(u['feature_sha256']==v['feature_sha256'] for u,v in pairs)
                    valid=[(v,target) for v,target in first[g]+first[h] if v['eventful']];geom[g+'_'+h]=dict(cross_pairs=len(pairs),query_collisions=q,feature_collisions=f,first_ceiling=exact_collision_ceiling(torch.tensor([v['feature'] for v,tgt in valid],dtype=X.dtype),tuple(tgt for v,tgt in valid)) if valid else None)
                geometry[mode]=geom
        prev=cells[label+'__off'];cur=cells[label+'__on'];same={}
        for g in groups:
            a,b=matched['off'][g],matched['on'][g]
            same[g]=dict(queries_exact=sum(u['query_sha256']==v['query_sha256'] for (u,_),(v,_) in zip(a,b,strict=True)),features_exact=sum(u['feature_sha256']==v['feature_sha256'] for (u,_),(v,_) in zip(a,b,strict=True)),raw_rows_exact=sum(u==v for u,v in zip(prev['reports'][g]['rows'],cur['reports'][g]['rows'],strict=True)))
        receipt_pairs=list(zip(prev['transport'],cur['transport'],strict=True));native_exact=sum(u['native_pole_sha256']==v['native_pole_sha256'] for u,v in receipt_pairs);shift_exact=sum(u['stock_shift']==v['stock_shift'] for u,v in receipt_pairs);ordered_changed=sum(u['ordered_input_sha256']!=v['ordered_input_sha256'] for u,v in receipt_pairs)
        need(native_exact==shift_exact==len(receipt_pairs) and ordered_changed==sum(v['changed'] for _,v in receipt_pairs),'native pole/shift or residual-only isolation failed')
        result['paired'][label]=dict(geometry=geometry,parity=same,native_pole_exact=native_exact,stock_shift_exact=shift_exact,ordered_input_changed=ordered_changed)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--out',type=Path);a=p.parse_args();s=json.dumps(verify(a.path,a.vocab),indent=2)+'\n'
    if a.out:a.out.write_text(s)
    else:print(s,end='')
