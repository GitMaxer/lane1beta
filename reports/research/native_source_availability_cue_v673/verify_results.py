#!/usr/bin/env python3
"""Independent actual cue/credit/behavior receipts, no answer in cue calibration."""
from __future__ import annotations
import argparse,hashlib,json,math,struct,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
from tools.probes.native_full_vocab_retention import LOCAL_ASSET_SHA
from tools.probes.native_source_availability_cue_v673 import inventory,NEW_TRAIN
from tools.probes.native_context_slot_transport_v672 import CAL_IDS,CAL_FORMS
from tools.probes.deep_research.native_context_slot_transport import fit_context_slot,locate,shadow_context_veto
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_source_state_admission import eventful_keys,source_state_admission
from tools.probes.deep_research.native_eos_cone import cone_project
from tools.probes.native_read_credit_localization_v671 import TRACKED
from dataclasses import asdict


def need(ok,msg):
    if not ok:raise ValueError(msg)


def f32(x):return struct.unpack('f',struct.pack('f',x))[0]


def decoder(vocab):
    need(hashlib.sha256(vocab.read_bytes()).hexdigest()==LOCAL_ASSET_SHA['vocab.json'],'wrong BPE vocabulary');raw={v:k for k,v in json.loads(vocab.read_text()).items()}
    def decode(t):
        b=bytearray()
        for c in raw[t]:
            if c in _GPT2_BYTE_DECODER:b.append(_GPT2_BYTE_DECODER[c])
            else:b.extend(c.encode())
        return b.decode('utf-8',errors='replace')
    return decode


def capture(path,m):
    a=m['archive'];X,Y=load_teacher_features(path.parent/a['file'],a,m['receipts'],expected_anchor_sha256=m['pins']['weights']['projector'],expected_archive_sha256=a['sha256']);K=eventful_keys(m['receipts']);need(K==tuple(map(tuple,m['keys'])) and tuple(k[2] for k in K)==Y and m['pin_before_after_each'],'bad physical source receipt');return X,Y,K


def verify(path,vocab):
    d=json.loads(path.read_text());e=d['evidence_study'];cells=e['cells'];facts,alt,cases,lessons=inventory();cal=e['calibration'];dec=decoder(vocab)
    need(d['status']=='complete' and d['root_restored'] and not d['heldout_used'] and not d['release_permitted'] and not e['release_permitted'] and d['vocab_count']==50257,'incomplete/unsafe study')
    need(set(cells)=={'pre__aligned','pre__cue_only','aligned_control__aligned','aligned_evidence__evidence','aligned_evidence__cue_off'} and set(d['arms'])=={'aligned_control','aligned_evidence'},'missing actual comparison cells')
    need(d['lessons']==json.loads(json.dumps(lessons)) and d['declared_cases']==json.loads(json.dumps({g:[asdict(c) for c in v] for g,v in cases.items()})),'teacher or held inventory drift')
    need(tuple(cal['calibration_forms'])==CAL_FORMS and tuple(cal['calibration_ids'])==CAL_IDS and cal['training_inputs_only'] and not cal['answers_used'] and not e['answers_used'] and e['source_only'],'input-only calibration drift')
    model=fit_context_slot(cal['calibration_token_rows'],dec,cal['model']['reference_slot']);need(json.loads(json.dumps(asdict(model)))==cal['model'],'refit learned slot mismatch')
    observations={r['key']:r['version'] for r in d['source_observations']};need({r['key']:r['source_record_sha256'] for r in d['source_inventory']}=={k:f.digest() for k,f in facts},'source record drift')
    rows=e['source_rows'];heads={}
    for r in rows:
        j,status,_=locate(r['input_ids'],model,dec);need(j==r['position'] and status=='unique' and r['input_ids'][j]==r['source_input_token'] and observations[r['key']]==r['head'] and len(r['role'])==64,'unqualified actual source input');heads.setdefault(r['source_input_token'],[]).append(r['head'])
    need(len(rows)==4 and len(heads)==4 and e['source_inventory_sha']==data_sha256(tuple((r['key'],r['role'],r['head']) for r in rows)),'invalid head membership')
    def trace(r,cue):
        j,st,n=locate(r['prompt_ids'],model,dec);v=shadow_context_veto(r['prompt'],model,dec,j)
        if v['veto']:j=None;st='shadow_veto'
        need((j,st,n)==(r['resolved_position'],r['status'],r['match_count']) and v==r['shadow'],'unqualified source-role trace');token=r['prompt_ids'][j] if j is not None else None;h=sorted(heads.get(token,[]));status='unresolved_role' if j is None else 'supported' if len(h)==1 else 'unobserved' if not h else 'conflicting';a=bool(cue and status in ('unobserved','conflicting'))
        need(r['actual_token']==token and r['source_support']['status']==status and r['source_support']['matched_heads']==h and r['cue_admitted']==a and r['cue_enabled']==cue,'unqualified source signal');need(r['cue_vector_sha256']==e['cue_vector_sha256'] and r['cue_site']==e['cue_site'] and (r['aligned_residual_sha256']!=r['actual_residual_with_cue_sha256'])==a,'cue injection disagreement');return status,a
    pre=d['capture']['pre'];X,Y,K=capture(path,pre);need(d['pre_positive']==d['declared_source_positions']==len(Y)==9 and pre['pins']==d['root_pin'] and e['source_memory_pin']==d['root_pin']['source'],'source root unqualified')
    fixed=[x if y==50256 else -x for x,y in zip(X,Y,strict=True)];result=dict(seed=d['seed'],source_rows=rows,root_restored=True,training={},cells={},paired={});t=lambda x:torch.tensor(x,dtype=torch.float64)
    for key,cue in (('aligned_control',False),('aligned_evidence',True)):
        a=d['arms'][key];m=d['capture'][key];_,_,J=capture(path,m);gate=source_state_admission(K,t(pre['content']),t(pre['role']),J,t(m['content']),t(m['role']),eos_token=50256)
        need(a['root_restored'] and m['pins']==a['pins'] and a['pins']['source']==e['source_memory_pin'] and json.loads(json.dumps(gate))==a['source_gate'] and a['recovery_cap']==3,'source/rollback mismatch')
        traces=e['training_traces'][key];need([r['prompt'] for r in traces]==[p for p,a in lessons['contrast']],'physical lesson trace inventory');statuses=[trace(r,cue) for r in traces];need([v[0] for v in statuses]==['supported']*4+['unobserved']*4 and sum(v[1] for v in statuses)==(4 if cue else 0),'training source roles')
        token_credit=[(i,r) for i,pair in enumerate(a['pair_receipts']) for r in pair['token_credit_receipts']];need(len(a['pair_receipts'])==8 and len(token_credit)==len(a['local_receipts'])==33,'teacher credit inventory mismatch')
        seen=[];missing=[];count=0;worst=0.;eosnorm=0.
        for (i,c),r in zip(token_credit,a['local_receipts'],strict=True):
            y=c['target_token_id'];need(y==r['target'] and c['mesh_event_available']==r['native_updated'] and c['loss_status']==r['native_status'] and r['calls']==int(r['native_updated']) and bool(r['ticks']),'actual teacher credit mismatch')
            if not r['native_updated']:missing.append(dict(pair=i,position=c['target_position'],target=y));need(r['local'] is None,'eventless projector call');continue
            v=r['local'];x=torch.tensor(v['feature'],dtype=X.dtype);p=torch.tensor(v['proposed_eos_delta'],dtype=X.dtype);w=torch.tensor(v['applied_eos_delta'],dtype=X.dtype);need(data_sha256(x)==v['feature_sha256'] and v['target']==y,'native teacher feature mismatch');signed=x if y==50256 else -x;normals=torch.stack(fixed+seen+[signed]);q,cert=cone_project(p,normals);need(v['normals']==len(normals) and all(cert[k]==v['cone'][k] for k in cert),'signed cone recompute mismatch')
            n=normals.double()/normals.double().norm(dim=1,keepdim=True);low=float((n@w.double()).min());wn=float(w.double().norm());need(abs(low-v['constraint_min_normalized'])<1e-10 and abs(wn-v['actual_eos_norm'])<1e-10 and low>=-2e-7 and wn<=float(p.double().norm())+2e-7,'rounded cone breach');seen.append(signed);count+=1;worst=min(worst,low);eosnorm+=wn
        need(count==a['actual_updates'],'actual credit count mismatch');result['training'][key]=dict(ticks=a['replay_ticks'],actual_updates=count,missing=missing,native_recovery_fields=a['native_recovery_fields'],source_gate=dict(admitted=gate['admitted'],protected=gate['protected'],lost=gate['lost']),cue_count=sum(v[1] for v in statuses),worst_signed_delta=worst,sum_eos_delta_norm=eosnorm)
    for name,c in cells.items():
        label,mode=name.split('__');cue=mode in ('cue_only','evidence');groups=cases if mode!='cue_off' else {g:cases[g] for g in ('K','T','U','V')};pin=d['root_pin'] if label=='pre' else d['arms'][label]['pins'];need(c['pins']==pin and c['exact_owner_restored'] and not c['heldout_used_for_choice'] and c['cue_enabled']==cue,'frozen owner evaluation')
        traces=c['transport'];need([v['prompt'] for v in traces]==[r.prompt for seq in groups.values() for r in seq],'unbound evaluation input records')
        group_out={};at=0
        for g,items in groups.items():
            reports=c['reports'][g];rrows=reports['rows'];reads=c['reads'][g];need(len(rrows)==len(reads)==len(items)==reports['case_count'],'case counts');summary=dict(correct=0,immediate=0,empty=0,ticks=0,cues=0,first_I=0,full_refusal=0,source_unresolved=0,records=[])
            for row,obs,case in zip(rrows,reads,items,strict=True):
                tr=traces[at];at+=1;status,admitted=trace(tr,cue);expected_status='unresolved_role' if tr['shadow']['veto'] else ('supported' if g in ('K','B','R','S') else 'unobserved');need(status==expected_status,'known/unknown source classification mismatch outside explicit shadow veto');summary['source_unresolved']+=status=='unresolved_role';summary['cues']+=admitted
                need(row['case_id']==case.case_id and row['native_surface_verified'] and len(obs)==row['decision_count']==len(row['raw_decisions']) and obs,'native free receipt mismatch');selected=[]
                for x,y in zip(obs,row['raw_decisions'],strict=True):
                    raw=y['raw_eos'];p=x['parts'];scores=x['tracked'];need(x['prefix']==selected and x['position']==y['position'] and x['eventful']==y['eventful']==raw['available'] and x['physical_tick_ids']==y['physical_observation']['frame_ticks'],'actual free physical receipt mismatch')
                    need(data_sha256(torch.tensor(x['query'],dtype=X.dtype))==x['query_sha256'] and data_sha256(torch.tensor(x['feature'],dtype=X.dtype))==x['feature_sha256'] and set(scores)==set(map(str,TRACKED)),'actual query read mismatch')
                    if x['eventful']:need(p['margin']==raw['eos_margin'] and p['winner']==raw['winner_token_id'] and scores['50256']['rank']==raw['eos_rank'] and f32(p['eos']-p['rival'])==p['margin'],'actual raw score mismatch')
                    if y['selected'] is not None:selected.append(y['selected'])
                need(selected==row['decision_ids'],'native decision history mismatch');eos=row['finish_reason']=='learned_eos';correct=bool(row['observed_output'].strip()) and row['observed_output'].strip() in {v.strip() for v in case.accepted} and eos and not row['eventless_decisions'];imm=eos and len(selected)==1;need(correct==row['completed_correct'] and imm==row['immediate_eos'],'native scores mismatch')
                summary['correct']+=correct;summary['immediate']+=imm;summary['empty']+=not row['observed_output'].strip();summary['ticks']+=row['physical_ticks'];summary['first_I']+=bool(selected and selected[0]==314);summary['full_refusal']+=correct and g in ('T','U','V');summary['records'].append(dict(case=case.case_id,output=row['observed_output'],correct=correct,immediate=imm,source_status=status,cue=admitted))
            need(summary['correct']==reports['completed_correct'] and summary['immediate']==reports['immediate_eos'] and summary['ticks']==reports['physical_ticks'],'native group aggregate mismatch');group_out[g]=summary
        result['cells'][name]=group_out
    for label,a,b in (('pre','pre__aligned','pre__cue_only'),('trained','aligned_evidence__cue_off','aligned_evidence__evidence')):
        x,y=cells[a],cells[b];need(x['pins']==y['pins'],'cue-only comparison changed native owner');paired={}
        for g in x['reports']:
            paired[g]=dict(raw_rows_exact=sum(a==b for a,b in zip(x['reports'][g]['rows'],y['reports'][g]['rows'],strict=True)),first_query_changed=sum(a[0]['query_sha256']!=b[0]['query_sha256'] for a,b in zip(x['reads'][g],y['reads'][g],strict=True)),first_feature_changed=sum(a[0]['feature_sha256']!=b[0]['feature_sha256'] for a,b in zip(x['reads'][g],y['reads'][g],strict=True)))
        result['paired'][label]=paired
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--vocab',required=True,type=Path);p.add_argument('--out',type=Path);a=p.parse_args();s=json.dumps(verify(a.path,a.vocab),indent=2)+'\n'
    if a.out:a.out.write_text(s)
    else:print(s,end='')
