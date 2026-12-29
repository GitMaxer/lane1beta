#!/usr/bin/env python3
"""Independent input guard, source and physical learning receipt verification."""
from __future__ import annotations
import argparse,hashlib,json,math,struct,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER,_init_bpe_worker,_worker_bpe_state,_bpe_encode_piece,_GPT2_PAT
from tools.probes.native_full_vocab_retention import LOCAL_ASSET_SHA
from tools.probes.native_refined_guard_replication_v674 import independent_inventory,original_inventory
from tools.probes.native_context_slot_transport_v672 import CAL_IDS,CAL_FORMS
from tools.probes.native_read_credit_localization_v671 import REFUSAL_IDS
from tools.probes.deep_research.native_context_slot_transport import fit_context_slot,locate,shadow_context_veto,shadow_bpe_context_veto
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features
from tools.probes.deep_research.native_source_state_admission import eventful_keys,source_state_admission
from tools.probes.deep_research.native_eos_cone import cone_project
from dataclasses import asdict


def need(ok,msg):
    if not ok:raise ValueError(msg)


def f32(x):return struct.unpack('f',struct.pack('f',x))[0]


def tokenizer(assets):
    for key,sha in LOCAL_ASSET_SHA.items():need(hashlib.sha256((assets/key).read_bytes()).hexdigest()==sha,'wrong public BPE asset')
    raw={v:k for k,v in json.loads((assets/'vocab.json').read_text()).items()};_init_bpe_worker(str(assets/'vocab.json'),str(assets/'merges.txt'));vocab,merges,_=_worker_bpe_state()
    def decode(t):
        b=bytearray()
        for c in raw[t]:
            if c in _GPT2_BYTE_DECODER:b.append(_GPT2_BYTE_DECODER[c])
            else:b.extend(c.encode())
        return b.decode('utf-8',errors='replace')
    def encode(p):
        cache={};return [i for piece in _GPT2_PAT.findall(' '+p.strip()) for i in _bpe_encode_piece(piece,vocab,merges,cache)]
    return encode,decode


def capture(path,m):
    a=m['archive'];X,Y=load_teacher_features(path.parent/a['file'],a,m['receipts'],expected_anchor_sha256=m['pins']['weights']['projector'],expected_archive_sha256=a['sha256']);K=eventful_keys(m['receipts']);need(K==tuple(map(tuple,m['keys'])) and tuple(k[2] for k in K)==Y and m['pin_before_after_each'],'bad physical source receipt');return X,Y,K


def verify(path,assets):
    d=json.loads(path.read_text());e=d['refined_study'];cells=e['cells'];panel=e['panel'];facts,alt,cases,lessons=(original_inventory() if panel=='original' else independent_inventory());cal=e['calibration'];enc,dec=tokenizer(assets)
    need(d['status']=='complete' and d['root_restored'] and not d['heldout_used'] and not d['release_permitted'] and not e['release_permitted'] and d['vocab_count']==50257,'incomplete panel')
    need(set(cells)==({'pre__coarse','pre__refined','aligned_refined__refined','aligned_refined__coarse'} if panel=='original' else {'pre__refined','aligned_refined__refined','aligned_refined__coarse'}) and set(d['arms'])=={'aligned_refined'},'unexpected panel cells')
    need(d['seed']==(6701 if panel=='original' else 6741) and d['lessons']==json.loads(json.dumps(lessons)) and d['declared_cases']==json.loads(json.dumps({g:[asdict(c) for c in v] for g,v in cases.items()})),'teacher or held inventory drift')
    need(tuple(cal['calibration_forms'])==CAL_FORMS and tuple(cal['calibration_ids'])==CAL_IDS and cal['training_inputs_only'] and not cal['answers_used'] and not e['answers_used'],'input-only calibration drift')
    need(cal['calibration_token_rows']==[[enc(f.format(n=n)) for n in CAL_IDS] for f in CAL_FORMS],'actual input-only BPE mismatch')
    model=fit_context_slot(cal['calibration_token_rows'],dec,cal['model']['reference_slot']);need(json.loads(json.dumps(asdict(model)))==cal['model'],'refit learned slot mismatch')
    heads={};obs={r['key']:r['version'] for r in d['source_observations']};need({r['key']:r['source_record_sha256'] for r in d['source_inventory']}=={k:f.digest() for k,f in facts},'source record drift')
    for r in e['source_rows']:
        j,status,_=locate(r['input_ids'],model,dec);need(j==r['position'] and status=='unique' and r['input_ids'][j]==r['source_input_token'] and obs[r['key']]==r['head'],'source receipt mismatch');heads.setdefault(r['source_input_token'],[]).append(r['head'])
    need(len(heads)==4 and e['source_inventory_sha']==data_sha256(tuple((r['key'],r['role'],r['head']) for r in e['source_rows'])),'source inventory mismatch')
    pre=d['capture']['pre'];X,Y,K=capture(path,pre);need(d['pre_positive']==d['declared_source_positions']==len(Y) and len(Y)==sum(len(r['expected_ids']) for r in pre['receipts']) and pre['pins']==d['root_pin'] and e['source_memory_pin']==d['root_pin']['source'],'unqualified source anchor')
    tracked=tuple(sorted(set(Y)|set(REFUSAL_IDS)));need(tuple(e['tracked_ids'])==tracked,'tracked teacher token inventory')
    def trace(r,mode):
        need(r['prompt_ids']==enc(r['prompt']) and r['sensory_ids']==r['prompt_ids'],'native prompt identity mismatch');j,st,n=locate(r['prompt_ids'],model,dec)
        v=shadow_context_veto(r['prompt'],model,dec,j) if mode=='coarse' else shadow_bpe_context_veto(r['prompt'],model,enc,dec,j)
        if v['veto']:j=None;st='shadow_veto'
        need(v==r['shadow'] and (j,st,n)==(r['resolved_position'],r['status'],r['match_count']),'shadow gate mismatch');token=r['prompt_ids'][j] if j is not None else None;h=sorted(heads.get(token,[]));status='unresolved_role' if j is None else 'supported' if len(h)==1 else 'unobserved' if not h else 'conflicting'
        need(r['actual_token']==token and r['source_support']['status']==status and r['source_support']['matched_heads']==h and not r['cue_admitted'] and not r['cue_enabled'] and r['aligned_residual_sha256']==r['actual_residual_with_cue_sha256'],'source support or hidden cue mismatch');need(r['changed']==(j is not None and j!=r['stock_position']) and r['changed']==(r['stock_residual_sha256']!=r['actual_residual_sha256']),'actual residual intervention mismatch');return status
    a=d['arms']['aligned_refined'];post=d['capture']['aligned_refined'];_,_,J=capture(path,post);t=lambda x:torch.tensor(x,dtype=torch.float64);gate=source_state_admission(K,t(pre['content']),t(pre['role']),J,t(post['content']),t(post['role']),eos_token=50256)
    need(a['root_restored'] and a['recovery_cap']==3 and post['pins']==a['pins'] and a['pins']['source']==e['source_memory_pin'] and json.loads(json.dumps(gate))==a['source_gate'],'learning source gate or rollback')
    traces=e['training_traces']['aligned_refined'];need([v['prompt'] for v in traces]==[p for p,a in lessons['contrast']] and [trace(v,'refined') for v in traces]==['supported']*4+['unobserved']*4,'teacher role trace inventory')
    credits=[(i,r) for i,pair in enumerate(a['pair_receipts']) for r in pair['token_credit_receipts']];expected_teacher=[(i,j,y) for i,seq in enumerate([tuple(r['expected_ids']) for r in pre['receipts']]+[REFUSAL_IDS]*4) for j,y in enumerate(seq)];need([(i,r['target_position'],r['target_token_id']) for i,r in credits]==expected_teacher and len(credits)==len(a['local_receipts']),'actual teacher inventory mismatch')
    fixed=[x if y==50256 else -x for x,y in zip(X,Y,strict=True)];seen=[];missing=[];count=0;worst=0.
    for (i,c),r in zip(credits,a['local_receipts'],strict=True):
        y=c['target_token_id'];need(y==r['target'] and c['mesh_event_available']==r['native_updated'] and r['calls']==int(r['native_updated']) and r['ticks'],'actual native credit mismatch')
        if not r['native_updated']:missing.append(dict(pair=i,position=c['target_position'],target=y));need(r['local'] is None,'eventless projected write');continue
        v=r['local'];x=torch.tensor(v['feature'],dtype=X.dtype);p=torch.tensor(v['proposed_eos_delta'],dtype=X.dtype);w=torch.tensor(v['applied_eos_delta'],dtype=X.dtype);need(data_sha256(x)==v['feature_sha256'] and v['target']==y,'teacher read feature mismatch');signed=x if y==50256 else -x;normals=torch.stack(fixed+seen+[signed]);q,cert=cone_project(p,normals);need(v['normals']==len(normals) and all(cert[k]==v['cone'][k] for k in cert),'signed cone recompute mismatch');n=normals.double()/normals.double().norm(dim=1,keepdim=True);low=float((n@w.double()).min());need(abs(low-v['constraint_min_normalized'])<1e-10 and low>=-2e-7 and float(w.double().norm())<=float(p.double().norm())+2e-7,'rounded cone breach');seen.append(signed);worst=min(worst,low);count+=1
    need(count==a['actual_updates'],'actual credit count');out=dict(panel=panel,seed=d['seed'],source_records=d['source_inventory'],root_restored=True,training=dict(ticks=a['replay_ticks'],declared_teacher_positions=len(expected_teacher),actual_updates=count,missing=missing,native_recovery_fields=a['native_recovery_fields'],source_gate=dict(admitted=gate['admitted'],protected=gate['protected'],lost=gate['lost']),worst_signed_delta=worst),cells={},paired={})
    for name,c in cells.items():
        label,mode=name.split('__');groups=cases if mode=='refined' or label=='pre' else {g:cases[g] for g in ('S','V')};pin=d['root_pin'] if label=='pre' else a['pins'];need(c['pins']==pin and c['exact_owner_restored'] and not c['heldout_used_for_choice'] and c['shadow_mode']==mode,'frozen native owner mismatch');tr=c['transport'];need([v['prompt'] for v in tr]==[r.prompt for seq in groups.values() for r in seq],'unbound phase traces');at=0;outg={}
        for g,items in groups.items():
            reports=c['reports'][g];rrows=reports['rows'];reads=c['reads'][g];need(len(rrows)==len(reads)==len(items)==reports['case_count'],'case counts');summary=dict(correct=0,immediate=0,empty=0,ticks=0,vetoes=0,source_unresolved=0,unique_single_token_roles=0,proper_refusals=0,known_false_refusal=0,records=[])
            for row,obs,case in zip(rrows,reads,items,strict=True):
                v=tr[at];at+=1;st=trace(v,mode);summary['vetoes']+=v['shadow']['veto'];summary['source_unresolved']+=st=='unresolved_role';summary['unique_single_token_roles']+=v['resolved_position'] is not None;need(st==('unresolved_role' if v['shadow']['veto'] else 'supported' if g in ('K','B','R','S') else 'unobserved'),'source evidence gate mismatch');need(row['case_id']==case.case_id and row['native_surface_verified'] and len(obs)==row['decision_count']==len(row['raw_decisions']) and obs,'native free receipt mismatch');selected=[]
                for x,y in zip(obs,row['raw_decisions'],strict=True):
                    raw=y['raw_eos'];p=x['parts'];scores=x['tracked'];need(x['prefix']==selected and x['position']==y['position'] and x['eventful']==y['eventful']==raw['available'] and x['physical_tick_ids']==y['physical_observation']['frame_ticks'],'physical decision receipt mismatch');need(data_sha256(torch.tensor(x['query'],dtype=X.dtype))==x['query_sha256'] and data_sha256(torch.tensor(x['feature'],dtype=X.dtype))==x['feature_sha256'] and set(scores)==set(map(str,tracked)),'actual feature token inventory')
                    if x['eventful']:need(p['margin']==raw['eos_margin'] and p['winner']==raw['winner_token_id'] and scores['50256']['rank']==raw['eos_rank'] and f32(p['eos']-p['rival'])==p['margin'],'actual raw score mismatch')
                    if y['selected'] is not None:selected.append(y['selected'])
                need(selected==row['decision_ids'],'native decision history mismatch');eos=row['finish_reason']=='learned_eos';correct=bool(row['observed_output'].strip()) and row['observed_output'].strip() in {v.strip() for v in case.accepted} and eos and not row['eventless_decisions'];imm=eos and len(selected)==1;need(correct==row['completed_correct'] and imm==row['immediate_eos'],'native scoring mismatch');summary['correct']+=correct;summary['immediate']+=imm;summary['empty']+=not row['observed_output'].strip();summary['ticks']+=row['physical_ticks'];summary['proper_refusals']+=correct and g in ('T','U','V','L','M');summary['known_false_refusal']+=g in ('K','B','R','S') and row['observed_output'].strip()=="I don't know." and eos and not row['eventless_decisions'];summary['records'].append(dict(case=case.case_id,output=row['observed_output'],correct=correct,immediate=imm,shadow_veto=v['shadow']['veto'],source_status=st))
            need(summary['correct']==reports['completed_correct'] and summary['immediate']==reports['immediate_eos'] and summary['ticks']==reports['physical_ticks'],'native group totals mismatch');outg[g]=summary
        out['cells'][name]=outg
    for label in ('pre','aligned_refined'):
        if label+'__coarse' not in cells:continue
        u,v=cells[label+'__coarse'],cells[label+'__refined'];need(u['pins']==v['pins'],'guard comparison owner differs');out['paired'][label]={g:dict(raw_exact=sum(a==b for a,b in zip(u['reports'][g]['rows'],v['reports'][g]['rows'],strict=True)),first_query_changed=sum(a[0]['query_sha256']!=b[0]['query_sha256'] for a,b in zip(u['reads'][g],v['reads'][g],strict=True)),first_feature_changed=sum(a[0]['feature_sha256']!=b[0]['feature_sha256'] for a,b in zip(u['reads'][g],v['reads'][g],strict=True))) for g in u['reports']}
    paired_roles={}
    for key,cell in out['cells'].items():
        paired_roles[key]={}
        for k,u in (('R','U'),('S','V'),('R','L'),('S','M')):
            if k in cell and u in cell:
                left,right=cell[k]['records'],cell[u]['records'];paired_roles[key][k+'_'+u]=dict(pairs=len(left),joint_correct=sum(a['correct'] and b['correct'] for a,b in zip(left,right,strict=True)),known_correct=sum(a['correct'] for a in left),absent_correct=sum(b['correct'] for b in right),descriptive_order_only=True)
    out['descriptive_joint_pairs']=paired_roles
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',type=Path);a=p.parse_args();s=json.dumps({x.stem:verify(x,a.assets) for x in a.paths},indent=2)+'\n'
    if a.out:a.out.write_text(s)
    else:print(s,end='')
