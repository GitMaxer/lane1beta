#!/usr/bin/env python3
"""Independent actual G12N prospective raw auditor. No native owner, no target fit.
Complete native calls only; missing terminal/partial stay unqualified. Replays
full native bank/source provenance on observed write receipts, and actual
physical novelty and read proposal from observed tensors. Does not recreate W.
"""
import argparse,collections,hashlib,json,types
from pathlib import Path
import numpy as np
import torch
from audit_native_v3 import iter_receipts,req,unpack,score
from audit_g12_conflict_fork import Bank,row_digest
from audit_g12_full_dose import DOSE_FIELDS
from relation_gate import FIELDS
import g12_native_read_scope as ns
import novel_read_source as src
import novel_read_bridge as candidate

HERE=Path(__file__).resolve().parent;ARMS=('stock','candidate','angle_sham','deranged');EOS=50256

def receipt(r):
    z=[x for x in r['bridge']if x['stage']=='native_read_bridge_pos0'];req(len(z)==1,'one actual pos0 bridge receipt');return z[0]
def obs(r,raw):
    from g12_read_bridge import Observation
    z=receipt(r);return Observation(raw,r['owner_after'],z['row'],unpack(z['actual_selected_q']).astype(np.float32),unpack(z['actual_native_read']).astype(np.float32),z['eventful'])
def exact(r):
    x=r['actual'];v=r['expected'];return bool(x['decision_ids']==v and x['learned_eos']and x['eventless_decisions']==0)if v is not None else None

def physical_first(r):return [e for e in r['events']if e['stage']in ('preparation','selected_query')or e['stage']=='physical'and (e['prep']or e['position']==0)or e['stage']=='decoder_component'and e['pos']==0]

def check_panel(r,case,bank):
    z=receipt(r);q=unpack(z['actual_selected_q']).astype(np.float32);raw=unpack(z['actual_native_read']).astype(np.float32);used=unpack(z['actual_used_read']).astype(np.float32)
    req(q.shape==(64,)and raw.shape==used.shape==(516,)and ns.sha(q)==z['q_sha']and ns.sha(raw)==z['native_read_sha']==z['native_features_sha']and ns.sha(used)==z['used_read_sha']and ns.sha(raw[64:128])==z['history_sha'],'actual source/read/history/used bytes exact')
    req(r['provenance_after']==row_digest(bank.rows),'actual reconstructed true source provenance at each free read');req(z['eventful']==r['ranks'][0]['eventful']and z['full_vocab']==50257 and z['W_sha']==r['W_after']and z['native_read_committed_unchanged']and z['no_teacher_credit'],'actual native read/score contract')
    req(z['source_sha']==case['raw_sha'] and z['source_key']==repr(src.route(case['prompt'].encode())),'actual source parser and raw authority')
    sq=[x for x in r['events']if x['stage']=='selected_query'];dr=[x for x in r['events']if x['stage']=='decoder_component'and x['pos']==0];req(len(sq)==len(dr)==1 and sq[0]['q']['sha256']==z['q_sha'] and dr[0]['read']['sha256']==z['native_read_sha'],'actual independent selected query and native physical read observer')
    if z['row']>=0:
        req(sq[0]['indices']==[z['row']]and z['row']<len(bank.rows)and np.array_equal(bank.values[0][z['row']],q)and sum(np.array_equal(v,q)for v in bank.values[0])==1,'actual unique live source row witness')
    prep=[x for x in r['bridge']if x['stage']=='native_read_bridge_prepare'];end=[x for x in r['bridge']if x['stage']=='native_read_bridge_scope_complete'];req(len(prep)==len(end)==1 and prep[0]['prompt_ids']==case['prompt_ids']and prep[0]['verified_unique_native_row']==z['row']and end[0]['W_sha']==r['W_after'],'actual exact BPE and scope receipt')
    ranks=r['ranks'];[score(x)for x in ranks];req(z['score_sha']==ranks[0]['score_f32_sha256'],'actual native full predict score bytes')
    req(all(x['native_linear_max_abs_error'] is not None and 0<=x['native_linear_max_abs_error']<=2e-6+2e-6*float(np.abs(score(x)).max()) if x['eventful']else x['native_linear_max_abs_error'] is None for x in ranks),'actual native used-read linear score receipt')
    exp=case['response_ids']+[EOS]if case['response_ids']else None;req(r['expected']==exp,'independent frozen teacher only evaluation truth')
    e=exact(r);req(e==r['exact'] and (e is not True or r['actual']['observed_output'].strip()==case['response']),'actual complete native exact singleton+EOS, no eventless')
    phy=[x for x in r['events']if x['stage']=='physical'];req([x['tick']for x in phy]==list(range(r['clock_after']+1,r['clock_after']+r['actual']['physical_ticks']+1)),'complete actual physical tick coverage')
    if z['status']!='admitted_native_read_proposal':req(np.array_equal(raw,used),'all unqualified/control/observe stock exact native read bytes')
    return z

def check_dose(dose,writer,trainframes):
    for k,d in dose.items():
        wr=writer[k];req(len(wr)==64 and d['lessons']==32 and d['physical_ticks']==trainframes[k]==320 and sum(x['scored']for x in wr)==d['scored'],'complete actual physical and teacher dose')
        for dst,source in (('actual_W_applied_norm_sum','w_applied'),('actual_mesh_vector_encoder_applied_norm_sum','actual_applied_norm'),('actual_temporal_applied_norm_sum','temporal_applied'),('actual_mesh_applied_norm_sum','mesh_applied')):req(abs(sum(float(x[source])for x in wr)-d[dst])<1e-10*max(1.,abs(d[dst])),'actual summed W/aux dose')

def run(path):
    protocol=json.loads((HERE/'G12N_SOURCE_PROTOCOL.json').read_text());start=None;terminal=None;cases={};bank=Bank();a_bank=None;pending=collections.defaultdict(list);write_pairs=[];write_counts=collections.Counter();dose={};writer=collections.defaultdict(list);frames=collections.Counter();train_query={};training={};pair_credit=collections.defaultdict(list);write_sources=collections.defaultdict(list);prep_frames=0;panels=collections.defaultdict(dict);phase_pins={};actual_A=None;frozen=None;gate=None;n=0;noops=[]
    for r in iter_receipts(path):
        n+=1;s=r['stage'];phase=r.get('phase');wave=r.get('wave');k=(phase,wave)
        if s=='start':
            req(r['seed']==src.SEED and r['source_rows']==protocol['source_rows'] and r['source_protocol_sha']==hashlib.sha256((HERE/'G12N_SOURCE_PROTOCOL.json').read_bytes()).hexdigest(),'exact prospectively frozen input roster/seed');start=r;cases={x['key']:x for x in r['source_rows']}
        elif s=='relation_write':pending[r['source']].append(r)
        elif s=='train_query':
            qk=(phase,wave,r['lesson']);req(qk not in train_query and r['source_ids']==cases[r['key']]['prompt_ids'],'actual scheduled exact source BPE query');train_query[qk]=r
            es=[e for e in r['events']if e['stage']=='physical'];prep_frames+=len(es);req(es and r['events'] and any(e['stage']=='preparation'and e['q']['sha256']==r['q']['sha256']for e in r['events'])and es[0]['input']['sha256']==r['q']['sha256'],'actual native train preparation query and physical input witness')
        elif s=='ca3_write':
            req(pending[r['key']],'actual paired source provenance preceding native writer');rel=pending[r['key']].pop(0);c=cases[r['key']];req(c['phase']==phase and c['split']=='train' and rel['raw_sha']==c['raw_sha'] and rel['route_key']==rel['source_key']==repr(src.route(c['prompt'].encode())),'same exact literal role/ref/facet native TRAIN source, no teacher key')
            qk=(phase,wave,r['lesson']);req(qk in train_query and train_query[qk]['key']==r['key'],'actual native writer paired to actual source preparation');q=unpack(train_query[qk]['q']);v=unpack(r['q']);req(np.linalg.norm(q)>1e-8 and np.allclose(v,q/np.linalg.norm(q),atol=2e-7,rtol=0),'actual native writer normalized source cue')
            bank.update(rel,r);write_pairs.append((rel,r));write_counts[phase]+=1;write_sources[k].append(r['key'])
            if write_counts['A']==96 and phase=='A':a_bank=bank.copy()
        elif s=='writer':writer[k].append(r['receipt'])
        elif s=='training':training[k]=r
        elif s=='native_pair_credit':pair_credit[k].append(r)
        elif s in ('hmce_train_physical','train_physical'):
            # Donor observer actual physical frames are counted where emitted.
            frames[k]+=1
        elif s=='dose_summary':dose[k]=r
        elif s=='native_noop_cache_boundary':noops.append(r);req(r['physical_ticks']==0 and r['derived_decode_entries_after']==0,'native no-op derived cache normalization, no physical ticks')
        elif s=='panel':
            req(r['key']not in panels[r['tag'],r['mode']],'unique actual free probe in declared phase/arm');check_panel(r,cases[r['key']],bank);panels[r['tag'],r['mode']][r['key']]=r
            group='A'if r['tag']=='post_A'else'AB';p=tuple(r[z]for z in ('owner_after','W_after','history_after','clock_after','RNG_after','cache_after','provenance_after'))
            if group not in phase_pins:phase_pins[group]=p
            else:req(phase_pins[group]==p,'same actual owner/W/history/clock/RNG/cache/provenance across read arms')
        elif s=='actual_acquired_A':actual_A=r
        elif s=='bridge_frozen_before_held':frozen=r
        elif s=='physical_held_gate':gate=r
        elif s=='terminal':terminal=r
    req(start is not None,'actual run start');partial=terminal is None or terminal['status']=='FAIL'
    subtotal=dict(scope='actual G12N observed prefix, no synthetic missing owner or score',status='PARTIAL_OR_FAIL'if partial else terminal['status'],rows=n,actual_complete_native_writes=dict(write_counts),actual_free_probes=sum(len(x)for x in panels.values()),actual_completed_wave_doses=len(dose),actual_native_writer_position_receipts=sum(len(x)for x in writer.values()),native_terminal=terminal is not None)
    if partial:return subtotal
    req(all(not q for q in pending.values()),'no pending actual native writer join on terminal')
    # Original G11 donor trainer receipts contain actual physical tick proof in
    # its `training` and observed native frame events; if no explicit training
    # frame kind was emitted, do not invent counts. Exact scoped dose and
    # teacher positions remain independently audited below.
    for k,d in dose.items():
        wr=writer[k];req(len(wr)==64 and d['lessons']==32 and d['physical_ticks']==320 and sum(x['scored']for x in wr)==d['scored'],'actual completed native teacher positions and declared observed train tick dose')
        t=training[k];expected=protocol['schedules'][k[0]][k[1]-1];req(t['lessons']==write_sources[k]==expected and t['expected_positions']==64 and t['physical_ticks']==t['end_tick']-t['start_tick']==320 and t['scored']==d['scored']and len(pair_credit[k])==32,'actual native scheduled source and clock/teacher credit evidence')
        if k in frames:req(frames[k]==320,'actual separate physical frames where emitted')
        for dst,source in (('actual_W_applied_norm_sum','w_applied'),('actual_mesh_vector_encoder_applied_norm_sum','actual_applied_norm'),('actual_temporal_applied_norm_sum','temporal_applied'),('actual_mesh_applied_norm_sum','mesh_applied')):req(abs(sum(float(x[source])for x in wr)-d[dst])<1e-10*max(1.,abs(d[dst])),'actual W/aux writer dose')
    A=[k for k,c in cases.items()if c['phase']=='A'];B=[k for k,c in cases.items()if c['phase']=='B'];prior=panels['post_A','observe'];req(len(prior)==52 and write_counts['A']==96 and a_bank is not None and len(noops)>=1,'actual acquired A96 and complete source panel')
    old=[k for k in A if prior[k]['exact']is True];req(actual_A['old_pool']==old and actual_A['exact_known']==len(old)and actual_A['strict_A']==(len(old)==48),'actual specific A prior pool')
    subtotal.update(actual_prior_exact=len(old),strict_A=actual_A['strict_A'])
    if terminal['status']=='UNQUALIFIED_NO_GENUINE_ACQUIRED_A':req(not old and not write_counts['B']and frozen is None and gate is None,'no actual B or bridge if true acquired pool empty');return subtotal
    req(old and write_counts['B']==96 and len(dose)==6 and len(noops)==2 and frozen is not None and gate is not None,'actual completed native A+B and frozen bridge gate')
    raw={k:c['prompt'].encode()for k,c in cases.items()}
    def auth(b,owner,pairs):
        ro=types.SimpleNamespace(**{f:torch.from_numpy(v.copy())for f,v in zip(FIELDS,b.values)});return ns.RowAuthority.from_actual_writes(types.SimpleNamespace(dendritic_plateau_readout=ro),owner,raw,src.route,pairs)
    aa=auth(a_bank,phase_pins['A'][0],write_pairs[:96]);bb=auth(bank,phase_pins['AB'][0],write_pairs);req(aa.digest==actual_A['authority_sha'],'actual prior exclusive writer authority')
    train=panels['post_B_TRAIN','observe'];held=panels['post_B_held_or_safety','observe'];bheld=panels['B_held_safety','observe'];req(len(train)==32 and len(held)==20 and len(bheld)==20,'actual complete FIT/CAL/held/safety native panels')
    pairs=[(cases[k]['cohort'],obs(prior[k],raw[k]),obs(train[k],raw[k]))for k in A if cases[k]['cohort']in ('fit','cal')];model=candidate.SourceReadBridge(pairs,aa,bb,src.SEED)
    req(model.digest==frozen['digest'] and json.loads(json.dumps(model.snapshot))==frozen['snapshot'],'exact independent target-free TRAIN-only fit/CAL reconstruction')
    eligible=[];current_novel=0;prior_novel=0;phys=[]
    for k in A:
        if k not in held:continue
        c=cases[k];pa,pb=obs(prior[k],raw[k]),obs(held[k],raw[k]);pn=model.physical_inventory(pa)['physical_novel'];cn=model.physical_inventory(pb);key=src.route(pb.raw);q=bool(model.novelty is not None and c['cohort']=='held'and pn and cn['physical_novel']and candidate.pair_valid(pa,pb,aa,bb));why='no_genuine_paired_physical_novelty_or_exclusive_anchor'
        if q:
            prop,why=model.transport(pb);q=prop is not None and why=='admitted_detached'
        independent=dict(qualified=q,prior_physical_novel=pn,current_novelty=cn,exclusive_prior=aa.admits(pa.row,key),exclusive_current=bb.admits(pb.row,key),stable_q_row=pa.row==pb.row and np.array_equal(pa.q,pb.q),reason=why);req(independent==gate['details'][k],'actual independent held physical novelty and exclusive source gate')
        if c['cohort']=='held':current_novel+=cn['physical_novel'];prior_novel+=pn
        if q:eligible.append(k)
        phys.append(dict(source=k,**independent))
    req(eligible==gate['eligible']and current_novel==gate['actual_known_held_current_novel']and prior_novel==gate['actual_known_held_prior_novel'],'exact held eligible roster and true physical novelty counts')
    safety=panels['safety_candidate_exact_stock','candidate']
    for k,r in safety.items():
        base=(held if cases[k]['phase']=='A'else bheld)[k];req(base['actual']==r['actual']and base['ranks']==r['ranks']and base['receipts']==r['receipts'] and physical_first(base)==physical_first(r),'actual safety read/score/output exact stock parity')
    req(len(safety)==(12 if model.novelty is not None else 0),'fixed actual safety control count')
    source_results={}
    for k in eligible:
        rr={a:panels['qualified_held_read_only',a][k]for a in ARMS};base=held[k];o=obs(base,raw[k]);p,why=model.transport(o);req(p is not None and why=='admitted_detached','replayed actual qualified same source proposal')
        for a,r in rr.items():
            z=receipt(r);native=receipt(base);req(all(z[j]==native[j]for j in ('q_sha','row','native_read_sha','eventful','W_sha','history_sha'))and physical_first(r)==physical_first(base),'all actual first pre-score physical frames and read exact same owner')
            expected=o.read if a=='stock'else p[a];req(np.array_equal(unpack(z['actual_used_read']).astype(np.float32),expected),'exact replayed detached proposal at decision-bearing actual native W read')
            if a=='stock':req(base['actual']==r['actual']and base['ranks']==r['ranks']and base['receipts']==r['receipts'],'actual same owner observe vs stock exact')
            else:req(z['held_physical_eligible']and z['status']=='admitted_native_read_proposal','actual qualified native candidate and matched sham invocation')
        source_results[k]=dict(source_key=list(src.route(raw[k])),prior_exact=prior[k]['exact'],**{a:rr[a]['exact']for a in ARMS},actual_ids={a:rr[a]['actual']['decision_ids']for a in ARMS},actual_eventful={a:rr[a]['ranks'][0]['eventful']for a in ARMS},actual_learned_eos={a:rr[a]['actual']['learned_eos']for a in ARMS})
    req(all(set(panels['qualified_held_read_only',a])==set(eligible)for a in ARMS),'no missing/extra matched held read arms')
    acquired=[v for v in source_results.values()if v['prior_exact']];metrics={a:sum(v[a]is True for v in acquired)for a in ARMS};positive=bool(len(acquired)>=2 and len({v['source_key'][2]for v in acquired})>=2 and len({v['source_key'][1]for v in acquired})==2 and metrics['candidate']>max(metrics[a]for a in ('stock','angle_sham','deranged'))and all(not v['stock']or v['candidate']for v in acquired))
    req(terminal['source_results']==source_results and terminal['actual_conditional_retention']==metrics and terminal['mechanism_gain_qualified']==positive and terminal['qualified_held']==len(eligible),'actual independently computed source-specific conditional retention')
    return dict(subtotal,actual_known_held_prior_physical_novel=prior_novel,actual_known_held_current_physical_novel=current_novel,qualified_held=len(eligible),no_physical_novelty=current_novel==0,qualified_held_prior_exact=len(acquired),actual_conditional_retention=metrics,actual_mechanism_gain=positive,source_results=source_results,physical_held=phys,actual_exclusive_source_rows_A=sum(len(x)==1 for x in aa.row_keys.values()),actual_exclusive_source_rows_AB=sum(len(x)==1 for x in bb.row_keys.values()),actual_safety_exact_stock=len(safety),actual_train_physical_frame_receipts=sum(frames.values()),actual_train_preparation_frame_receipts=prep_frames,actual_declared_observed_training_ticks=sum(d['physical_ticks']for d in dose.values()),actual_native_owner_replay=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:v for k,v in d.items()if k not in ('source_results','physical_held')})
