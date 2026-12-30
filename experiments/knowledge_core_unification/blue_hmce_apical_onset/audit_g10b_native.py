#!/usr/bin/env python3
"""Independent raw G10b audit. No native owner, no forced logits/teacher geometry."""
from __future__ import annotations
import argparse,base64,hashlib,json
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import torch
from onset_source import SEED,ANGLE,MATCH_DOSE,TOL,source_cue,literal,digest,require,sha,canon
ARMS=('no_replay_native','no_replay_typed','native_duplicate_replay','typed_replay','rotated_replay')
CUE={'no_replay_native':'native','no_replay_typed':'typed','native_duplicate_replay':'native','typed_replay':'typed','rotated_replay':'rotated'}
REPLAY={a for a in ARMS if not a.startswith('no_replay')};EOS=50256
def tensor(r,n=None):
    b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(r['dtype'])).reshape(r['shape']);require(sha(b)==r['sha256']and np.isfinite(a).all()and(n is None or a.size==n),'exact raw tensor receipt');return torch.from_numpy(a.copy())
def score(r):
    b=base64.b64decode(r['score_f32_b64'],validate=True);a=np.frombuffer(b,dtype='<f4');require(a.shape==(50257,)and np.isfinite(a).all()and sha(b)==r['score_f32_sha256']and r['full_vocabulary_count']==50257,'actual full vocabulary score bytes')
    return r['score_f32_sha256']
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    H=hashlib.sha256();by=defaultdict(list)
    with a.raw.open('rb')as f:
        for i,line in enumerate(f,1):
            H.update(line);x=json.loads(line);st=x['stage']
            if st in ('start','relation_write','ca3_write','relation_trace','native_pair_credit','training','trained','acquired_rows','arm_start','replay_step','replay_refused','arm_replay_terminal','panel','arm_terminal','arm_restored','terminal'):by[st].append(x)
    start=by['start'][0];terminal=by['terminal'][-1];require(start['seed']==SEED and tuple(start['arms'])==ARMS and start['angle']==ANGLE and start['replay_dose']==MATCH_DOSE,'frozen actual G10b cohort')
    require(terminal['status']in ('COMPLETE','ABSTAIN_AUTHORITY'),'actual terminal')
    cases={r['key']:r for r in start['cases']};require(len(cases)==16,'exact source cohort');source={}
    for k,r in cases.items():
        raw=r['prompt'].encode();f=literal(raw);require(sha(raw)==r['raw_sha']and repr(f['key'])==r['source_key']and r['response'].encode()not in raw,'actual source only key and hidden answer absent')
        source[k]=dict(raw=raw,source_key=r['source_key'],split=r['split'],pair=r['pair'])
    require(all(len(by[s])==96 for s in ('relation_write','ca3_write','relation_trace','native_pair_credit'))and sum(x['physical_ticks']for x in by['training'])==960,'actual96 keyed native lessons and clock')
    schedule=[];seq={};rowkey={};last_pole={}
    for w,z,t,pair in zip(*(by[x]for x in ('relation_write','ca3_write','relation_trace','native_pair_credit'))):
        k=w['source'];row=w['row'];require(k==z['key']==t['source']and row==z['selected']==t['row']and t['status']=='unique'and source[k]['split']=='train'and w['raw_sha']==cases[k]['raw_sha']and w['source_key']==source[k]['source_key'],'actual source/write/trace unique join')
        actual=sorted(pair['actual'],key=lambda x:x['target_position']);ids=tuple(x['target_token_id']for x in actual)
        require(pair['lesson_id']==f"wave{z['wave']}-{z['lesson']}-{k}" and len(ids)==2 and ids[-1]==EOS and [x['target_position']for x in actual]==list(range(len(ids)))and all(x['prefix_ids']==list(ids[:i])for i,x in enumerate(actual))and list(ids[:-1])==z['response_content_ids']==cases[k]['response_ids'],'actual trace IDs and EOS from native credit data')
        if row in seq:require(seq[row]==ids and rowkey[row]==source[k]['source_key'],'same row registered unique observed trace')
        seq[row]=ids;rowkey[row]=source[k]['source_key'];last_pole[row]=tensor(z['pole_after'],64);schedule.append((k,row))
    trained=by['trained'][0];require(trained['tick']==960,'acquired clock')
    if terminal['status']=='ABSTAIN_AUTHORITY':
        a.out.write_text(canon(dict(status='ABSTAIN_AUTHORITY',archive_sha=H.hexdigest(),actual_lessons=len(schedule),terminal=terminal))+'\n');return
    acq=by['acquired_rows'][0];require(set(seq)==set(range(8))and trained['rows']==8 and trained['actual_trace_status']==['unique']*8 and len(acq['rows'])==8,'eight unique actual native rows')
    rows={r['row']:r for r in acq['rows']};vocab=acq['active_tokens'];require(len(vocab)==len(set(vocab))and all(t in vocab for z in seq.values()for t in z),'actual native active replay vocabulary')
    for row,r in rows.items():
        tt=tensor(r['trace_tensor']);require(r['trace_status']=='unique'and tuple(r['trace'])==seq[row]and r['trace_len']==len(seq[row])and tuple(tt[:r['trace_len']].tolist())==seq[row]and r['source_key']==rowkey[row]and source[r['source']]['source_key']==rowkey[row]and torch.equal(tensor(r['pole'],64),last_pole[row]),'direct actual live native row/trace authority')
    row_by_key={r['source_key']:i for i,r in rows.items()};require(len(row_by_key)==8 and all(s['source_key']in row_by_key for s in source.values()),'actual source key live row authority')
    for s in source.values():s['row']=row_by_key[s['source_key']]
    # Replay exact actual active SWR matrix from captured acquired before image.
    initial=tensor(acq['SWR_active']);require(initial.shape==(8192,len(vocab)),'actual acquired SWR active matrix')
    rs=defaultdict(list)
    for r in by['replay_step']:rs[r['arm']].append(r)
    terms={r['arm']:r for r in by['arm_terminal']};restores={r['arm']:r for r in by['arm_restored']};rept={r['arm']:r for r in by['arm_replay_terminal']};starts={r['arm']:r for r in by['arm_start']};require(set(terms)==set(restores)==set(starts)==set(ARMS),'all planned read arms outcome/restore')
    dose={};replay_by_row={}
    for arm in ARMS:
        S=starts[arm];E=restores[arm];require(all(x['owner']==trained['owner']and x['W']==trained['W']and x['tick']==trained['tick']and x['sidecar']==trained['sidecar']and x['SWR_sha']==acq['SWR_sha']and x['shield_sha']==acq['shield_sha']for x in (S,E)),'exact common acquired owner/W/clock/sidecar restoration')
        W=initial.clone();full=acq['SWR_sha'];shield=acq['shield_sha'];doses=[];receipt_by_row={}
        for i,r in enumerate(rs[arm],1):
            k,row=schedule[i-1];require(r['step']==i and r['source']==k and r['row']==row and r['mode']==CUE[arm]and r['source_sha']==cases[k]['raw_sha']and r['source_key']==rowkey[row]and tuple(r['actual_trace'])==seq[row]and r['target_from_live_trace']==seq[row][0],'actual live row replay teacher and archived schedule')
            base=tensor(r['base'],64);cu=tensor(r['cue'],64);d=tensor(r['code'],8192);require(torch.equal(base,last_pole[row])and torch.equal(cu,source_cue(source[k]['raw'],base,CUE[arm])),'target-blind exact source onset cue replay')
            idx=torch.tensor(r['changed_indices'],dtype=torch.long);require(torch.equal(idx,torch.nonzero(d,as_tuple=False).flatten())and r['actual_rows']==len(idx),'actual native sparse writer rows')
            before=tensor(r['before_rows']);after=tensor(r['after_rows']);require(before.shape==after.shape==(len(idx),len(vocab))and torch.equal(W[idx],before)and digest(W)==r['W_active_before']and r['W_before']==full and r['shield_before']==shield,'actual sparse W before image/chain')
            delta=after-before;real=float(delta.norm());W[idx]=after;require(abs(real-r['actual_W_delta'])<=1e-8 and digest(W)==r['W_active_after']and r['inactive_sha']==acq['SWR_inactive_sha']and r['base_W_sha']==acq['base_W_sha']and r['core_W_sha']==acq['core_W_sha'],'actual native W delta and unchanged other channels')
            full=r['W_after'];shield=r['shield_after'];doses.append(real);receipt_by_row[row]=r
            if r['matched']:require(abs(real-MATCH_DOSE)<=TOL and r['actual_writer']['apical_replay_updates']==1 and r['actual_writer']['apical_replay_skipped']==0,'actual matched native SWR write')
        replay_by_row[arm]=receipt_by_row
        if terms[arm]['status']=='COMPLETE':
            require(len(doses)==(96 if arm in REPLAY else 0)and all(r['matched']for r in rs[arm])and rept[arm]['SWR_sha']==full and rept[arm]['shield_sha']==shield and rept[arm]['updates']==len(doses)and abs(rept[arm]['dose_sum']-sum(doses))<=1e-7,'complete replay arm actual dose/owner')
        else:require(terms[arm]['status']=='ABSTAIN_DOSE','explicit refusal')
        dose[arm]=dict(status=terms[arm]['status'],updates=len(doses),sum=sum(doses),min=min(doses)if doses else None,max=max(doses)if doses else None)
    allpan=defaultdict(dict);score_count=0;eval_ticks=0
    for p0 in by['panel']:
        arm=p0['arm'];k=p0['key'];s=source[k];row=s['row'];target=seq[row][0];require(terms[arm]['status']=='COMPLETE'and k not in allpan[arm]and p0['owner_after']==rept[arm]['owner']and p0['W_after']==trained['W']and p0['sidecar_after']==trained['sidecar'],'same replayed arm owner exact source')
        require(p0['expected']==list(seq[row]),'actual evaluation target separate equals live trace')
        a0=p0['actual'];require(bool(p0['exact'])==bool(a0['decision_ids']==p0['expected']and a0['learned_eos']and a0['eventless_decisions']==0 and a0['observed_output'].strip()==cases[k]['response']),'actual full free response/EOS metric')
        ev=p0['events'];phys=[e for e in ev if e['stage']=='physical'];require([e['tick']for e in phys]==list(range(trained['tick']+1,trained['tick']+1+a0['physical_ticks'])),'native physical ticks')
        frames=[]
        for e in phys:
            x={}
            for f in ('input','active','weights','spikes','mesh','winner','final','router'):
                v=e[f]
                if isinstance(v,dict)and'b64'in v:tensor(v);x[f]=v['sha256']
                else:x[f]=v
            frames.append(dict(tick=e['tick'],position=e['position'],prep=e['prep'],fields=x))
        rr=p0['ranks'];ss=[score(r)for r in rr];score_count+=len(ss);eval_ticks+=a0['physical_ticks']
        d=next((x for x in ev if x['stage']=='decoder_component'and x['pos']==0),None)
        if d:tensor(d['read']);tensor(d['presented'])
        onc=[e for e in p0['onset']if e['stage']=='onset_cue'];cod=[e for e in p0['onset']if e['stage']=='onset_code'];log=[e for e in p0['onset']if e['stage']=='onset_native_logits'];ctx=[e for e in p0['onset']if e['stage']=='onset_native_score_context'];refusals=[e for e in p0['onset']if e['stage']=='onset_refused'];cont=[e for e in p0['onset']if e['stage']=='native_continuation_cue'];require(all(e['modified']is False and e['pos']>0 for e in cont),'native continuation unchanged')
        if onc:
            require(len(onc)==len(cod)==len(log)==len(ctx)==1,'complete actual onset/native score context chain');cu=onc[0];co=cod[0];lo=log[0];ct=ctx[0]
            witness=[q for q in p0['apical']if q['stage']=='apical_provenance'and q['actual_returned_row']==row and q['actual_status']=='unique'];sel=[q for q in p0['apical']if q['stage']=='selected_provenance'and q['actual_selected']==row];require(witness and sel and cu['row']==co['row']==lo['row']==ct['row']==row and cu['source_key']==s['source_key']and cu['source_sha']==cases[k]['raw_sha']and cu['target_input']is False and cu['mode']==CUE[arm],'actual witnessed unique source row and source-only onset')
            base=tensor(cu['base'],64);cue=tensor(cu['cue'],64);code=tensor(co['code'],8192);scores=tensor(lo['scores'],len(vocab));context=tensor(ct['context'],64);require(torch.equal(base,last_pole[row])and torch.equal(cue,source_cue(s['raw'],base,CUE[arm]))and digest(cue)==co['cue_sha']and digest(code)==lo['code_sha']and digest(scores.detach().float())==ct['score_sha']and lo['tokens']==vocab and lo['gate']==12.0,'actual cue/code/native gate/score context receipt chain')
            if arm in REPLAY:
                rp=replay_by_row[arm][row];require(cu['cue']['sha256']==rp['cue']['sha256']and co['code']['sha256']==rp['code']['sha256'],'same exact onset cue/code native replay and reading incl held paraphrase')
        else:require(refusals and not cod and not log and not ctx,'explicit actual source cue abstention')
        allpan[arm][k]=dict(source=k,row=row,split=s['split'],pair=s['pair'],first_eventful=bool(rr and rr[0]['eventful']),first_correct=bool(rr and rr[0]['eventful']and rr[0]['winner']==target),first_winner=rr[0]['winner']if rr else None,first_score=ss[0]if ss else None,decision_ids=a0['decision_ids'],immediate_EOS=a0['immediate_eos'],learned_EOS=a0['learned_eos'],exact=p0['exact'],ticks=a0['physical_ticks'],frames=frames,read_sha=d['read']['sha256']if d else None,presented_sha=d['presented']['sha256']if d else None,onset_complete=bool(onc),cue_sha=onc[0]['cue']['sha256']if onc else None,code_sha=cod[0]['code']['sha256']if cod else None,apical_score_sha=log[0]['scores']['sha256']if log else None,context_sha=ctx[0]['context']['sha256']if ctx else None,refusals=refusals)
    summary={}
    for arm in ARMS:
        d=allpan[arm]
        if terms[arm]['status']=='COMPLETE':require(len(d)==16,'actual complete read panel')
        else:require(not d,'no read panel after replay dose refusal')
        sm={}
        for split in ('train','heldout','all'):
            z=[r for r in d.values()if split=='all'or r['split']==split];groups=defaultdict(list)
            for r in z:groups[(r['split'],r['pair'])].append(r)
            pp=[v for v in groups.values()if len(v)==2]
            sm[split]=dict(n=len(z),exact=sum(r['exact']for r in z),first_correct=sum(r['first_correct']for r in z),first_eventful=sum(r['first_eventful']for r in z),immediate_EOS=sum(r['immediate_EOS']for r in z),learned_EOS=sum(r['learned_EOS']for r in z),onset_complete=sum(r['onset_complete']for r in z),pairs=len(pp),both_first_correct=sum(all(r['first_correct']for r in v)for v in pp),both_exact=sum(all(r['exact']for r in v)for v in pp),same_pair_code=sum(v[0]['code_sha']==v[1]['code_sha']for v in pp),same_pair_context=sum(v[0]['context_sha']==v[1]['context_sha']for v in pp),same_pair_read=sum(v[0]['read_sha']==v[1]['read_sha']for v in pp),same_pair_score=sum(v[0]['first_score']==v[1]['first_score']for v in pp),ticks=sum(r['ticks']for r in z))
        summary[arm]=sm
    contrasts={}
    for arm in ARMS[1:]:
        base=allpan['no_replay_native'];alt=allpan[arm];keys=sorted(set(base)&set(alt))
        contrasts[arm]=dict(n=len(keys),changed_first_score=sum(base[k]['first_score']!=alt[k]['first_score']for k in keys),changed_first_read=sum(base[k]['read_sha']!=alt[k]['read_sha']for k in keys),changed_physical=sum(base[k]['frames']!=alt[k]['frames']for k in keys),same_ticks=sum(base[k]['ticks']==alt[k]['ticks']for k in keys),changed_context=sum(base[k]['context_sha']!=alt[k]['context_sha']for k in keys),changed_first_winner=sum(base[k]['first_winner']!=alt[k]['first_winner']for k in keys),exact_gains=sum(not base[k]['exact']and alt[k]['exact']for k in keys),exact_losses=sum(base[k]['exact']and not alt[k]['exact']for k in keys))
    require(terminal['owner']==trained['owner']and terminal['W']==trained['W']and terminal['train_ticks']==960,'final common owner exact archive terminal')
    a.out.write_text(canon(dict(archive_sha=H.hexdigest(),actual_train_lessons=96,actual_train_ticks=960,actual_eval_ticks=eval_ticks,full_score_arrays=score_count,replay_dose=dose,arms=summary,paired_vs_native=contrasts,panels=dict(allpan),claim_boundary='actual native onset-only replay and source cue intervention, no sleep or external label in geometry; held same witnessed relation only'))+'\n')
    print(canon(dict(dose=dose,arms=summary,contrasts=contrasts)))
if __name__=='__main__':main()
