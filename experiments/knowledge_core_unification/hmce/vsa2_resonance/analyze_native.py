"""Reduce exact native JSONL to bounded auditable metrics and free outputs.

No per-tick raw physiology/weight data is included in this publication.
Completeness and rollback checked; failed/partial runs never become passes.
"""
import argparse
import collections
from hashlib import sha256
import json
from pathlib import Path


def routes(rows):
    n=0;hints=0;width=collections.Counter();status=collections.Counter();physical=collections.Counter();rstatus=collections.Counter();channels=[0]*7;delta=0.;peak=0.;no_event=0;credit=collections.Counter();phase=collections.Counter()
    for row in rows:
        n+=1;s=row['semantic'];hints+=int(s.get('hint',False));width[str(s['width'])]+=1;status[s['status']]+=1
        for x in row['resonance']:
            rstatus[x['status']]+=1;delta+=x['delta'];peak=max(peak,x['delta'])
        for x in row['physical']:
            physical['token_calls']+=1;physical['ticks']+=x['ticks'];physical['winner_sum']+=x['winners'];no_event+=int(x['winners']==0);physical['nonzero_score_span']+=int(x['score_span']>1e-8)
        for i,v in enumerate(row['branch'].get('channels_used',[0]*7)):channels[i]+=v
        for x in row['branch'].get('wave5',{}).get('credit',[]):
            credit['calls']+=1;credit['updated']+=int(x['updated']);credit['retained']+=int(x['retained']);phase[x['phase']]+=1
    return dict(occurrences=n,hints=hints,width=dict(width),candidate_status=dict(status),native_resonance_status=dict(rstatus),resonance_delta_sum=delta,resonance_delta_max=peak,physical=dict(physical),eventless_winner_calls=no_event,branch_channel_calls=channels,sequence_credit=dict(credit),sequence_phases=dict(phase))


def analyze(path,seeds,modes,require_complete=True):
    raw=Path(path).read_bytes();rows=[json.loads(line) for line in raw.splitlines()];by={};current={}
    for r in rows:
        seed=r['seed'];stage=r['stage'];mode=r.get('mode')
        if stage=='before_A':current[seed]=mode
        # Original native runner labels the stock half of every arm's
        # no-grant contrast "stock". Attribute it to the active arm, not to
        # a different owner's stock training. The subsequent fallback row
        # and arm_restored identify the same active arm.
        if stage=='fallback_stock':mode=current[seed]
        key=(seed,mode,stage)
        if key in by:raise ValueError('duplicate stage '+str(key))
        by[key]=r
    result=dict(scope='native Flat CPU; original full vocabulary, matched disposable owners; aggregate only',raw_sha256=sha256(raw).hexdigest(),raw_rows=len(rows),seeds=[],complete=True)
    for seed in seeds:
        start=by.get((seed,None,'start'));end=by.get((seed,None,'complete'))
        if start is None or end is None:
            result['complete']=False
            if start is None:continue
        o=dict(seed=seed,device=start['device'],torch=start['torch'],runtime_pin=start['native_runtime'],runner_sha256=start['runner_sha256'],owner_sha=start['owner_sha'],stage2=start['stage2'],vocab=start['vocab'],shape=start['shape'],fixed_dwell=start['fixed_dwell'],complete=end is not None,seconds=None if end is None else end['seconds'],arms={})
        for mode in modes:
            a={};missing=[]
            for stage in ('before_A','train_A','after_A','train_B','after_B','fallback_stock','fallback_no_grant','arm_restored'):
                r=by.get((seed,mode,stage))
                if r is None:missing.append(stage);continue
                if stage.startswith('train'):
                    a[stage]=dict(ticks=r['ticks'],projector_changed=r['initial_W']!=r['final_W'],training=[{k:v for k,v in x.items() if k!='chemistry_actuation'} for x in r['training']],route=routes(r['routes']))
                elif stage=='arm_restored':a[stage]=dict(exact=r['owner']==start['owner_sha'],owner=r['owner'])
                else:
                    p=r['report'];a[stage]=dict(n=p['case_count'],completed_correct=p['completed_correct'],content_exact=p['content_exact'],learned_eos=p['learned_eos'],physical_ticks=p['physical_ticks'],verified=p['observed_rollout_receipts_verified'],vocab=p['registered_vocab_count'],owner_sha=r['owner_sha'],route=routes(r['route_records']),outputs=[dict(case=q['case_id'],output=q['observed_output'],content_exact=q['content_exact'],learned_eos=q['learned_eos'],completed_correct=q['completed_correct'],eventless_decisions=q['eventless_decisions'],decision_count=q['decision_count'],decision_ids_sha256=sha256(json.dumps(q['decision_ids'],separators=(',',':')).encode()).hexdigest(),finish_reason=q['finish_reason']) for q in p['rows']])
            a['missing']=missing
            if missing:result['complete']=False
            else:
                # Explicit same-owner rollback and no-grant equality of native
                # decisions, not just output text. Same physical tick count.
                s=a['fallback_stock'];n=a['fallback_no_grant'];a['fallback_exact']=s['owner_sha']==n['owner_sha'] and s['outputs']==n['outputs'] and s['physical_ticks']==n['physical_ticks'] and n['route']['resonance_delta_sum']==0.
                a['rollback_exact']=a['arm_restored']['exact']
            o['arms'][mode]=a
        result['seeds'].append(o)
    if require_complete and (not result['complete'] or any(not a.get('rollback_exact') or not a.get('fallback_exact') for s in result['seeds'] for a in s['arms'].values())):raise RuntimeError('incomplete or rollback/fallback failure; do not promote')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--seeds',type=int,nargs='+',default=[8311,8317]);p.add_argument('--modes',nargs='+',default=['stock','semantic','sham']);p.add_argument('--allow-partial',action='store_true');a=p.parse_args();r=analyze(a.raw,a.seeds,a.modes,not a.allow_partial);a.out.write_text(json.dumps(r,sort_keys=True,indent=2,ensure_ascii=False)+'\n')
    for s in r['seeds']:
        for mode,v in s['arms'].items():
            print(s['seed'],mode,'after_B',v.get('after_B',{}).get('completed_correct'), 'fallback',v.get('fallback_exact'),'rollback',v.get('rollback_exact'),'missing',v['missing'])

if __name__=='__main__':main()
