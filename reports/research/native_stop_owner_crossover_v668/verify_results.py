#!/usr/bin/env python3
"""Re-score receipts and actual per-read STOP decomposition; no training."""
import argparse,json,math,statistics,struct
from pathlib import Path


def need(ok,why):
    if not ok:raise ValueError(why)


def f32(x):return struct.unpack('f',struct.pack('f',x))[0]


def verify(path):
    d=json.loads(path.read_text());c=d['crossover'];cells=c['cells'];base=c['baselines']
    weights=('pre','post','post_content_pre_eos','pre_content_post_eos');groups=('K','R','T','U')
    sizes=dict(K=6,R=6,T=2,U=6)
    need(d['status']=='complete' and d['fitted_owner_restored'] and c['post_restored'] and not c['release_permitted'] and not d['release_permitted'] and not d['heldout_used'],'incomplete or unsafe experiment')
    need(set(cells)=={i+'__'+w for i in ('pre','post') for w in weights},'missing crossover cells')
    need(d['vocab_count']==50257 and d['pre_positive_positions']==12 and d['comparisons']['original']['full_gate']['admitted'],'source admission not reproduced')
    summary={};first={};expected_cases=d['behavior']['pre']['declared_cases']
    for key,cell in cells.items():
        owner,w=key.split('__');p=cell['pins'];b=base[owner]
        need(cell['owner']==owner and cell['W']==w and cell['owner_restored'],'wrong cell identity')
        need(p['nonW']==b['nonW'] and p['source']==b['source'] and p['weights']['projector']==c['weights'][w] and all(p['weights'][k]==v for k,v in b['weights'].items() if k!='projector'),'unintended state change')
        report={};first[key]={}
        for g in groups:
            r=cell['reports'][g];rows=r['rows'];reads=cell['reads'][g];cases=expected_cases[g]
            need(len(rows)==len(reads)==len(cases)==r['case_count']==sizes[g],'case count mismatch')
            correct=empty=immediate=learned=ticks=0;fr=[];legitimate=0
            for row,obs,case in zip(rows,reads,cases,strict=True):
                need(row['case_id']==case['case_id'] and len(obs)==row['decision_count']==len(row['raw_decisions']) and obs and row['native_surface_verified'],'receipt identity')
                actual=bool(row['observed_output'].strip()) and row['observed_output'].strip() in {v.strip() for v in case['accepted']}
                # Use raw EOS presence to establish completion; finish_reason naming is checked below.
                decisions=row['raw_decisions'];eos_id=decisions[0]['raw_eos']['eos_token_id'];selected=[b['selected'] for b in decisions if b['selected'] is not None]
                earlier=bool(selected and selected[0]==eos_id);stop=bool(selected and selected[-1]==eos_id and decisions[-1]['eventful']);valid_stop=stop and not earlier
                need(earlier==row['immediate_eos'] and stop==row['learned_eos'] and actual==row['content_exact'] and (actual and valid_stop and not row['eventless_decisions'])==row['completed_correct'],'behavior score mismatch')
                prefix=[]
                for a,b in zip(obs,decisions,strict=True):
                    raw=b['raw_eos'];need(a['position']==b['position'] and a['prefix']==prefix and a['eventful']==b['eventful']==raw['available'],'actual read mismatch')
                    need(a['physical_tick_ids']==b['physical_observation']['frame_ticks'] and all(len(a[k])==64 for k in ('feature_sha256','score_sha256')),'physical/hash evidence mismatch')
                    need(all(math.isfinite(a[k]) for k in ('eos','rival','margin','reconstruct_max_abs')) and a['rival_id']!=eos_id and f32(a['eos']-a['rival'])==a['margin'],'invalid score decomposition')
                    if a['eventful']:need(a['margin']==raw['eos_margin'] and a['winner']==raw['winner_token_id'],'raw margin mismatch')
                    if b['selected'] is not None:prefix.append(b['selected'])
                correct+=row['completed_correct'];empty+=row['empty'];immediate+=row['immediate_eos'];learned+=row['learned_eos'];ticks+=row['physical_ticks'];legitimate+=int(actual and valid_stop and not row['eventless_decisions'])
                fr.append(obs[0]);
            for k,v in dict(completed_correct=correct,empty=empty,immediate_eos=immediate,learned_eos=learned,physical_ticks=ticks).items():need(r[k]==v,'report total mismatch: '+k)
            report[g]=dict(correct=correct,empty=empty,immediate_eos=immediate,learned_eos=learned,correct_later_STOP=legitimate,ticks=ticks,median_margin=statistics.median(a['margin'] for a in fr),median_eos=statistics.median(a['eos'] for a in fr),median_rival=statistics.median(a['rival'] for a in fr),first_eventful=sum(a['eventful'] for a in fr))
            first[key][g]=fr
        summary[key]=report
        if owner==w:
            ref=d['behavior']['pre' if owner=='pre' else 'candidate']['reports']
            need(all(cell['reports'][g]['rows']==ref[g]['rows'] for g in groups),'diagonal raw parity')
    effects={}
    for owner in ('pre','post'):
        effects[owner]={}
        for g in groups:
            pre,post,content,eos=[first[owner+'__'+w][g] for w in weights]
            matched=[(a,b,f,e) for a,b,f,e in zip(pre,post,content,eos,strict=True) if len({x['feature_sha256'] for x in (a,b,f,e)})==1 and all(x['eventful'] for x in (a,b,f,e))]
            equivalence=[]
            for a,b,f,e in matched:
                equivalence.append(a['eos']==f['eos'] and b['eos']==e['eos'] and (a['rival'],a['rival_id'])==(e['rival'],e['rival_id']) and (b['rival'],b['rival_id'])==(f['rival'],f['rival_id']))
            need(all(equivalence),'fixed feature column score mismatch')
            effects[owner][g]=dict(matched_first_features=len(matched),column_score_parity=sum(equivalence),
              median_eos_delta=statistics.median(b['eos']-a['eos'] for a,b,_,_ in matched) if matched else None,
              median_rival_delta=statistics.median(b['rival']-a['rival'] for a,b,_,_ in matched) if matched else None,
              rival_identity_changes=sum(a['rival_id']!=b['rival_id'] for a,b,_,_ in matched))
    cross_owner={w:{g:sum(a['feature_sha256']!=b['feature_sha256'] for a,b in zip(first['pre__'+w][g],first['post__'+w][g],strict=True)) for g in groups} for w in weights}
    actual_reads=[read for cell in cells.values() for grp in cell['reads'].values() for row in grp for read in row]
    return dict(seed=d['seed'],cells=summary,fixed_owner_first_read_effects=effects,cross_owner_changed_first_features=cross_owner,
        actual_rollouts=sum(sizes.values())*len(cells),actual_reads=len(actual_reads),physical_ticks=sum(r['ticks'] for c in summary.values() for r in c.values()),
        max_readout_reconstruction_error=max(x['reconstruct_max_abs'] for x in actual_reads),
        source_gate=d['comparisons']['original']['full_gate'],root_restored=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('path',type=Path);ap.add_argument('--out',type=Path);a=ap.parse_args();text=json.dumps(verify(a.path),indent=2)+'\n'
    if a.out:a.out.write_text(text)
    else:print(text,end='')
