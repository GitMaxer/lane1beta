"""Independent aggregate-only completeness audit of Frontier 03.1 logs.

Does not import torch/runtime, reconstruct hidden vectors, or authorize a
candidate. An incomplete/failed experiment cannot be labeled complete.
"""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
from collections import Counter
from tools.probes.frontier_geometry_contract import summarize_distances

SCOPES=('fresh/native','fresh/consistent','post_A_presentations/native','post_A_presentations/consistent')
STAGES=('sdr_bag_reference','raw_prompt','prepared_query','decoder_query','presented_mesh_input','l5','decoder_read')
KEYS=('lex.black','lex.white','lex.black.para','lex.white.para','role.base','role.swap','role.question',
      'role.para','name.base','name.swap','name.passive','name.recipient','near.base','near.question','neg.yes','neg.no')
PAIRS=(('lex_color','different','lex.black','lex.white'),('lex_black_para','same','lex.black','lex.black.para'),
       ('lex_white_para','same','lex.white','lex.white.para'),('role_assignment','different','role.base','role.swap'),
       ('role_question','different','role.base','role.question'),('role_paraphrase','same','role.base','role.para'),
       ('name_assignment','different','name.base','name.swap'),('name_recipient','different','name.base','name.recipient'),
       ('name_paraphrase','same','name.base','name.passive'),('near_identity','different','near.base','near.question'),
       ('negation','different','neg.yes','neg.no'))
TRIPLETS=(('lex.black','lex_black_para','lex_color'),('role.base','role_paraphrase','role_assignment'),
          ('role.question','role_paraphrase','role_question'),('name.base','name_paraphrase','name_assignment'),
          ('name.recipient','name_paraphrase','name_recipient'))
A_KEYS=tuple(f'A-{s}-{j}-{c}' for s in ('train','heldout') for j in (0,1) for c in ('black','white'))


def require(ok,message):
    if not ok:raise ValueError(message)


def parse(text):
    rows=[];marker='FRONTIER031 '
    for line in text.splitlines():
        i=line.find(marker+'{')
        if i>=0:
            row,_=json.JSONDecoder().raw_decode(line[i+len(marker):]);rows.append(row)
    return rows


def finite_nonneg(v):return type(v) in (float,int) and math.isfinite(v) and v>=0


def audit_distance(d,available):
    require(isinstance(d,dict) and d.get('available') is available,'distance availability mismatch')
    if not available:
        require(all(d.get(k) is None for k in ('exact','l2','relative_l2','cosine_distance','norm_a','norm_b')),
                'unavailable distance contains numbers')
        return
    require(type(d.get('exact')) is bool and all(finite_nonneg(d.get(k)) for k in ('l2','norm_a','norm_b')),
            'invalid available distance')
    na,nb=d['norm_a'],d['norm_b'];rel=d['relative_l2'];cos=d['cosine_distance']
    if max(na,nb)==0:require(rel is None and d['l2']==0,'both-zero vector direction fabricated')
    else:
        require(finite_nonneg(rel) and rel<=2+1e-10 and math.isclose(rel,2*d['l2']/(na+nb),abs_tol=1e-10),
                'relative distance mismatch')
    if min(na,nb)==0:require(cos is None,'cosine fabricated for zero direction')
    else:require(finite_nonneg(cos) and cos<=2+1e-10,'invalid cosine distance')
    require(d['exact'] is (d['l2']==0),'exact collision mismatch')


def one(rows,stage):
    q=[r for r in rows if r.get('stage')==stage];require(len(q)==1,stage+' occurrence mismatch');return q[0]


def keyed(rows,keys,key):
    require(len(rows)==len(keys) and {r[key] for r in rows}==set(keys),'row identity/count mismatch: '+key)
    return {r[key]:r for r in rows}


def audit_case(r):
    event=r['eventful'];rank=r['first_rank'];norms=r['stage_norms']
    require(type(event) is bool and rank['eventful'] is event and rank['full_vocabulary_count']==50257,
            'native event or vocab mismatch')
    require(set(norms)==set(STAGES) and all(finite_nonneg(norms[s]) for s in STAGES[:-1]),'missing observed layer')
    require((finite_nonneg(norms['decoder_read']) and norms['decoder_read']>0) if event else norms['decoder_read'] is None,
            'eventless read must not have a geometry number')
    if not event:require(all(rank.get(k) is None for k in ('nll','rank','margin')),'fake eventless rank')
    else:require(type(rank['rank']) is int and 1<=rank['rank']<=50257,'bad rank')
    ft=r['frame_ticks'];pt=r['first_physical_frames']
    require(bool(ft) and bool(pt) and pt==list(range(pt[0],pt[-1]+1)) and pt[-len(ft):]==ft,'incomplete physical clock suffix')
    require(len(ft)==len(r['zonal_event_ticks'])==len(r['route_sums'])==len(r['active_zone_ids']), 'frame geometry receipt mismatch')
    d=r['decision_ids'];require(r['first_correct'] is bool(d and d[0]==r['target_id']),'raw first correctness mismatch')
    if r['exact_eos']:require(d==[r['target_id'],50256] and not r['eventless_decisions'],'invalid exact+EOS claim')
    require(isinstance(r['output'],str) and r['physical_ticks']>0,'missing raw response or physical time')


def audit_pair(row,case_a,case_b,kind):
    observed=case_a['eventful'] and case_b['eventful']
    require(row['events']==[case_a['eventful'],case_b['eventful']] and
            (case_a['target_id']==case_b['target_id'])==(kind=='same'),'semantic pair/event mismatch')
    require(set(row['layers'])==set(STAGES),'layer identity mismatch')
    for s in STAGES:audit_distance(row['layers'][s],observed if s=='decoder_read' else True)
    r=row['route_dtw']
    require((r['available'] and finite_nonneg(r['cost']) and r['cost']<=1+1e-6) or
            (r['available'] is False and r['cost'] is None),'invalid route comparison')
    b=row['opposing_margin_bound']
    if kind=='same':require(b is None,'same-target pair should not have opposing margin')
    else:
        require(b['available'] is observed,'opposing bound physical event mismatch')
        if observed:
            require(math.isclose(b['half_pair_sum'],(b['margin_a']+b['margin_b'])/2,abs_tol=1e-10)
                and b['minimum']<=b['half_pair_sum']+1e-10 and b['half_pair_sum']<=b['necessary_ceiling']+1e-9,
                'opposing margin bound mismatch')


def audit(rows):
    fixture=one(rows,'fixture_result');require(fixture['vocab']==32 and fixture['exact_restore'] is True,'fixture incomplete')
    r=[x for x in rows if not str(x.get('scope','')).startswith('fixture/')]
    start=one(r,'start');require(start['vocab']==50257 and start['probe_cases']==16 and start['pair_count']==11,'full experiment identity mismatch')
    summary=one(r,'summary');require(summary['status']=='actual_native_geometry_complete' and summary['panels']==4
              and summary['case_runs']==64 and summary['repeats']==8 and summary['no_install'] is True,'full native run not complete')
    stages=Counter(x['stage'] for x in r)
    for k,n in dict(case=64,pair=44,panel=4,repeat=8,mode_delta=32,state_delta=32,acquisition_case=16,A_train=3).items():
        require(stages[k]==n,'stage count mismatch: '+k)
    panels=keyed([x for x in r if x['stage']=='panel'],SCOPES,'scope')
    pl={}
    for scope in SCOPES:
        select=lambda tag:[x for x in r if x['stage']==tag and x.get('scope')==scope]
        cases=keyed(select('case'),KEYS,'key');pairs=keyed(select('pair'),[x[0] for x in PAIRS],'pair')
        for c in cases.values():audit_case(c)
        for key,kind,a,b in PAIRS:
            row=pairs[key];require((row['kind'],row['left'],row['right'])==(kind,a,b),'declared pair changed')
            audit_pair(row,cases[a],cases[b],kind)
        repeats=keyed(select('repeat'),('lex.black','role.base'),'key');require(all(x['exact'] is True for x in repeats.values()),'inexact repeat')
        p=panels[scope];require(p['exact_restore'] is True and p['full_vocab']==50257,'full panel restoration mismatch')
        for k in ('exact_eos','first_correct','eventful_first'):
            field='eventful' if k=='eventful_first' else k
            require(p['counts'][k]==sum(c[field] for c in cases.values()),'panel native count mismatch')
        require(p['layer_summary']==summarize_distances(list(pairs.values()),STAGES),'layer summary mismatch')
        for name,same,diff in TRIPLETS:
            for s in STAGES:
                x,y=pairs[same]['layers'][s],pairs[diff]['layers'][s];a,b=x['relative_l2'],y['relative_l2'];m=p['matched_ordering'][name][s]
                require(m['available'] is (a is not None and b is not None),'matched triplet availability mismatch')
                if a is not None and b is not None:
                    require(math.isclose(m['margin'],b-a,abs_tol=1e-10) and m['ordered'] is (b>a),'matched triplet ordering mismatch')
        pl[scope]=p['counts']
    train=[x for x in r if x['stage']=='A_train'];require([x['wave'] for x in train]==[1,2,3] and all(x['pairs']==12 and x['ticks']>0 for x in train),'physical A training schedule mismatch')
    a0=keyed([x for x in r if x['stage']=='acquisition_case' and x['state']=='fresh'],A_KEYS,'key')
    a1=keyed([x for x in r if x['stage']=='acquisition_case' and x['state']=='post_A_presentations'],A_KEYS,'key')
    gate=one(r,'A_gate');held={k for k in A_KEYS if 'heldout' in k and a1[k]['exact'] and not a0[k]['exact']}
    require(gate['total']==8 and gate['exact']==sum(x['exact'] for x in a1.values()) and set(gate['new_heldout'])==held
             and gate['qualified'] is (gate['exact']==8 and bool(held)),'A gate mismatch')
    for state in ('fresh','post_A_presentations'):
        for d in keyed([x for x in r if x['stage']=='mode_delta' and x['state']==state],KEYS,'key').values():
            require(d['same_origin'] is True and d['layers']['raw_prompt']['exact'] is True,'mode intervention altered raw input or origin')
            for s in STAGES:audit_distance(d['layers'][s],d['old_event'] and d['new_event'] if s=='decoder_read' else True)
    for mode in ('native','consistent'):
        for d in keyed([x for x in r if x['stage']=='state_delta' and x['mode']==mode],KEYS,'key').values():
            for s in STAGES:audit_distance(d['layers'][s],d['old_event'] and d['new_event'] if s=='decoder_read' else True)
    return dict(status='complete_aggregate_evidence_audit',panels=pl,A_gate=gate,stage_counts=dict(stages),
                source=start['source'],no_raw_vector_reconstruction=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('logs',nargs='+',type=Path);args=p.parse_args()
    rows=[r for path in args.logs for r in parse(path.read_text(encoding='utf-8'))]
    print(json.dumps(audit(rows),indent=2,sort_keys=True,allow_nan=False))
