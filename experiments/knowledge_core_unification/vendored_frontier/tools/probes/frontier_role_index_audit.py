"""Independent aggregate-only audit for both Frontier 03.2 native jobs.

Does not import torch, run the organism, infer hidden vectors, or authorize
installation. A missing/failed job never becomes a cross-seed pass.
"""
from __future__ import annotations
import argparse,json,math
from collections import Counter
from pathlib import Path
from tools.probes.frontier_geometry_audit import (KEYS,PAIRS,TRIPLETS,A_KEYS,STAGES,
    require,one,keyed,audit_distance,audit_pair,finite_nonneg)
from tools.probes.frontier_geometry_contract import summarize_distances

ARMS=('stock','order','query','joint','early_query')
PIN='7a30b5f6a17fd754ae465d53cf2972f32e7eccf7'
FOCUS=('role_question','near_identity')
VKEYS=tuple(k for k in KEYS if k in ('role.base','role.swap','role.question','role.para','near.base','near.question'))+(
    'held.role.base','held.role.swap','held.role.question','held.role.para','held.near.base','held.near.question')
VPAIRS=tuple(p for p in PAIRS if p[0] in ('role_assignment','role_question','role_paraphrase','near_identity'))+(
    ('held_role_assignment','different','held.role.base','held.role.swap'),('held_role_question','different','held.role.base','held.role.question'),
    ('held_role_paraphrase','same','held.role.base','held.role.para'),('held_near_identity','different','held.near.base','held.near.question'))
VTRIPLETS=(('role.base','role_paraphrase','role_assignment'),('role.question','role_paraphrase','role_question'),
    ('held.role.base','held_role_paraphrase','held_role_assignment'),('held.role.question','held_role_paraphrase','held_role_question'))


def parse(text):
    rows=[];marker='FRONTIER032 '
    for line in text.splitlines():
        i=line.find(marker+'{')
        if i>=0:
            row,_=json.JSONDecoder().raw_decode(line[i+len(marker):]);rows.append(row)
    return rows


def audit_receipt(r,arm):
    n=r['poles'];require(type(n) is int and 1<=n<=8,'invalid native pole count')
    require(len(r['early'])==len(r['early_pole_deltas'])==n,'missing selected pole receipts')
    require(type(r['question_available']) is bool and type(r['question_count']) is int and 0<=r['question_count']<=256,'invalid question trace')
    expected=n>1 and r['question_available'] and arm in ('query','joint','early_query')
    require((r['question_count']>0)==expected,'question trace enabled outside declared arm/gate')
    require(r['early_applied'] is any(x['applied'] for x in r['early']) and r['late_applied'] is r['late']['applied'],'wrong intervention flag')
    for x,d in list(zip(r['early'],r['early_pole_deltas']))+[(r['late'],r['late_query_delta'])]:
        audit_distance(d,True)
        require(type(x['applied']) is bool and finite_nonneg(x['residual_norm']) and finite_nonneg(x['base_cosine']), 'invalid tangent receipt')
        cap=.5 if x is r['late'] and arm=='joint' else .25
        require(x['residual_norm']<=cap+1e-9 and 1/math.sqrt(1+cap**2)-1e-9<=x['base_cosine']<=1.+1e-9,'bounded angle violated')
        if not x['applied']:require(d['exact'] is True,'inactive tangent changed native vector')
        # The Python blend may be nonzero but cast to fp32 can quantize it
        # away. Do not equate mathematically active with observed separation.
        require(math.isclose(d['norm_a'],d['norm_b'],rel_tol=1e-6,abs_tol=1e-8),'native norm preservation failed')
    if n==1 or arm=='stock':require(not r['early_applied'] and not r['late_applied'],'single/stock changed')
    if arm!='early_query':require(not r['early_applied'],'late arm changed preparation')
    if arm in ('early_query','stock'):require(not r['late_applied'],'early/stock changed aggregation')
    if not expected and arm in ('query','early_query'):require(not r['early_applied'] and not r['late_applied'],'no-question arm changed')


def audit_rank(r,event):
    require(type(event) is bool and r['eventful'] is event and r['full_vocabulary_count']==50257,'rank/event/vocab mismatch')
    if event:require(type(r['rank']) is int and 1<=r['rank']<=50257,'invalid real first rank')
    else:require(all(r.get(k) is None for k in ('nll','rank','margin')),'fake eventless rank')


def audit_case(r,old,arm):
    event=r['eventful'];norms=r['stage_norms'];audit_rank(r['first_rank'],event)
    require(set(norms)==set(STAGES) and all(finite_nonneg(norms[s]) for s in STAGES[:-1]),'missing geometry stage')
    require((finite_nonneg(norms['decoder_read']) and norms['decoder_read']>0) if event else norms['decoder_read'] is None,'eventless decoder geometry mismatch')
    ft=r['frame_ticks'];pt=r['first_physical_frames']
    require(bool(ft) and bool(pt) and pt==list(range(pt[0],pt[-1]+1)) and pt[-len(ft):]==ft,'incomplete physical clock suffix')
    d=r['decision_ids'];require(r['first_correct'] is bool(d and d[0]==r['target_id']),'raw first correctness mismatch')
    if r['exact_eos']:require(d==[r['target_id'],50256] and not r['eventless_decisions'],'invalid exact+EOS claim')
    require(isinstance(r['output'],str) and r['physical_ticks']>0,'missing raw response or physical time')
    ir=r['intervention'];audit_receipt(ir,arm)
    if old is None:
        require(r['stock_delta'] is None and r['selection_same_as_stock'] is None,'stock compared to invented origin');return
    require(r['selection_same_as_stock'] is True and r['target_id']==old['target_id'] and r['prompt']==old['prompt'],'same-owner pair mismatch')
    require(ir['native_pole_indices']==old['intervention']['native_pole_indices'] and ir['poles']==old['intervention']['poles'],'native selection mismatch')
    ds=r['stock_delta'];require(set(ds)==set(STAGES),'missing stock geometry comparison')
    for s in STAGES:audit_distance(ds[s],event and old['eventful'] if s=='decoder_read' else True)
    require(ds['raw_prompt']['exact'] is True,'raw sensory input changed')
    if arm!='early_query':require(ds['prepared_query']['exact'] is True,'late arm changed preparation')
    if not ir['early_applied'] and not ir['late_applied']:
        require(all(d['exact'] is True for d in ds.values() if d['available']) and all(r[k]==old[k] for k in ('eventful','decision_ids','exact_eos','physical_ticks','first_rank')),'inactive arm changed actual output')


def recalc_gate(stock,candidate,A,focus,gate):
    sc,sp,ss=stock;cc,cp,cs=candidate;out={}
    for k in focus:
        p=cp[k];d=p['layers']['decoder_read'];b=p['opposing_margin_bound']
        out[k]=dict(stock_exact_collision=sp[k]['layers']['decoder_read']['exact'] is True,
            eventful=d['available'],read_distance=d['relative_l2'],distinct=d['available'] and d['exact'] is False,
            practical=d['relative_l2'] is not None and d['relative_l2']>=.05,
            opposing_positive=b['available'] and b['minimum']>0,exact_both=cc[p['left']]['exact_eos'] and cc[p['right']]['exact_eos'])
    old=sum(m['decoder_read']['ordered'] is True for m in ss['matched_ordering'].values());new=sum(m['decoder_read']['ordered'] is True for m in cs['matched_ordering'].values())
    ctrl=dict(A_qualified=gate,A_exact=sum(x['exact'] for x in A.values()),A_total=len(A),
              complete_events=cs['counts']['eventful_first']==len(cc),no_correct_regression=all(not sc[k]['exact_eos'] or cc[k]['exact_eos'] for k in sc),
              strict_order_before=old,strict_order_after=new,strict_order_total=len(cs['matched_ordering']),
              exact_before=ss['counts']['exact_eos'],exact_after=cs['counts']['exact_eos'])
    local=bool(gate and ctrl['A_exact']==ctrl['A_total']==8 and ctrl['complete_events'] and ctrl['no_correct_regression']
               and new>old and all(v['practical'] and v['opposing_positive'] and v['exact_both'] for v in out.values()))
    return ctrl,out,local


def audit(rows,label):
    require(label in ('primary','validation'),'invalid label')
    keys,pairs,triplets,focus,seed=(KEYS,PAIRS,TRIPLETS,FOCUS,1885) if label=='primary' else (
        VKEYS,VPAIRS,VTRIPLETS,FOCUS+('held_role_question','held_near_identity'),1886)
    fx=one(rows,'fixture_result');require(fx['vocab']==32 and fx['exact_restore'] is True and set(fx['arms'])==set(ARMS),'incomplete native seam fixture')
    for arm,r in fx['arms'].items():audit_receipt(r,arm)
    st=one(rows,'start');require((st['label'],st['seed'],st['shape'],st['vocab'],st['arms'],st['gain'],st['pinned_main'],st['min_relative_separation'])==(label,seed,[4,256],50257,list(ARMS),.25,PIN,.05),'changed design identity')
    require((st['cases'],st['pair_count'],st['matched_count'])==(len(keys),len(pairs),len(triplets)),'changed planned denominators')
    require(st['source']['source_checkout_tracked_dirty'] is False and bool(st['source']['source_checkout_sha']),'unqualified source')
    end=one(rows,'summary');require(end['status']=='actual_native_role_index_complete' and end['label']==label and end['seed']==seed and end['exact_restore'] is True and end['source_main']==PIN and end['no_install'] is True and end['raw_vectors_published'] is False,'incomplete native job')
    counts=Counter(r['stage'] for r in rows)
    expected=dict(case=5*len(keys),pair=5*len(pairs),panel=5,repeat=10,A_case=48,A_panel=6,A_train=3,candidate_gate=4,fixture_result=1,start=1,A_gate=1,baseline_reproduction=1,summary=1)
    require(counts==expected,'missing/duplicate experiment rows')
    require((end['arms'],end['cases'],end['pairs'],end['repeats'],end['A_controls'])==(5,expected['case'],expected['pair'],10,48),'summary denominator mismatch')
    panels={};A={};ap={}
    for phase,arm in [('fresh','stock')]+[('post_A',a) for a in ARMS]:
        s=[r for r in rows if r.get('phase')==phase and r.get('arm')==arm]
        a=keyed([r for r in s if r['stage']=='A_case'],A_KEYS,'key');p=one(s,'A_panel')
        for k,r in a.items():
            audit_receipt(r['intervention'],arm);rank=r['first_rank'];audit_rank(rank,rank['eventful'])
            target=2042 if k.endswith('black') else 2330
            require(r['first_correct'] is bool(r['decision_ids'] and r['decision_ids'][0]==target),'A correctness mismatch')
            if r['exact']:require(r['decision_ids']==[target,50256] and not r['eventless'],'A exact+EOS without raw evidence')
            if phase=='post_A' and arm!='stock' and not r['intervention']['early_applied'] and not r['intervention']['late_applied']:
                old=A[('post_A','stock')][k];require(all(r[i]==old[i] for i in ('decision_ids','exact','physical_ticks','first_rank')),'inactive A control differs')
        require(p['total']==8 and p['exact']==sum(r['exact'] for r in a.values()) and p['eventless']==sum(r['eventless'] for r in a.values()) and p['exact_restore'] is True,'A panel inconsistency')
        A[(phase,arm)]=a;ap[phase+'/'+arm]=p['exact']
    g=one(rows,'A_gate');held={k for k in A_KEYS if 'heldout' in k and A[('post_A','stock')][k]['exact'] and not A[('fresh','stock')][k]['exact']}
    require(g['total']==8 and g['exact']==ap['post_A/stock'] and set(g['new_heldout'])==held and g['qualified'] is (g['exact']==8 and bool(held)) and end['A_gate'] is g['qualified'],'A acquisition gate mismatch')
    train=[x for x in rows if x['stage']=='A_train'];require([x['wave'] for x in train]==[1,2,3] and all(x['pairs']==12 and x['ticks']>0 for x in train),'physical training schedule mismatch')
    for arm in ARMS:
        scope=label+'/'+arm;s=[r for r in rows if r.get('scope')==scope]
        cs=keyed([r for r in s if r['stage']=='case'],keys,'key');ps=keyed([r for r in s if r['stage']=='pair'],[x[0] for x in pairs],'pair');p=one(s,'panel')
        for key,r in cs.items():audit_case(r,None if arm=='stock' else panels['stock'][0][key],arm)
        for k,kind,a,b in pairs:
            q=ps[k];require((q['kind'],q['left'],q['right'])==(kind,a,b),'changed fixed pair');audit_pair(q,cs[a],cs[b],kind)
        rs=keyed([r for r in s if r['stage']=='repeat'],(keys[0],keys[4]),'key');require(all(r['exact'] is True for r in rs.values()),'inexact native repeat')
        pl=p['counts'];require(p['exact_restore'] is True and p['full_vocab']==50257 and pl['cases']==len(cs),'panel owner/vocab failure')
        for k,f in [('first_correct','first_correct'),('exact_eos','exact_eos'),('eventful_first','eventful')]:require(pl[k]==sum(r[f] for r in cs.values()),'panel behavioral count mismatch')
        for e in ('early','late'):require(pl['active_'+e]==sum(r['intervention'][e+'_applied'] for r in cs.values()),'panel intervention count mismatch')
        require(p['layers']==summarize_distances(list(ps.values()),STAGES),'panel geometry summary mismatch')
        for n,same,diff in triplets:
            for k in STAGES:
                a,b=ps[same]['layers'][k]['relative_l2'],ps[diff]['layers'][k]['relative_l2'];m=p['matched_ordering'][n][k]
                require(m['available'] is (a is not None and b is not None),'matched ordering availability mismatch')
                if a is not None and b is not None:require(math.isclose(m['margin'],b-a,abs_tol=1e-10) and m['ordered'] is (b>a),'matched ordering mismatch')
        panels[arm]=(cs,ps,p)
    base=one(rows,'baseline_reproduction');stockpairs=panels['stock'][1]
    reproduced=all(stockpairs[k]['layers']['decoder_read']['exact'] is True for k in FOCUS) if label=='primary' else None
    require(base['exact_prior_pair_collisions'] is reproduced and end['prior_collisions_reproduced'] is reproduced,'baseline reproduction mismatch')
    require(set(base['stock_collision_pairs'])=={k for k,p in stockpairs.items() if p['kind']=='different' and p['layers']['decoder_read']['exact'] is True},'stock collision count mismatch')
    gs=keyed([r for r in rows if r['stage']=='candidate_gate'],ARMS[1:],'arm');local={}
    for arm,r in gs.items():
        c,f,l=recalc_gate(panels['stock'],panels[arm],A[('post_A',arm)],focus,g['qualified']);require((r['controls'],r['contrasts'],r['local_gate'],r['install_authorized'])==(c,f,l,False),'candidate gate inconsistent with reported measurements');local[arm]=l
    require(end['local_gates']==local,'terminal local gate mismatch')
    return dict(status='complete_aggregate_native_job_audit',label=label,seed=seed,source=st['source'],stage_counts=dict(counts),A=g,A_counts=ap,
        reproduced=reproduced,panels={a:p[2]['counts'] for a,p in panels.items()},gates=gs,local_gates=local,no_install=True)


def cross(primary,validation):
    require(primary['label']=='primary' and validation['label']=='validation' and primary['seed']!=validation['seed'],'independent jobs required')
    require(primary['status']==validation['status']=='complete_aggregate_native_job_audit','incomplete native job')
    for k in ('source_checkout_sha','runtime_source_sha256','diagnostic_source_sha256'):
        require(primary['source'][k]==validation['source'][k],'source identity disagreement across independent jobs')
    return dict(status='complete_cross_seed_aggregate_audit',primary=primary,validation=validation,
        eligible_further_research={a:primary['reproduced'] is True and primary['local_gates'][a] and validation['local_gates'][a] for a in ARMS[1:]},install_authorized=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('primary',type=Path);p.add_argument('validation',type=Path,nargs='?');p.add_argument('--label',choices=('primary','validation'),default='primary');a=p.parse_args()
    r=audit(parse(a.primary.read_text()),a.label)
    if a.validation:r=cross(r,audit(parse(a.validation.read_text()),'validation'))
    print(json.dumps(r,sort_keys=True,indent=2,allow_nan=False))
