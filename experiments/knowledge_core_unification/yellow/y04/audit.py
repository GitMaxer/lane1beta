#!/usr/bin/env python3
"""Independent actual contextual acquisition/retention receipt audit."""
from __future__ import annotations
import argparse,base64,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from y02_audit import req,sha,physical,sel,apical,check_nested

EOS=50256
MODES=('factorized','raw','sham','off')

def audit(path):
    blob=Path(path).read_bytes();rows=[json.loads(line)for line in blob.splitlines()]
    start,end=rows[0],rows[-1];req(start['stage']=='start'and end['stage']=='terminal','raw endpoint inventory')
    if end['status']!='COMPLETE':return dict(status='NOT_QUALIFIED',seed=end['seed'],mode=end['mode'],raw_sha256=sha(blob),raw_bytes=len(blob),terminal=end,stage_counts=dict(Counter(r['stage']for r in rows)))
    req(start['seed']==end['seed']and start['seed']in (2971,2999)and start['mode']==end['mode']and start['mode']in MODES,'fixed arm')
    d=start['design'];req(len(d['groups'])==4 and len(d['train_a'])==len(d['held_a'])==8 and len(d['train_b'])==len(d['held_b'])==4,'fixed source schedule')
    decl={r['source_id']:r for r in start['source_declaration']};cases={r['key']:r for r in start['cases']};req(len(decl)==len(cases)==27,'source inventory')
    for g in d['groups']:
        partner_roles={g['anchor_role'],g['answer_role']};req(len(partner_roles)==2 and len(set(g['partners']))==3,'distinct anchor and answer roles')
        for keys in ('A_train','A_held','B_train','B_held'):
            for i,k in enumerate(g[keys]):
                row=decl[k];bindings={o['role']:o['literal']for o in row['occurrences']};partner=g['partners'][i if keys.startswith('A')else 2]
                req(row['requested_role']==g['anchor_role'] and bindings[g['anchor_role']]==g['anchor'] and bindings[g['answer_role']]==partner==cases[k]['response'],'independent declared anchor versus target')
    anchors={x['tag']:x for x in rows if x['stage']=='anchor'};req(anchors['pre-A']['owner']==start['owner']and anchors['pre-A']['physical_clock']==0,'pristine owner')
    for wave in (1,2,3):req(anchors[f'A-wave-{wave}']['physical_clock']==wave*160 and len(anchors[f'A-wave-{wave}']['rows'])==4,'A physical budget/stable anchor count')
    aresult=next(r for r in rows if r['stage']=='A_result');began_b=end['B_started'];req(began_b==aresult['B_gate']and end['physical_train_ticks']==(640 if began_b else 480),'preregistered B gate/budget')
    if began_b:
        req(anchors['B-wave-4']['physical_clock']==560 and anchors['B-wave-5']['physical_clock']==640 and len(anchors['post-B']['rows'])==4,'B stable anchor count')
    writes=[r for r in rows if r['stage']=='scoped_ca3_write'];traces=[r for r in rows if r['stage']=='scoped_native_trace'];actual=[r for r in rows if r['stage']=='ca3_write'];training=[r for r in rows if r['stage']=='training']
    req(len(writes)==len(traces)==len(actual)==(64 if began_b else 48)and len(training)==(5 if began_b else 3),'actual scoped writer inventory')
    for q,t,v in zip(writes,traces,actual):
        req(q['source']==t['source']==v['key']and q['row']==t['row']==v['selected']and q['input_stimulus_ids']==v['stimulus_ids'] and q['training_response_content_ids']==v['response_content_ids'],'actual scoped/source native write join')
    req(all(a['bank_after']==b['bank_before']for a,b in zip(writes,writes[1:])),'native bank chain')
    req(sum(r['physical_ticks']for r in training)==end['physical_train_ticks'] and all(r['expected_positions']==2*len(r['lessons']) and r['scored']+r['eventless']==r['expected_positions']for r in training),'native teacher schedule')
    req(sum(r['admission']=='APPEND'for r in writes)==4 and len({tuple(r['key'])for r in writes})==4,'unchanged stable row identity')
    panels={(x['tag'],x['key']):x for x in rows if x['stage']=='panel'}
    inv={'pre-A':d['held_a'],'post-A-train':d['train_a'],'post-A-held':d['held_a'],'post-A-negative':d['negative']}
    if began_b:inv.update({'pre-B':d['held_b'],'post-B-A':d['held_a'],'post-B-B':d['held_b']})
    req(set(panels)=={(tag,k)for tag,keys in inv.items()for k in keys} and len(panels)==sum(r['stage']=='panel'for r in rows),'fixed paired panel')
    metrics=defaultdict(Counter);arrays=0;score_count=0;apical_status=Counter();target_eos=defaultdict(list)
    for (tag,k),r in panels.items():
        checkpoint=anchors['pre-A'if tag=='pre-A'else'post-B'if tag.startswith('post-B')else'post-A']
        req(r['owner_after']==checkpoint['owner']and r['sidecar_after']==checkpoint['sidecar'],'same-owner post evaluation')
        p=physical(r);req(len(p)==r['actual']['physical_ticks']and len(r['ranks'])==len(r['receipts']) and 1<=len(r['ranks'])<=2,'actual clocks and outcome count')
        arrays+=check_nested(r['events'])+check_nested(r['scoped']);metrics[tag]['physical_ticks']+=len(p)
        for rank,rec in zip(r['ranks'],r['receipts']):
            b=base64.b64decode(rank['score_f32_b64'],validate=True);s=np.frombuffer(b,dtype='<f4');req(sha(b)==rank['score_f32_sha256']and len(s)==50257 and rank['full_vocabulary_count']==50257 and np.isfinite(s).all()and int(np.argmax(s))==rec['argmax'],'full native vocabulary score/winner')
            score_count+=1;metrics[tag]['eventful_decisions']+=int(rank['eventful'])
            if rank['position']==0 and rank['eventful']and r['expected']:
                target_eos[tag].append(float(s[r['expected'][0]]-s[EOS]))
        expected=list(cases[k]['response_ids'])+[EOS]if cases[k]['response']is not None else None
        req(r['expected']==expected,'expected original external BPE truth')
        exact=(r['actual']['decision_ids']==expected and r['actual']['learned_eos']and r['actual']['eventless_decisions']==0 and r['actual']['observed_output'].strip()==cases[k]['response'])if expected else None
        req(r['exact']==exact,'exact native free answer/EOS metric');metrics[tag]['cases']+=1;metrics[tag]['exact']+=int(exact is True);metrics[tag]['initial_eventful']+=int(r['ranks'][0]['eventful'])
        sr=sel(r);metrics[tag]['authority']+=int(bool(sr));metrics[tag]['transport_applied']+=sum(e.get('applied',False)for e in r['scoped']if e['stage']=='context_transport')
        if tag in ('pre-A','post-A-negative'):req(not sr and not apical(r),'false unknown/cold authority')
        if sr:
            for ap in apical(r):req(ap['row']==sr[0]['row'],'explicit same-row apical trace');apical_status[ap['trace_status']]+=1
    gained=[k for k in d['held_a']if panels['pre-A',k]['exact']is False and panels['pre-A',k]['ranks'][0]['eventful']and panels['post-A-held',k]['exact']is True]
    pairs=[g['A_held']for g in d['groups']if all(k in gained for k in g['A_held'])]
    req(aresult['gained']==gained and aresult['paired_acquired']==pairs and aresult['B_gate']==bool(pairs) and aresult['held_exact']==metrics['post-A-held']['exact'] and aresult['train_exact']==metrics['post-A-train']['exact'],'independent acquired pair gate')
    expression=Counter();content_margins=[];eos_margins=[];pair_rows=[]
    held_scores={}
    for k in d['held_a']:
        h=panels['post-A-held',k];r=h['ranks'][0];s=np.frombuffer(base64.b64decode(r['score_f32_b64'],validate=True),dtype='<f4');target=h['expected'][0];other=s.copy();other[EOS]=-np.inf;comp=other.copy();comp[target]=-np.inf
        expression['held_eventful']+=int(r['eventful']);expression['onset_exact']+=int(r['eventful']and int(np.argmax(s))==target);expression['content_top_without_eos_diagnostic']+=int(r['eventful']and int(np.argmax(other))==target);expression['native_eos_winner']+=int(r['eventful']and int(np.argmax(s))==EOS)
        content_margins.append(float(s[target]-np.max(comp)));eos_margins.append(float(s[target]-s[EOS]));held_scores[k]=s
    for g in d['groups']:
        a,b=g['A_held'];x,y=panels['post-A-held',a],panels['post-A-held',b];pair_rows.append(dict(keys=[a,b],distinct_read=x['ranks'][0]['feature_sha256']!=y['ranks'][0]['feature_sha256'],distinct_scores=x['ranks'][0]['score_f32_sha256']!=y['ranks'][0]['score_f32_sha256']))
        expression['distinct_context_read_pairs']+=int(pair_rows[-1]['distinct_read']);expression['distinct_context_score_pairs']+=int(pair_rows[-1]['distinct_scores'])
        for a,b in zip(g['A_train'],g['A_held']):
            x,y=panels['post-A-train',a],panels['post-A-held',b];expression['exact_wrapper_read_pairs']+=int(x['ranks'][0]['feature_sha256']==y['ranks'][0]['feature_sha256']);expression['exact_wrapper_score_pairs']+=int(x['ranks'][0]['score_f32_sha256']==y['ranks'][0]['score_f32_sha256'])
    expression=dict(expression,mean_target_other_content_margin=float(np.mean(content_margins)),mean_target_eos_margin=float(np.mean(eos_margins)),context_pairs=pair_rows,diagnostic_not_inference_mask=True)
    br=None
    if began_b:
        br=next(r for r in rows if r['stage']=='B_result')
        req(br['old_acquired_retained']==sum(panels['post-B-A',k]['exact']is True for k in gained)and br['old_pairs_retained']==sum(all(panels['post-B-A',k]['exact']is True for k in pair)for pair in pairs),'actual B retention')
    baseline=dict(owner=start['owner'],cases=start['cases'],pre=[dict(key=k,raw=panels['pre-A',k]['actual']['decision_ids'],scores=[r['score_f32_sha256']for r in panels['pre-A',k]['ranks']],ticks=panels['pre-A',k]['actual']['physical_ticks'])for k in d['held_a']]);baseline_sha=sha(json.dumps(baseline,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    waves={};current=Counter()
    for r in rows:
        if r['stage']=='context_transport':current['transport_applied']+=int(r['applied']);current['transport_events']+=1
        if r['stage']=='factorization':current['factor_captures']+=1
        if r['stage']=='training':current['scored_teacher_positions']+=r['scored'];current['eventless_teacher_positions']+=r['eventless']
        if r['stage']=='anchor':waves[r['tag']]=dict(current);current.clear()
    return dict(status='INDEPENDENT_NATIVE_ACQUISITION_AUDIT_PASS',seed=start['seed'],mode=start['mode'],raw_sha256=sha(blob),raw_bytes=len(blob),baseline_sha256=baseline_sha,physical_train_ticks=end['physical_train_ticks'],writes=len(writes),trace_status=dict(Counter(r['status']for r in traces)),apical_status=dict(apical_status),tensor_receipts=arrays,full_score_vectors=score_count,metrics={k:dict(v)for k,v in metrics.items()},mean_target_eos={k:float(np.mean(v))for k,v in target_eos.items()},waves=waves,expression=expression,A_result=aresult,B_result=br,execution_permitted=False,release_permitted=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();result=audit(a.raw)
    with a.out.open('x')as f:json.dump(result,f,sort_keys=True,indent=2);f.write('\n')
    print(result['status'],result['seed'],result['mode'],result.get('A_result'),result.get('terminal'))
if __name__=='__main__':main()
