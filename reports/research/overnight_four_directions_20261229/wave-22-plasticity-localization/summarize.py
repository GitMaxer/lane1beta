"""Summarize actual native W-only transplant and explicit learning-scope receipts."""
import collections,json,statistics,sys
from pathlib import Path
import numpy as np

def count(seq):return dict(collections.Counter(seq))
def stats(qs):
 return dict(n=len(qs),complete=sum(q['byte_complete'] for q in qs),strict_correct=sum(q['byte_complete'] and q['provenance']['all_positions_supported'] for q in qs),source_correct=sum(q['expected_owner'] is not None and q['lease_owner']==q['expected_owner'] for q in qs),source_any=sum(q['lease_owner'] is not None for q in qs),nonempty=sum(bool(q['epistemic']['selected_surface_token_ids']) for q in qs),first_correct=sum(bool(q['expected'] and q['decoder'] and q['expected'][0]==q['decoder'][0]) for q in qs),eos=sum(q['observed_eos'] for q in qs),negative_heads=sum(bool(e['head']) for q in qs if q['kind']=='negative' for d in q['distributions'] for e in d['evidence']),finish=count(q['epistemic']['generation_finish_reason'] for q in qs),ticks=sum(q['ticks'] for q in qs),vocab_checks=sum(len(q['distributions']) for q in qs))
def find_source(q):return [z for z in q['events'] if z['phase']=='source']
def source_equal(a,b):
 x=find_source(a);y=find_source(b);return len(x)==len(y)==2 and all(all(z[k]==w[k] for k in ('input','ec','dg','ca3','context','mesh')) for z,w in zip(x,y)) and a['prep_stats']==b['prep_stats'] and a['history']==b['history']
def pair_stats(a,b):
 x={(q['i'],q['source_mode']):q for q in a['queries']};y={(q['i'],q['source_mode']):q for q in b['queries']};assert set(x)==set(y);rows=[]
 for k,q in x.items():
  p=y[k];d=q['distributions'][0];e=p['distributions'][0];u=np.asarray(d['read'],dtype=float);v=np.asarray(e['read'],dtype=float);c=float(u@v/(np.linalg.norm(u)*np.linalg.norm(v))) if np.linalg.norm(u)*np.linalg.norm(v)>0 else None
  rows.append(dict(mode=q['source_mode'],kind=q['kind'],source_equal=source_equal(q,p),owner_equal=q['lease_owner']==p['lease_owner'],input_equal=d['input']==e['input'],read_equal=d['read']==e['read'],read_cos=c,logits_equal=d['full_logit_sha']==e['full_logit_sha'],argmax_equal=d['decision_argmax']==e['decision_argmax'],decoder_equal=q['decoder']==p['decoder'],correct_a=q['byte_complete'],correct_b=p['byte_complete']))
 def agg(seq):return dict(n=len(seq),**{k:sum(z[k] for z in seq) for k in ('source_equal','owner_equal','input_equal','read_equal','logits_equal','argmax_equal','decoder_equal','correct_a','correct_b')},read_cos_median=statistics.median([z['read_cos'] for z in seq if z['read_cos'] is not None]) if any(z['read_cos'] is not None for z in seq) else None)
 return dict(all=agg(rows),known=agg([r for r in rows if r['kind']=='known']),off=agg([r for r in rows if r['mode']=='off']),factor=agg([r for r in rows if r['mode']=='factor']))

def get(r):
 t=r['training'];rec=t['native_learning'];score=[z for z in rec if z['loss_status']=='scored'];s={k:r[k] for k in ('seed','arm','mode','training_ticks','physical_ticks','sll','verified_owners','public_calls','teacher_calls','writer_ticks','role_training_ticks','missing_donors')}
 s.update(flags=t['flags'],single_encoder_freeze=t.get('single_encoder_freeze'),new_sll=sum(x['sll'] for x in t['lessons']),scored=len(score),eventless=sum(x['loss_status']=='eventless' for x in rec),projector_updates=len(t['updates']),native_receivers={k:sum(z[k] or 0 for z in score) for k in ('router_rows','router_ticks','temporal_delta','mesh_encoder_delta','mesh_delta','projector_delta','mesh_credit_ticks')},apical_nonzero=sum(any(float(v)>0 for v in (z['apical_error'] or {}).values()) for z in score),modulator_means={k:statistics.mean(z['modulators'][k] for z in score if k in z['modulators']) if any(k in z['modulators'] for z in score) else None for k in ('ach','ne','da','da_phasic','ht','f_mod')},pre_state=r['pre_state'],post_state=r['post_state'],state_changed={k:r['pre_state'][k]!=r['post_state'][k] for k in r['pre_state']})
 s['panels']={}
 for p in r['panels']:
  m={}
  for mode in ('off','factor'):
   a=[q for q in p['queries'] if q['source_mode']==mode];m[mode]={k:stats([q for q in a if q['context_kind']==k]) for k in ('train_source','heldout_form','lexical')};m[mode]['known_all']=stats([q for q in a if q['kind']=='known']);m[mode]['negative_all']=stats([q for q in a if q['kind']=='negative'])
  s['panels'][p['donor']]=dict(W=p['donor_sha'],oldlex=sum(z['complete'] for z in p['controls']),oldlex_n=len(p['controls']),modes=m)
 own=next(p for p in r['panels'] if p['donor']==r['arm']);s['W_only_pairs']={p['donor']:pair_stats(own,p) for p in r['panels'] if p['donor']!=r['arm']}
 return s

def excerpt(r):
 out=[]
 for p in r['panels']:
  for q in p['queries']:
   if q['i']!=3 or q['source_mode']!='factor':continue
   d=q['distributions'][0];out.append(dict(donor=p['donor'],W=p['donor_sha'],mode=q['source_mode'],source=q['source'],history=q['history'],expected_owner=q['expected_owner'],owner=q['lease_owner'],source_prep=q['prep_stats'],first_input=d['input'],first_read_sha=__import__('hashlib').sha256(np.asarray(d['read'],dtype=np.float32).tobytes()).hexdigest(),first_logits_sha=d['full_logit_sha'],first_argmax=d['decision_argmax'],decoder=q['decoder'],byte_complete=q['byte_complete'],proof=q['provenance']['output']))
 return dict(queries=out,receivers=r['training']['native_learning'][:2],pre_state=r['pre_state'],post_state=r['post_state'])

if __name__=='__main__':
 p=Path(sys.argv[1]);files=sorted(p.glob('drift_*.json'));rows={};full={};e={}
 for f in files:
  z=json.loads(f.read_text());assert z['source']=='4aa429014f4a06ddc96b5140081389e98d477b6b' and z['runtime_source_sha256']=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71';r=z['result'];rows[f.stem]=get(r);full[f.stem]=r;e[f.stem]=excerpt(r)
 cross={}
 for seed in sorted({s['seed'] for s in rows.values()}):
  a=full.get(f'drift_{seed}_off');b=full.get(f'drift_{seed}_factor');
  if a is None or b is None:continue
  for d in ('off','factor'):
   x=next((p for p in a['panels'] if p['donor']==d),None);y=next((p for p in b['panels'] if p['donor']==d),None)
   if x is None or y is None:continue
   assert x['donor_sha']==y['donor_sha'];cross[f'{seed}_{d}']=pair_stats(x,y)
 state_pairs={}
 for seed in sorted({s['seed'] for s in rows.values()}):
  a=full.get(f'drift_{seed}_factor')
  if a is None:continue
  for n,b in full.items():
   if b['seed']!=seed or b['arm']=='factor':continue
   for d in ('off','factor'):
    x=next((p for p in a['panels'] if p['donor']==d),None);y=next((p for p in b['panels'] if p['donor']==d),None)
    if x is None or y is None:continue
    assert x['donor_sha']==y['donor_sha'];state_pairs[f'{seed}_factor_vs_{b["arm"]}_W_{d}']=pair_stats(x,y)
 totals={k:sum(r[k] for r in rows.values()) for k in ('training_ticks','physical_ticks','sll','verified_owners','public_calls','teacher_calls','role_training_ticks','new_sll','projector_updates')}
 (p/'summary.json').write_text(json.dumps(dict(runs=rows,totals=totals,same_W_across_states=cross,same_W_factor_vs_other_states=state_pairs),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');(p/'summary_totals.json').write_text(json.dumps(dict(totals=totals,runs=list(rows)),ensure_ascii=False,indent=2)+'\n');(p/'summary_seed193.json').write_text(json.dumps({k:v for k,v in rows.items() if v['seed']==193},ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');(p/'summary_seed194.json').write_text(json.dumps({k:v for k,v in rows.items() if v['seed']==194},ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');(p/'summary_cross.json').write_text(json.dumps(dict(same_W_across_states=cross,same_W_factor_vs_other_states=state_pairs),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');(p/'evidence_excerpt.json').write_text(json.dumps(e,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 print('totals',totals)
 for n,s in rows.items():
  print(n,'train',s['role_training_ticks'],'SLL',s['new_sll'],'missing',s['missing_donors'],'receivers',s['native_receivers'],'apical',s['apical_nonzero'],'mods',s['modulator_means'])
  for d,p in s['panels'].items():print(d,'lex',p['oldlex'],{mode:{kind:(x['complete'],x['n'],x['first_correct'],x['strict_correct'],x['nonempty']) for kind,x in m.items()} for mode,m in p['modes'].items()})
  print('W pairs',s['W_only_pairs'])
 print('same W across states',cross);print('same W factor vs other states',state_pairs)
