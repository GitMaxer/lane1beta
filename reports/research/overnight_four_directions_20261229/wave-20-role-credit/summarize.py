"""Summarize actual native local credit and free behavior, without conflating owner and decoder."""
import collections,json,statistics,sys
from pathlib import Path

def count(x):return dict(collections.Counter(x))
def stat(qs):
 return dict(n=len(qs),complete=sum(q['byte_complete'] for q in qs),strict_correct=sum(q['byte_complete'] and q['provenance']['all_positions_supported'] for q in qs),source_correct=sum(q['expected_owner'] is not None and q['lease_owner']==q['expected_owner'] for q in qs),source_any=sum(q['lease_owner'] is not None for q in qs),nonempty=sum(bool(q['epistemic']['selected_surface_token_ids']) for q in qs),first_correct=sum(bool(q['expected'] and q['decoder'] and q['expected'][0]==q['decoder'][0]) for q in qs),eos=sum(q['observed_eos'] for q in qs),negative_heads=sum(bool(e['head']) for q in qs if q['kind']=='negative' for d in q['distributions'] for e in d['evidence']),finish=count(q['epistemic']['generation_finish_reason'] for q in qs),ticks=sum(q['ticks'] for q in qs),vocab_checks=sum(len(q['distributions']) for q in qs))
def get(r):
 t=r['training'];u=t['updates'];ls=t['lessons'];m=[a for x in u for a in x['anchor_margins']];pr=[x['projection'] for x in u if x['projection'].get('applied')];s={k:r[k] for k in ('seed','arm','training_ticks','physical_ticks','sll','verified_owners','public_calls','teacher_calls','writer_ticks','role_training_ticks')}
 s.update(lessons=len(ls),new_sll=sum(x['sll'] for x in ls),observed_local_updates=len(u),learning_status=count(x['status'] for x in ls),training_eventless=sum(x['eventless'] or 0 for x in ls),training_recovered=sum(x['recovered'] or 0 for x in ls),projection_applied=len(pr),projection_rank=[x.get('rank') for x in pr],delta_norm=t['delta_norm'],changed_W=t['projector_before']!=t['projector_after'],anchor_margin_deltas=dict(mean=statistics.mean([z['after']-z['before'] for z in m]) if m else None,min=min((z['after']-z['before'] for z in m),default=None),max=max((z['after']-z['before'] for z in m),default=None),negative=sum(z['after']<z['before']-1e-6 for z in m),observations=len(m)),projected_abs_overlap_mean=statistics.mean(abs(z['projected_overlap']) for z in m) if m else None,raw_abs_overlap_mean=statistics.mean(abs(z['overlap']) for z in m) if m else None,old_lexical_controls=sum(x['complete'] for x in r['controls']),old_lexical_controls_n=len(r['controls']))
 s['stages']={stage:{k:stat([q for q in r[stage] if q['context_kind']==k]) for k in sorted({q['context_kind'] for q in r[stage]})} for stage in ('before','after')}
 for stage in ('before','after'):
  s['stages'][stage]['known_all']=stat([q for q in r[stage] if q['kind']=='known']);s['stages'][stage]['negative_all']=stat([q for q in r[stage] if q['kind']=='negative'])
 return s

def excerpt(r):
 z=[]
 for stage in ('before','after'):
  for q in r[stage]:
   if q['i'] not in (0,1,3,4,6,9,10):continue
   z.append(dict(stage=stage,i=q['i'],kind=q['context_kind'],source=q['source'],expected_owner=q['expected_owner'],owner=q['lease_owner'],expected=q['expected'],decoder=q['decoder'],byte_complete=q['byte_complete'],provenance=q['provenance']['output'],finish=q['epistemic']['generation_finish_reason'],distributions=[dict(pos=d['pos'],prefix=d['prefix'],before=d['before'],after=d['after'],vocab_size=d['vocab_size'],argmax=d['decision_argmax'],hash=d['full_logit_sha'],input=d['input'],spikes=d['spikes'],winners=d['winners'],head=[e['head'] for e in d['evidence']]) for d in q['distributions']]))
 return dict(queries=z,updates=[{k:v for k,v in x.items() if k!='anchor_margins'} for x in r['training']['updates'][:6]],first_update_anchor_margins=r['training']['updates'][0]['anchor_margins'] if r['training']['updates'] else [])

if __name__=='__main__':
 p=Path(sys.argv[1]);fs=sorted(p.glob('credit_*.json'));rows={};e={}
 for f in fs:
  r=json.loads(f.read_text());assert r['source']=='4aa429014f4a06ddc96b5140081389e98d477b6b';r=r['result'];rows[f.stem]=get(r);e[f.stem]=excerpt(r)
 totals={k:sum(r[k] for r in rows.values()) for k in ('training_ticks','physical_ticks','sll','verified_owners','public_calls','teacher_calls','role_training_ticks','new_sll','observed_local_updates')}
 (p/'summary.json').write_text(json.dumps(dict(runs=rows,totals=totals),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');(p/'evidence_excerpt.json').write_text(json.dumps(e,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 print('totals',totals)
 for n,s in rows.items():
  print(n,'train',s['new_sll'],'updates',s['observed_local_updates'],'eventless',s['training_eventless'],'lexical controls',s['old_lexical_controls'],'projection',s['projection_applied'], 'anchor margin',s['anchor_margin_deltas'])
  for k in ('before','after'):
   print(k,{g:(x['complete'],x['n'],x['first_correct'],x['strict_correct'],x['nonempty'],x['source_correct']) for g,x in s['stages'][k].items()})
