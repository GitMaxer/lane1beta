"""Audit actual training cue lineage and prior native row reproduction."""
import sys,json,itertools,collections,math
from pathlib import Path
import numpy as np
def rows(p):
 return [json.loads(x)for x in Path(p).read_text().splitlines()]
def dot(a,b):
 x=np.array(a['values'],dtype=np.float64);y=np.array(b['values'],dtype=np.float64)
 d=np.linalg.norm(x)*np.linalg.norm(y)
 return float(x@y/d) if d else None
def lineage(trace):
 bywave=collections.defaultdict(list)
 for r in trace:bywave[r['wave']].append(r)
 out={}
 for wn,rr in bywave.items():
  starts=[r for r in rr if r['stage']=='wave_start'];ends=[r for r in rr if r['stage']=='wave_end'];assert len(starts)==1 and len(ends)==1
  preps={r['pair_index']:r for r in rr if r['stage']=='train_prepare'}
  cleanup=collections.defaultdict(list)
  for r in rr:
   if r['stage']=='train_cleanup':cleanup[r['pair_index']].append(r)
  b=[r for r in rr if r['stage']=='batch'];assert len(b)==1
  batch={r['pair_index']:r for r in b[0]['items']}
  imprints={r['pair_index']:r for r in rr if r['stage']=='imprint'}
  registrations={r['pair_index']:r for r in rr if r['stage']=='trace_register'}
  assert None not in imprints and None not in registrations
  assert set(batch)==set(imprints)==set(registrations)
  joins=[]
  for ix in sorted(imprints):
   p=preps[ix];m=batch[ix];w=imprints[ix];g=registrations[ix]
   assert w['returned_pole']==g['pole'] and m['response_ids']==g['incoming']
   assert m['stimulus_content_ids']==w['stimulus_content_ids'] and m['response_content_ids']==w['response_content_ids']
   sims=w['prewrite_cosines'];max_sim=max(sims)if sims else None
   expected='create'if max_sim is None or max_sim<.985 else 'merge_or_capacity'
   assert w['action']==expected,(wn,ix,max_sim,w['action'])
   # Native batch normalizes the memory query. A strict byte test may differ by one rounding step.
   joins.append({'pair_index':ix,'prompt':p['prompt'],'targets':g['incoming'],'raw':p['raw'],'prepared':p['chosen'],'batch_memory':m['memory_query'],'imprint_query':w['query'],'stored_dense':w['stored_dense'],'primary_sdr':next((r['sdr']for r in cleanup[ix] if r['path']=='primary'),None),'primary_query':next((r['query']for r in cleanup[ix] if r['path']=='primary'),None),'fallback_source_ids':[r['source_ids']for r in cleanup[ix] if r['path']=='fallback'],'cleanup_paths':[r['path']for r in cleanup[ix]],'selected_ids':p['selected_ids'],'selected_resonance':p['resonances'],'stimulus_content_ids':w['stimulus_content_ids'],'response_content_ids':w['response_content_ids'],'prepared_memory_sha_equal':p['chosen']['sha']==m['memory_query']['sha'],'memory_imprint_cos':dot(m['memory_query'],w['query']),'pole':w['returned_pole'],'prewrite_max_cos':max_sim,'action':w['action'],'stored_sdr_sha':w['stored_sdr']['sha'],'trace_before':g['before_status'],'trace_after':g['returned']})
  cnt=collections.Counter();pairs=[]
  for a,b in itertools.combinations(joins,2):
   if a['prompt']==b['prompt']:continue
   cross=a['targets']!=b['targets'];kind='cross'if cross else 'same_target'
   cnt[kind+'_pairs']+=1
   eq={k:a[k]['sha']==b[k]['sha']for k in ('raw','prepared','batch_memory','imprint_query','stored_dense')}
   eq['primary_sdr']=a['primary_sdr'] is not None and b['primary_sdr'] is not None and a['primary_sdr']['sha']==b['primary_sdr']['sha']
   eq['returned_pole']=a['pole']==b['pole']
   for k,v in eq.items():cnt[kind+'_'+k+'_equal']+=v
   if cross and eq['returned_pole']:
    rawcos=dot(a['raw'],b['raw']);primarycos=dot(a['primary_query'],b['primary_query']) if a['primary_query'] and b['primary_query'] else None
    cnt['cross_same_pole_raw_pair_cos_ge_985']+=rawcos is not None and rawcos>=.985
    cnt['cross_same_pole_primary_pair_cos_ge_985']+=primarycos is not None and primarycos>=.985
    pairs.append({'a':a['pair_index'],'b':b['pair_index'],'same':eq,'raw_cos':rawcos,'primary_cos':primarycos,'prepared_cos':dot(a['prepared'],b['prepared']),'imprint_cos':dot(a['imprint_query'],b['imprint_query'])})
  out[str(wn)]={'n':len(joins),'bank_before':starts[0]['bank'],'bank_after':ends[0]['bank'],'create':sum(r['action']=='create'for r in joins),'merge':sum(r['action']!='create'for r in joins),'ambiguous':sum(r['trace_after']=='ambiguous'for r in joins),'new_conflicts':sum(r['trace_before']=='unique' and r['trace_after']=='ambiguous' for r in joins),'fallbacks':sum(bool(r['fallback_source_ids'])for r in joins),'prepared_memory_exact':sum(r['prepared_memory_sha_equal']for r in joins),'compare':dict(cnt),'cross_target_same_pole_pairs':pairs,'writes':[{k:v for k,v in r.items()if k not in ('raw','prepared','batch_memory','imprint_query','stored_dense','primary_sdr','primary_query')}|{'vector_shas':{k:r[k]['sha']for k in ('raw','prepared','batch_memory','imprint_query','stored_dense')},'raw_to_prepared_cos':dot(r['raw'],r['prepared'])}for r in joins]}
 return out
def compare(historical,fresh):
 h=rows(historical);f=rows(fresh)
 # All raw native free measurements (no wrapper trace attached to free outputs).
 oldfree={(x['label'],x['case']):x['row']for x in h if x['stage']=='free'}
 newfree={(x['label'],x['case']):x['row']for x in f if x['stage']=='free'}
 match=sum(oldfree.get(k)==v for k,v in newfree.items())
 ht={x['wave']:x for x in h if x['stage']=='train'};ft={x['wave']:x for x in f if x['stage']=='train'}
 train={str(i):{'W_exact':ht[i]['after']['W']==v['after']['W'],'bank_exact':ht[i]['after']['bank']==v['after']['bank'],'owner_digest_exact':ht[i]['after']['digest']==v['after']['digest'],'credit_receipts_exact':ht[i]['credits']==v['credits'],'training_receipt_exact':ht[i]['receipt']==v['receipt'],'physical_ticks_exact':ht[i]['ticks']==v['ticks']}for i,v in ft.items()}
 summary=next((x for x in f if x['stage']=='summary'),None)
 return {'free_rows':len(newfree),'historical_free_rows':len(oldfree),'exact_free_rows':match,'free_differing_keys':[list(k)for k,v in newfree.items()if oldfree.get(k)!=v],'training':train,'status':summary['status'] if summary else 'partial','own_repeat_exact':summary.get('repeat_exact') if summary else None}
trace,hist,native=sys.argv[1:]
print(json.dumps({'replay':compare(hist,native),'lineage':lineage(rows(trace))},indent=2,allow_nan=False))
