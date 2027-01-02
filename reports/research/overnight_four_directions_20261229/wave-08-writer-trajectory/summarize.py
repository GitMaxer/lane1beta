import json,sys,collections
from pathlib import Path
def summarize(path):
 d=json.loads(path.read_text());runs=d['runs'];rows=[r for x in runs for r in x['rows']];tags=[x for x in runs if x['tag']];tagrows=[r for x in tags for r in x['rows']]
 accepted=[r for r in rows if r['stores'][0]['accepted']]
 tagged_accepted=[r for r in tagrows if r['stores'][0]['accepted']]
 def aggregate(rs):
  obs=[r for x in rs for r in x['rows']]
  return dict(runs=len(rs),ticks=sum(x['physical_ticks'] for x in rs),attempts=len(obs),accepted=sum(r['stores'][0]['accepted'] for r in obs),refused=sum(not r['stores'][0]['accepted'] for r in obs),attested=sum(r['planned_chronology'] is not None for r in obs),native_tagged=sum(r['stores'][0]['has_chronology'] for r in obs if r['stores'][0]['accepted']),unlicensed_accepted=sum(r['stores'][0]['accepted'] and r['planned_chronology'] is None for r in obs),segments=sum(r['planned_chronology'] is not None and r['planned_chronology']['step']==0 for r in obs),edges=sum(len(x['replay']['expected_edges']) for x in rs),resident_edges=sum(len(x['replay']['resident_edges']) for x in rs),owners=sum(len(x['replay']['graph']['owners']) for x in rs),paths=sum(len(x['replay']['paths']) for x in rs),gamma=sum(x['replay']['gamma_steps'] for x in rs),fillers=sum(x['replay']['fillers'] for x in rs),correct=sum(x['replay']['correct'] for x in rs),swrs=sum(len(x['replay']['swrs']) for x in rs),swr_weight_changed=sum(z['weight_changed'] for x in rs for z in x['replay']['swrs']))
 out=dict(runs=len(runs),physical_ticks=d['physical_ticks'],attempts=len(rows),actual_accepted=len(accepted),certified=sum(r['certified'] for r in rows),actual_token_intervals=sum(len(r['credits']) for r in rows),terminal_onset_separation=sorted({r['stores'][0]['tick']-r['query']['after'] for r in rows}),tagged=aggregate(tags),by_schedule={},by_capacity={},collisions={},stock_comparison={},strict={})
 for s in sorted({x['schedule'] for x in tags}):out['by_schedule'][s]=aggregate([x for x in tags if x['schedule']==s])
 for s in sorted({x['scenario'] for x in tags}):out['by_capacity'][s]=aggregate([x for x in tags if x['scenario']==s])
 # Unique source window occurrence key versus native event_id+offset; duplicate attempts deduped.
 locs=collections.defaultdict(set)
 for r in rows:
  o=r['occurrence'];locs[(r['event']['event_id'],r['event']['window_offset'])].add((o['corpus_sha'],o['row_cursor'],o['row_sha'],o['window_offset']))
 out['collisions']=dict(native_locators=len(locs),unique_occurrences=sum(map(len,locs.values())),ambiguous_locators=sum(len(v)>1 for v in locs.values()),max_multiplicity=max(map(len,locs.values())))
 idx={(x['seed'],x['schedule'],x['scenario'],x['tag']):x for x in runs};pairs=[]
 for x in runs:
  if x['tag']:continue
  t=idx[x['seed'],x['schedule'],x['scenario'],True];assert len(t['rows'])==len(x['rows'])
  pairs.append((x,t))
 if pairs:
  rr=[(a,b) for x,t in pairs for a,b in zip(x['rows'],t['rows'])]
  out['stock_comparison']=dict(paired_runs=len(pairs),windows=len(rr),same_source=sum(a['occurrence']==b['occurrence'] and a['stimulus_ids']==b['stimulus_ids'] and a['targets']==b['targets'] for a,b in rr),same_query=sum(a['query']==b['query'] for a,b in rr),same_token_credits=sum(a['credits']==b['credits'] for a,b in rr),same_acceptance=sum(a['stores'][0]['accepted']==b['stores'][0]['accepted'] for a,b in rr),same_stored_address=sum(a['stores'][0].get('stored_hashes')==b['stores'][0].get('stored_hashes') for a,b in rr),same_weights=sum(a['weight_sha']==b['weight_sha'] for a,b in pairs))
 if tags and 'ppr' in tags[0]['replay']:
  p=[r for x in tags for r in x['replay']['ppr']];full=[r for x in tags for r in x['replay']['full_swr']];tam=[r for x in tags for r in x['replay']['tamper']]
  def bad_edge(stock,expected):
   return sum((a,b) not in set(zip(expected,expected[1:])) for a,b in zip(stock,stock[1:]))
  out['strict']=dict(ppr_cases=len(p),ppr_exact=sum(r['stock']==r['expected'] for r in p),ppr_unbind_exact=sum(r['fidelity']==1. for r in p),ppr_edges=sum(len(r['stock'])-1 for r in p),ppr_unlicensed_edges=sum(bad_edge(r['stock'],r['expected']) for r in p),candidate_exact=len(p),candidate_gamma=sum(r['candidate']['gamma_steps'] for r in p),candidate_fillers=sum(r['candidate']['fillers'] for r in p),candidate_correct=sum(r['candidate']['correct'] for r in p),tamper=len(tam),tamper_by_kind=dict(collections.Counter(r['kind'] for r in tam)),tamper_edges_removed=sum(r['rejected_edges'] for r in tam),full_swr={})
  for pol in ('legacy','provenance_only'):
   rr=[r for r in full if r['policy']==pol];out['strict']['full_swr'][pol]=dict(calls=len(rr),eligible=sum(r['report']['eligible'] for r in rr),accepted=sum(r['report']['accepted'] for r in rr),writer_verified=sum(r['writer_verified'] for r in rr),changed=sum(r['changed'] for r in rr))
 return out
if __name__=='__main__':
 p=Path(sys.argv[1]);out={'initial':summarize(p/'receipt.json')}
 if (p/'strict_receipt.json').is_file():out['strict_followup']=summarize(p/'strict_receipt.json')
 if (p/'crash_receipt.json').is_file():
  out['crash_followup']=summarize(p/'crash_receipt.json')
  out['crash_followup']['simulated_interruption']=[r['replay']['crash_control'] for r in json.loads((p/'crash_receipt.json').read_text())['runs']]
 out['total']={k:sum(r[k] for r in out.values()) for k in ('runs','physical_ticks','attempts','actual_accepted','certified','actual_token_intervals')}
 out['total']['actual_refused']=out['total']['attempts']-out['total']['actual_accepted']
 (p/'summary.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n');print(json.dumps(out,indent=2,ensure_ascii=False))
