import json,sys,collections
from pathlib import Path
from byte_window import certify
d=json.loads(Path(sys.argv[1]).read_text());q=json.loads(Path(sys.argv[2]).read_text());s=json.loads(Path(sys.argv[3]).read_text())
x=d['checks'];cont=[r for r in x if r['offset']]
def totals(rs):
 return dict(n=len(rs),invalid=sum(r['stock_invalid'] for r in rs),changed=sum(r['stock_ids']!=r['fixed_ids'] for r in rs),pending=sum(bool(r['receipt']['pending_hex']) for r in rs),left_expanded=sum(r['receipt']['left_expanded']>0 for r in rs),stock_replacement=sum(r['stock_replacement'] for r in rs),safe_replacement=sum(r['fixed_replacement'] for r in rs))
out=dict(audit=dict(all_windows=len(x),continuations=totals(cont),by_chunk={n:totals([r for r in cont if r['chunk']==n]) for n in (1,2,3,4,8)},stream_exact=s['rows_n'],cross_corpus_collision=s['collision']),physical_ticks=d['physical_ticks']+q['physical_ticks'],runs={},paired={})
for mode,doc in [('native',d),('consistent',q)]:
 out['runs'][mode]=[];out['paired'][mode]=[]
 for r in doc['runs']:
  rows=r['rows'];ss=[x for y in rows for x in y['stores']]
  result=dict(seed=r['seed'],arm=r['arm'],physical_ticks=r['physical_ticks'],windows=len(rows),credit_positions=sum(len(y['credits']) for y in rows),strict_certified=sum(certify(y,y['targets']) for y in rows),accepted=sum(s['accepted'] for s in ss),native_owner_verified=sum(s.get('native_address_verified',False) for s in ss),missing_chronology=sum(s['chronology'] is None for s in ss),onset_terminal_different=sum(y['query']['hashes']!=y['credits'][-1]['terminal_hashes'] for y in rows),stores_use_onset=sum(s['onset_hashes']==y['query']['hashes'] for y in rows for s in y['stores']),stored_onset_exact=sum(s.get('stored_hashes')==y['query']['hashes'] for y in rows for s in y['stores']),delay=collections.Counter(s['tick']-y['query']['after'] for y in rows for s in y['stores']),query_ticks=collections.Counter(y['query']['after']-y['query']['before'] for y in rows),token_ticks=collections.Counter(z['after']-z['before'] for y in rows for z in y['credits']),report_agreement=sum(y['report_receipts']==[z['receipt'] for z in y['credits']] for y in rows))
  out['runs'][mode].append(result)
 for seed in sorted({r['seed'] for r in doc['runs']}):
  a,b=[r for r in doc['runs'] if r['seed']==seed];pairs=list(zip(a['rows'],b['rows']))
  out['paired'][mode].append(dict(seed=seed,n=len(pairs),stimulus_changed=sum(x['stimulus_ids']!=y['stimulus_ids'] for x,y in pairs),raw_changed=sum(x['query']['input_sha']!=y['query']['input_sha'] for x,y in pairs),resolved_changed=sum(x['query']['resolved_sha']!=y['query']['resolved_sha'] for x,y in pairs),onset_changed={k:sum(x['query']['hashes'][i]!=y['query']['hashes'][i] for x,y in pairs) for i,k in enumerate(('ec','dg','ca3','context'))},physical_token_input_changed=sum(xc['physical_input_sha']!=yc['physical_input_sha'] for x,y in pairs for xc,yc in zip(x['credits'],y['credits'])),targets_equal=sum(x['targets']==y['targets'] for x,y in pairs),stored_hashes_changed=sum(x['stores'][0].get('stored_hashes')!=y['stores'][0].get('stored_hashes') for x,y in pairs if x['stores'][0]['accepted'] and y['stores'][0]['accepted'])))
print(json.dumps(out,indent=2,ensure_ascii=False))
