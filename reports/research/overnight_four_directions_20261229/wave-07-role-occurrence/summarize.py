import json,sys,collections
from pathlib import Path
def main(path):
 d=json.loads(Path(path).read_text());rr=d['rows'];index={(r['seed'],r['index'],r['order'],r['arm'],r['mode']):r for r in rr};assert len(index)==len(rr)
 keys=sorted({(r['seed'],r['index']) for r in rr});stats={}
 for arm in ('stock','guard'):
  for mode in ('native','consistent'):
   pairs=[(index[s,i,'forward',arm,mode],index[s,i,'reverse',arm,mode]) for s,i in keys]
   assert all(a['receipt']==b['receipt'] and a['raw_sha']==b['raw_sha'] for a,b in pairs)
   stats[arm+':'+mode]=dict(n=len(pairs),order_binding_changed=sum(a['canon']['bindings']!=b['canon']['bindings'] for a,b in pairs),order_rewrite_changed=sum(a['canon']['result']!=b['canon']['result'] for a,b in pairs),order_query_changed=sum(a['query_sha']!=b['query_sha'] for a,b in pairs),order_frames_changed={k:sum(x['sha'][k]!=y['sha'][k] for a,b in pairs for x,y in zip(a['frames'],b['frames'])) for k in pairs[0][0]['frames'][0]['sha']},changed_indexes=[(a['seed'],a['index']) for a,b in pairs if a['query_sha']!=b['query_sha']])
 compar={}
 for mode in ('native','consistent'):
  pairs=[(index[s,i,o,'stock',mode],index[s,i,o,'guard',mode]) for s,i in keys for o in ('forward','reverse')]
  single=[(a,b) for a,b in pairs if a['receipt']['bindings']==a['stock_bindings'] and len(a['receipt']['bindings'])>0]
  compar[mode]=dict(n=len(pairs),rewrite_changed=sum(a['canon']['result']!=b['canon']['result'] for a,b in pairs),query_changed=sum(a['query_sha']!=b['query_sha'] for a,b in pairs),single_controls=len(single),single_query_equal=sum(a['query_sha']==b['query_sha'] for a,b in single),single_physical_equal=sum(a['frames']==b['frames'] for a,b in single),physical_changed={k:sum(x['sha'][k]!=y['sha'][k] for a,b in pairs for x,y in zip(a['frames'],b['frames'])) for k in pairs[0][0]['frames'][0]['sha']})
 per=[]
 for i in sorted({i for s,i in keys}):
  a=index[keys[0][0],i,'forward','stock','native'];b=index[keys[0][0],i,'reverse','stock','native'];r=a['receipt']
  per.append(dict(i=i,family=a['family'],text=a['source'],stock_forward=a['stock_rewrite'],stock_reverse=b['stock_rewrite'],guard=r['canonical'],occurrences=len(r['spans']),deferred=r['deferred'],spans_with_partial_BPE=sum(any(k[1]!=0 for k in p['pieces']) for p in r['spans'])))
 return dict(rows=len(rr),physical_ticks=d['physical_ticks'],paired_order=stats,guard_vs_stock=compar,per_case=per,total_occurrences=sum(r['occurrences'] for r in per),partial_BPE_start_spans=sum(r['spans_with_partial_BPE'] for r in per))
def trainer(path):
 d=json.loads(Path(path).read_text());runs=d['runs'];idx={(r['seed'],r['order'],r['arm'],r['mode']):r for r in runs};seeds=sorted({r['seed'] for r in runs});rows=sum([r['rows'] for r in runs],[])
 out=dict(runs=len(runs),physical_ticks=d['physical_ticks'],attempts=len(rows),actual_accepted=sum(r['stores'][0]['accepted'] for r in rows),certified=sum(r['certified'] for r in rows),actual_token_intervals=sum(len(r['credits']) for r in rows),terminal_onset_separation=sorted({r['stores'][0]['tick']-r['query']['after'] for r in rows}),ordered={})
 for arm in ('stock','guard'):
  for mode in ('native','consistent'):
   pairs=[(a,b) for s in seeds for a,b in zip(idx[s,'forward',arm,mode]['rows'],idx[s,'reverse',arm,mode]['rows'])]
   assert all(a['role_receipt']==b['role_receipt'] and a['targets']==b['targets'] and a['occurrence']==b['occurrence'] for a,b in pairs)
   acc=[(a,b) for a,b in pairs if a['stores'][0]['accepted'] and b['stores'][0]['accepted']]
   out['ordered'][arm+':'+mode]=dict(n=len(pairs),canonical_changed=sum(a['query']['canonical']!=b['query']['canonical'] for a,b in pairs),raw_changed=sum(a['query']['input_sha']!=b['query']['input_sha'] for a,b in pairs),resolved_changed=sum(a['query']['resolved_sha']!=b['query']['resolved_sha'] for a,b in pairs),onset_channel_changed=[sum(a['query']['hashes'][i]!=b['query']['hashes'][i] for a,b in pairs) for i in range(4)],token_input_changed=sum(x['physical_input_sha']!=y['physical_input_sha'] for a,b in pairs for x,y in zip(a['credits'],b['credits'])),tokens=sum(len(a['credits']) for a,b in pairs),both_accepted=len(acc),stored_address_changed=sum(a['stores'][0]['stored_hashes']!=b['stores'][0]['stored_hashes'] for a,b in acc),acceptance_changed=sum(a['stores'][0]['accepted']!=b['stores'][0]['accepted'] for a,b in pairs))
 return out
def typed(path):
 d=json.loads(Path(path).read_text());rows=d['rows'];idx={(r['seed'],r['source'],r['order'],r['arm'],r['mode']):r for r in rows};keys=sorted({(r['seed'],r['source']) for r in rows});stats={}
 for arm in ('stock','guard','typed'):
  for mode in ('native','consistent'):
   p=[(idx[s,i,'forward',arm,mode],idx[s,i,'reverse',arm,mode]) for s,i in keys]
   assert all(a['receipt']==b['receipt'] and a['view']==b['view'] for a,b in p)
   rr=[x for ab in p for x in ab]
   contrast=[(idx[s,i,o,arm,mode],idx[s,i+1,o,arm,mode]) for s,i in keys if i%2==0 for o in ('forward','reverse')]
   same=[(a,b) for a,b in contrast if a['view']['schema']==b['view']['schema']]
   stats[arm+':'+mode]=dict(rows=len(rr),schema_row_selected=sum(r['selection']['indices']==[r['expected_schema_row']] for r in rr),same_order_bank=sum(a['bank']==b['bank'] for a,b in p),order_query_changed=sum(a['query_sha']!=b['query_sha'] for a,b in p),order_physical_changed={k:sum(x['sha'][k]!=y['sha'][k] for a,b in p for x,y in zip(a['frames'],b['frames'])) for k in p[0][0]['frames'][0]['sha']},contrasts=len(contrast),same_schema_contrasts=len(same),same_schema_same_selected=sum(a['selection']['indices']==b['selection']['indices'] for a,b in same),same_schema_distinct_query=sum(a['query_sha']!=b['query_sha'] for a,b in same),same_schema_physical_distinct={k:sum(x['sha'][k]!=y['sha'][k] for a,b in same for x,y in zip(a['frames'],b['frames'])) for k in p[0][0]['frames'][0]['sha']},all_contrast_distinct_query=sum(a['query_sha']!=b['query_sha'] for a,b in contrast),all_contrast_physical_distinct={k:sum(x['sha'][k]!=y['sha'][k] for a,b in contrast for x,y in zip(a['frames'],b['frames'])) for k in p[0][0]['frames'][0]['sha']})
 return dict(rows=len(rows),physical_ticks=d['physical_ticks'],schemas=rows[0]['schemas'],stats=stats)
if __name__=='__main__':
 p=Path(sys.argv[1]);out={'fresh':main(p/'receipt.json')}
 if (p/'trainer_receipt.json').is_file():out['trainer']=trainer(p/'trainer_receipt.json')
 if (p/'typed_receipt.json').is_file():out['typed']=typed(p/'typed_receipt.json')
 (p/'summary.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n');print(json.dumps(out,indent=2,ensure_ascii=False))
