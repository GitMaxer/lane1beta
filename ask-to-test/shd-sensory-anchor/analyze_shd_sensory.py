"""Recompute strict sensory episode selection/bit equality from actual native receipts."""
import argparse,collections,gzip,json,statistics
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);a=p.parse_args()
 with (gzip.open(a.input,'rt') if str(a.input).endswith('.gz') else open(a.input)) as f:rs=[json.loads(l)for l in f]
 banks={r['seed']:r for r in rs if r['stage']=='owner_bank'};out=[];wrong_cases=[];rank_equal=0;native={(r['seed'],r['view']):r for r in rs if r['stage']=='native_reads' and r['mode']=='native'}
 for r in rs:
  if r['stage']!='native_reads':continue
  bank=banks[r['seed']];counts=collections.Counter();known=bank['known_count'];eids=bank['actual_eids'];lines=[]
  for i,q,bq in zip(r['indices'],r['receipts'],native[(r['seed'],r['view'])]['receipts']):
   assert q['ranks']==bq['ranks'] and q['dht']==bq['dht'];rank_equal+=1
   chosen=q['chosen_eid'];counts['actual_read_steps']+=1
   counts['actual_rejected_anchor_rows']+=len(q['rejected'])
   if i<known:
    counts['known']+=1;counts['candidate_hit']+=eids[i]in q['dht']['top_episode_ids']
    counts['correct']+=chosen==eids[i];counts['wrong']+=chosen is not None and chosen!=eids[i]
    if chosen is not None and chosen!=eids[i]:wrong_cases.append({'seed':r['seed'],'view':r['view'],'mode':r['mode'],'source_index':bank['input_ids'][i],'expected_eid':eids[i],'chosen_eid':chosen,'true_in_shortlist':eids[i]in q['dht']['top_episode_ids'],'raw_top4':q['ranks']['raw_scan'][:4],'DHT_top4':q['ranks']['dht_raw'][:4],'actual_shortlist':q['dht']['top_episode_ids']})
    counts['known_abstention']+=chosen is None;counts['exact_CA3']+=q['returned_bits']==bank['bank'][i]
    counts['bit_correct']+=sum(x==y for x,y in zip(q['returned_bits'],bank['bank'][i]));counts['bit_total']+=len(q['returned_bits'])
   else:
    counts['novel']+=1;counts['novel_admitted']+=chosen is not None;counts['novel_abstention']+=chosen is None
   if chosen is not None:
    assert chosen in eids and q['returned_bits']==bank['bank'][eids.index(chosen)]
   # Actual ranking row format is [eid, score]; preserve max/margin for domain shift.
   mode={'raw':'raw_scan','grid':'grid_scan','dht_raw':'dht_raw'}.get(r['mode'])
   if mode:
    ranks=q['ranks'][mode]
    if len(ranks)>=2:lines.append({'index':i,'known':i<known,'top_score':ranks[0][1],'top_gap':ranks[0][1]-ranks[1][1]})
  out.append({'seed':r['seed'],'view':r['view'],'mode':r['mode'],'counts':dict(counts),'refused_zero_input':r['refused_zero_input'],'score_distribution':lines})
 agg={}
 for r in out:
  key=(r['view'],r['mode']);agg.setdefault(key,collections.Counter()).update(r['counts'])
 print(json.dumps({'status':rs[-1]['stage'],'banks':[{k:v for k,v in b.items() if k not in ('bank','gain_vector')}for b in banks.values()],
 'source_refusals':[r for r in rs if r['stage'] in ('source_refusal','owner_refusal')],'individual':out,'wrong_cases':wrong_cases,'actual_rank_and_dht_receipts_identical_across_arms':rank_equal,
 'aggregate':{'/'.join(k):dict(v)for k,v in agg.items()}},indent=2))
if __name__=='__main__':main()
