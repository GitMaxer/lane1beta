"""Independent cross-swap receipt/result audit, not a reconstruction of archived
full checkpoint tensors (live complement verified by state.py)."""
import argparse,json
from pathlib import Path

def audit(docs):
 out=[]
 for x in docs:
  assert x['status']=='complete';a=x['evaluations']['A_native'];b=x['evaluations']['B_native'];ba=x['evaluations']['B_weights_A_phys'];ab=x['evaluations']['A_weights_B_phys']
  for n,o in x['evaluations'].items():
   assert o['rollback_exact'] and o['report']['registered_vocab_count']==50257 and o['report']['observed_rollout_receipts_verified'];assert len(o['report']['rows'])==2
  for n,receiver,hybrid,source in [('B_weights_A_phys',b,ba,a),('A_weights_B_phys',a,ab,b)]:
   q=x['swaps'][n];assert q['all_nonselected_bytes_exact'] and q['receiver_before']==receiver['owner_sha'] and q['hybrid_sha']==hybrid['owner_sha'];assert q['rng_sha']==receiver['rng_sha']==hybrid['rng_sha'];assert q['receiver_clock']==receiver['clock']==hybrid['clock'] and q['source_clock']==source['clock'];assert q['source_phys_sha']!=q['original_phys_sha'];assert len(q['complement_sha'])==64 and q['paths']
  def score(o):return [{k:r[k] for k in ('case_id','observed_output','completed_correct','learned_eos','immediate_eos','empty')} for r in o['report']['rows']]
  out.append(dict(seed=x['seed'],training_ticks=sum(r['physical_ticks'] for r in x['training']),inference_ticks=sum(r['report']['physical_ticks'] for r in x['evaluations'].values()),acute_swap_sufficiency=False if score(b)==score(ba) and score(a)==score(ab) else None,A_native=score(a),B_native=score(b),B_weights_A_phys=score(ba),A_weights_B_phys=score(ab),exact_nonselected_paths=len(x['swaps']['B_weights_A_phys']['paths'])))
 assert len({q['seed'] for q in out})==len(out)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(audit([json.loads(x.read_text()) for x in a.inputs]),indent=2,allow_nan=False)+'\n')
