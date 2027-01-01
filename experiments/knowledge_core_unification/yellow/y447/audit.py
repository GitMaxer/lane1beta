"""Independent exact-complement receipt / native EOS / output swap audit.
Full weight snapshots are retained locally but not embedded in repository.
"""
from pathlib import Path
import argparse,json

def audit(docs):
 out=[]
 for x in docs:
  assert x['status']=='complete';a=x['evaluations']['A_native'];b=x['evaluations']['B_native'];only='B_rest_A_projector' in x['evaluations'];ba_name='B_rest_A_projector' if only else 'B_rest_A_sll';ab_name='A_rest_B_projector' if only else 'A_rest_B_sll';ba=x['evaluations'][ba_name];ab=x['evaluations'][ab_name]
  for n,o in x['evaluations'].items():
   assert o['rollback_exact'] and o['report']['registered_vocab_count']==50257 and o['report']['observed_rollout_receipts_verified'];assert len(o['report']['rows'])==2
  for n,receiver,hybrid,source in [(ba_name,b,ba,a),(ab_name,a,ab,b)]:
   q=x['swaps'][n];assert q['all_nonselected_bytes_exact'] and q['receiver_before']==receiver['owner_sha'] and q['hybrid_sha']==hybrid['owner_sha'];assert q['rng_sha']==receiver['rng_sha']==hybrid['rng_sha'];assert q['receiver_clock']==receiver['clock']==hybrid['clock'] and q['source_clock']==source['clock'];assert q['source_sll_sha']!=q['original_sll_sha'];assert len(q['complement_sha'])==64 and len(q['token_sha'])==64 and q['architecture'];assert len(q['paths'])==(1 if only else 3)
   if only:assert q['selected_fields']==['w_projector'] and q['selected_source_sha']!=q['selected_original_sha']
   else:assert set(q['delta_norm'])=={'w_projector','mesh_vector_encoder','temporal_encoder'} and min(q['delta_norm'].values())>0
  assert x['swaps'][ba_name]['token_sha']==x['swaps'][ab_name]['token_sha'] and x['swaps'][ba_name]['architecture']==x['swaps'][ab_name]['architecture']
  def score(o):return [{k:r[k] for k in ('case_id','observed_output','completed_correct','learned_eos','immediate_eos','empty')} for r in o['report']['rows']]
  def margins(o):return [dict(case_id=r['case_id'],decisions=[dict(position=d['position'],raw_eos=d['raw_eos'],argmax=d['argmax'],selected=d['selected'],frames=d['physical_observation']['frame_ticks']) for d in r['raw_decisions']]) for r in o['report']['rows']]
  same=score(a)==score(ba) and score(b)==score(ab);r=dict(seed=x['seed'],matrix_scope='projector_only' if only else 'three_sll',training_ticks=sum(z['physical_ticks'] for z in x['training']),inference_ticks=sum(z['report']['physical_ticks'] for z in x['evaluations'].values()),output_swap_exact=same,A_native=score(a),B_native=score(b),B_rest_A=score(ba),A_rest_B=score(ab),raw_margins={k:margins(v) for k,v in x['evaluations'].items()})
  r['delta_norm']=x['swaps'][ba_name].get('delta_norm');r['matrix_changes']=x.get('matrix_changes');out.append(r)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(audit([json.loads(x.read_text()) for x in a.inputs]),indent=2,allow_nan=False)+'\n')
