"""Reconstruct exact native creator without any checkpoint load, then measure continuation parity."""
import argparse,json,tempfile
import torch
from native_process_diff import compare
from pathlib import Path
from native_process_roundtrip import build,emit,components,SOURCE,TRAIN,FREE,MODULES,MODE,exercise
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.evaluation.native_generation_probe import run_native_generation_probe
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--data',type=Path,required=True);a=p.parse_args()
 ref=json.loads((a.data/'manifest.json').read_text())
 with tempfile.TemporaryDirectory(prefix='actual_creator_continuation_')as temp:
  c=build(a.assets,Path(temp),1641,True)
  try:
   pairs=[TokenizedDialogPair('fresh_public_bpe',c.encode_text(q),c.encode_text(y),2.5,split='train')for q,y in TRAIN]
   decl=tuple((f'fresh-trajectory-{i//4}',i%4)for i in range(len(pairs)))
   anchored=data_sha256(c.export_runtime_state());source=runtime_source_sha256();manifest=training_manifest(pairs,MODULES,1,MODE);start=int(c.chemistry.tick)
   with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=anchored,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=decl,training_sha256=manifest,anchor_sha256=anchored,source_sha256=source,disposable=True)as chrono:
    trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
   owner=components(c);emit({'stage':'creator_reconstructed','source_commit':SOURCE,'owner':owner,'original':ref['owner'],'actual_training_ticks':int(c.chemistry.tick)-start,'native_training_updates':trained['spiking_token_updates'],'exact_original':owner==ref['owner']})
   expected=torch.load(a.data/'native.pt',map_location='cpu',weights_only=True)['core_runtime_state'];expected['core'].pop('loaded_checkpoint_path',None)
   current=c.export_runtime_state();current['core'].pop('loaded_checkpoint_path',None);diff=compare(expected,current)
   emit({'stage':'creator_reconstruction_diff','actual':diff,'matched_components_except_runtime':all(owner[k]==ref['owner'][k] for k in owner if k!='runtime_sha')})
   # Explicitly report finite reconstruction differences. Actual native continuation below compares an independently reconstructed creator, not an exact original if its full hash differs.
   assert all(owner[k]==ref['owner'][k] for k in owner if k!='runtime_sha');del expected,current
   free=run_native_generation_probe(c,FREE,max_tokens=3,max_physical_ticks=256,max_seconds=90.,detailed_delivery=True,query_preparation_mode='consistent')
   assert free['observed_rollout_receipts_verified'] and components(c)==owner
   free.pop('seconds',None);emit({'stage':'actual_free','native_free':free,'owner_exact_rollback':True})
   out=exercise(c);emit({'stage':'actual_graph_physical_swr','native':out,'final':components(c)})
  finally:c.close()
if __name__=='__main__':main()
