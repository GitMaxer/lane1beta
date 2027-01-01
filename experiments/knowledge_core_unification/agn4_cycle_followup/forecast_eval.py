"""Frozen forecaster tested on independent owners and held identities.
Oracle FIT diagnostic targets are used only by comparator selector, never by
forecast selector. All same K, shared actual union tests; report shared work
once and hypothetical saved probe ticks separately.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import torch
from source_panel import expanded_owner,ExpandedSource
from phase_scan import _checkpoint,_native_sha
from active_calibration import FRESH_HELD
from learned_scan import campaign,TRAIN
from forecast_fit import selectors,qual

def run(seed,root,model,probe):
    if seed in model['train_seeds'] or probe['seed']!=seed:raise ValueError('held owner leakage')
    q=expanded_owner(seed,root);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q)
    try:
      if probe['source_sha']!=src.table_sha or probe['weight_sha']!=w:raise RuntimeError('held probe owner mismatch')
      sel=selectors(model,probe);report={m:qual(probe['rows'],phases) for m,phases in sel.items()};ph=sorted(set(sum(sel.values(),[])));print('forecast selection',seed,report,flush=True)
      arms=dict(typed=TRAIN['typed'],fixed=TRAIN['fixed'],fixed_sham=TRAIN['fixed_sham'],analytic=TRAIN['analytic'],analytic_sham=TRAIN['analytic_sham']);controls={'fixed':('fixed','fixed_sham'),'analytic':('analytic','analytic_sham')}
      h=campaign(q,src,seed,ph,FRESH_HELD,arms,controls,'FORECAST_HELD_UNION',w);del h['evidence']
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('whole forecast rollback')
      return dict(seed=seed,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,selections=sel,probe_qualification=report,campaign=h,actual_ticks=h['actual_ticks'],hypothetical_saved_probe_ticks=probe['probe_ticks'])
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--probe',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),json.loads(a.model.read_text()),json.loads(a.probe.read_text()));a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
