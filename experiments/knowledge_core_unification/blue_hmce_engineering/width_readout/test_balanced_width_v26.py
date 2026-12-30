#!/usr/bin/env python3
"""Owner-free actual initializer arithmetic and historical native prefix audit."""
import argparse,copy,gzip,hashlib,json,tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from readout_width_audit import native_loop,sha as tensor_sha
from run_balanced_width_v26 import init_state,install_balanced,ARMS
from audit_balanced_width_v26 import audit,DONOR_PINS,PIN_PREFLIGHT

def need(ok,m):
 if not ok:raise RuntimeError(m)
def main():
 p=argparse.ArgumentParser();p.add_argument('--donor',required=True,type=Path);p.add_argument('--raw',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();d=a.donor
 # A real isolated native SLL initializer (no Flat and no W allocation).
 loop=native_loop(512);core=SimpleNamespace(spiking_language_loop=loop,chemistry=SimpleNamespace(tick=0));nr=SimpleNamespace(data_sha256=tensor_sha,digest=lambda c:hashlib.sha256((tensor_sha(c.spiking_language_loop.mesh_vector_encoder)+tensor_sha(c.spiking_language_loop.temporal_encoder)).encode()).hexdigest());base=init_state(core,nr);new,ctr=install_balanced(core,nr,base);need(new['E']!=base['E']and new['W_raw']==base['W_raw']and ctr['exact_undo_verified']is True and ctr['exact_reapply_verified']is True,'owner-free native E/T initializer component and fake digest');need(loop.w_projector.numel()==0,'no owner or vocabulary W allocated')
 # Archived actual scale prefix: verify only one source-cue pre panel with
 # explicit synthetic initializer metadata; cannot qualify a 2×2 experiment.
 h=hashlib.sha256();start=found=None
 with a.raw.open('rb')as f:
  for l in f:
   h.update(l);r=json.loads(l)
   if r['stage']=='start':start=r
   if found is None and r.get('arm')=='source_cue'and r['stage']=='panel'and r['tag']=='pre':found=r
 need(h.hexdigest()=='ed84948327ddd503b1a27f33a8c254bfa216de2d4e42467283e6ee01d2029574','exact whole prior actual raw')
 initial=dict(owner=start['owner'],W=start['W'],W_raw='bab20896c3c0416d95ab465a7329ec46f8aa471db6b7c5a3eb0b5d48523b72ec',clock=0,rng='fixture-unobserved-in-prior-init-scope',E=base['E'],T=base['T'],B=base['B'])
 start=dict(start,protocol='V26_exposed4057_balanced_native_width',arms=ARMS,donor_pins=DONOR_PINS,donor_preflight_sha=PIN_PREFLIGHT,pristine=initial)
 row=dict(found,arm='native_source_cue',initializer='native');i=dict(stage='initializer',arm='native_source_cue',initializer='native',actual=initial,contract=None)
 with tempfile.TemporaryDirectory()as tmp:
  path=Path(tmp)/'partial.jsonl'
  def check(init):
   path.write_text(''.join(json.dumps(r,sort_keys=True)+'\n'for r in (start,init,row,dict(stage='terminal',status='DETACHED_ARCHIVED_PARTIAL_NOT_NATIVE'))));return audit(path,d/'preflight-4057.json',Path('/tmp/lane1-ask-assets/data/gpt2/vocab.json'))
  res=check(i);need(not res['complete']and not res['structural_errors']and not res['structural_pass'],'archived one-panel fixture cannot qualify native 2x2');bad=copy.deepcopy(i);bad['actual']['E']='0'*64
  try:check(bad)
  except RuntimeError as e:reason=str(e)
  else:raise RuntimeError('forged initializer accepted')
 r=dict(native_owner_allocated=False,actual_old_native_initializer_component=True,synthetic_metadata_fixture=True,base_E=base['E'],balanced_E=new['E'],exact_undo_reapply=True,old_panel_raw_SHA=res['raw_sha'],old_panel_totals=res['totals'],forged_init_refused=reason,release_permitted=False)
 with a.out.open('x')as f:json.dump(r,f,sort_keys=True,allow_nan=False,indent=2)
 print(json.dumps(r,sort_keys=True))
if __name__=='__main__':main()
