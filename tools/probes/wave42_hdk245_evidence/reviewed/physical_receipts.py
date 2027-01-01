"""Independent six-public-panel exact receipt; no approved guard changes.
Mirrors original audit_recorded_projection setup, retains ordered native Mesh
frames + native inputs/owner endpoints, free outputs without latency_ms, and
before/after export hashes. No timing leaves in the comparison itself.
"""
import argparse, hashlib, importlib, json, os, random, shutil, tempfile
from pathlib import Path
from dataclasses import fields,is_dataclass
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256

def data(x):
 if is_dataclass(x): return {f.name:data(getattr(x,f.name)) for f in fields(x)}
 if isinstance(x,dict): return {k:data(v) for k,v in x.items()}
 if isinstance(x,list):return [data(v) for v in x]
 if isinstance(x,tuple):return tuple(data(v) for v in x)
 return x

def exact_rec(rec):
 out=[]
 for seg in rec.segments:
  rows=[]
  for c in seg.calls:
   rows.append({'frame':data_sha256(data(c.frame)), 'input':data_sha256(data(c.kwargs)), 'owner':data_sha256(data(vars(c.after)))})
  out.append({'start':data_sha256(data(vars(seg.start))), 'ticks':rows})
 return out

def snapshot(core):
 s=core.export_runtime_state(); return {'full':data_sha256(s),'top':{k:data_sha256(v) for k,v in s.items()},'core_leaf':{k:data_sha256(v) for k,v in s['core'].items()}}

def main():
 p=argparse.ArgumentParser();p.add_argument('--namespace',required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 audit=importlib.import_module(f'tools.probes.{a.namespace}.audit_recorded_projection');Recorder=audit.Recorder;assets=a.assets/'data/gpt2';torch.set_num_threads(1)
 for file,digest in audit.PUBLIC_BPE.items():assert hashlib.sha256((assets/file).read_bytes()).hexdigest()==digest
 rows=[]
 for seed in (71,83):
  with tempfile.TemporaryDirectory(prefix='wave42-cross-source-public-') as td:
   root=Path(td);target=root/'data/gpt2';target.mkdir(parents=True)
   for file in audit.PUBLIC_BPE:shutil.copyfile(assets/file,target/file)
   random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
   core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=True)
   try:
    core.dialogue_writes_enabled=False;core.online_learning_enabled=False;ids=[core.encode_text(s) for s in audit.PROMPTS]; cands=sorted({t for row in ids for t in row}|{core.eos_token_id});core.spiking_language_loop.ensure_tokens(cands);assert core.spiking_language_loop.token_ids==cands
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.external_online_learning_allowed=False
    anchor=snapshot(core)
    for i,prompt in enumerate(audit.PROMPTS):
     with core.evaluation_context(strict_content=True):
      rec=Recorder(core.moe_cortex.synaptic_mesh,128,read_only_core=core)
      with rec.capture():out=core.pure_neural_generate_response(prompt,max_tokens=2)
      clean=dict(out);clean.pop('latency_ms',None)
      record={'seed':seed,'panel':'free_generation','prompt_index':i,'output':data_sha256(data(clean)),'output_keys':sorted(clean),'output_fields':{k:data_sha256(data(v))for k,v in clean.items()},'ticks':rec.ticks,'frames':exact_rec(rec),'anchor':anchor}
     record['after']=snapshot(core);assert record['after']==anchor;rows.append(record)
    with core.evaluation_context(strict_content=True):
     rec=Recorder(core.moe_cortex.synaptic_mesh,128,read_only_core=core);windows=[]
     with rec.capture():
      for prompt_ids in (*ids,*ids):
       x=core.compute_stimulus_vec64(prompt_ids);out=core.life.present(core,x,plastic_override=False,hippocampal_learning_override=False)
       windows.append({'frames':[data_sha256(data(f))for f in out.zone_event_frames],'out':data_sha256(data(out))})
     record={'seed':seed,'panel':'native_sensory_windows','ticks':rec.ticks,'frames':exact_rec(rec),'output':data_sha256(windows),'windows':windows,'anchor':anchor}
    record['after']=snapshot(core);assert record['after']==anchor;rows.append(record)
   finally:core.close()
 a.out.write_text(json.dumps({'scope':'exact ordered native frame/owner/physical output and restoration cross-source diagnostics, fresh owners, no training or production admission','asset_sha256':audit.PUBLIC_BPE,'rows':rows},sort_keys=True,indent=2)+'\n')
if __name__=='__main__':main()
