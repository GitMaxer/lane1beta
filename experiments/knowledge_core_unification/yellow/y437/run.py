"""Preregistered Y437 source-excluded native rephrase and held-fact panel.
No physical training, no labels passed to native stimulus; external forensic evaluation only.
"""
import argparse,random,json,gzip
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world, HOME, FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket
from ..y431.branch_codec import BranchCodec
from ..y433.run import run,MODES
from ..y433.audit import unpack
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

SEEDS=(27621,27623,27627)
# No text includes subject identity or field values. All sources receive same four prompts.
PROMPTS=('Report the recorded observation.','Describe the observation from the record.','What observation was recorded?','Tell me what was observed.')

def compact(r,codecs,trees):
    fields=np.array(r['field']).reshape(2,128);m=[];rec=[];pl=0;dose=[]
    for z,(rows,c,t) in enumerate(zip(r['rows'],codecs,trees)):
        d=[float(unpack(k['realized']).astype('f8').sum()) for k in rows];dose.append(d);pl+=sum(k['plateau'] for k in rows)
        if len(rows)>=c.ticks:
            first=rows[:c.ticks];dts={k['dt'] for k in first};assert len(dts)==1
            rec.append(c.recover(t,[unpack(k['prior_v'])[0] for k in first],[unpack(k['branch_v'])[0] for k in first],[unpack(k['raw_input'])[0] for k in first],dts.pop(),r['scale']))
        else:rec.append(None)
    err=None if any(a is None for a in rec) else float(np.max(abs(np.stack(rec)-fields)))
    # Full frames and current event provenance are kept for independent test.
    return dict(mode=r['mode'],prompt=r['prompt'],source=r['source'],field_sha=r['field_sha'],source_address=r['source_address'],field=r['field'],ticks=r['physical_ticks'],complete=r['complete'],dose=dose,branch_error=err,plateaus=pl,cleanup_sha=sha256(json.dumps(r['cleanup'],sort_keys=True).encode()).hexdigest(),frames=r['frames'])

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed
 assert seed in SEEDS
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
  trees=[c.dendrite for c in core.moe_cortex.columns];codecs=[BranchCodec.fit(t,tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4))) for z,t in enumerate(trees)]
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);out=[]
  # Numeric assignment fixed before results: first 8 support fit, final 4 fact-held.
  sources=tuple(f'held-{i}' for i in range(12));raw_path=a.out.with_suffix('.raw.jsonl.gz')
  with gzip.open(raw_path,'wt',compresslevel=3) as raw:
   for i,name in enumerate(sources):
    packet=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'))
    for j,prompt in enumerate(PROMPTS):
     for mode in MODES:
      r=run(core,packet,m,mode,codecs,prompt=prompt);r['source_index']=i;r['prompt_index']=j
      wire=json.dumps(r,allow_nan=False,separators=(',',':'));raw.write(wire+'\n')
      c=compact(r,codecs,trees);c.update(source_index=i,prompt_index=j,raw_sha=sha256(wire.encode()).hexdigest());out.append(c)
    print(seed,name,len(out),sum(x['ticks'] for x in out),flush=True)
  a.out.write_text(json.dumps(dict(seed=seed,codecs=[c.__dict__ for c in codecs],runs=out,prompts=PROMPTS,source_partition={'fit':list(range(8)),'held':list(range(8,12))},prompt_partition={'fit':[0,1],'held':[2,3]},raw_sha=sha256(raw_path.read_bytes()).hexdigest(),rollback_exact=True,scope='native frozen query prep; external observational evaluation; no native learning or source-name input'),allow_nan=False))
 finally:core.close()
if __name__=='__main__':main()
