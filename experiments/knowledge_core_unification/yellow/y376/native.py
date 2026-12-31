"""Actual initialized native encoder parity, no physical ticks."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from ziwago.organism.trainer_handoff import data_sha256
from ..y286.bridge import qualified
from ..y329.native import TRAIN,HELD
from ..y374.resolver import Resolver
from ..y375.native import NOVEL
from .tokenizer import encode
SEEDS=(24601,24603,24607)
def native(core,seed):
    w=world(seed+20000,8);mem=Memory.acquire(w.body,('sense',),width=256,seed=seed);large=Memory.acquire(w.body,('sense',),width=512,seed=seed)
    names=sorted(w.states);keys={s:(*HOME,'sense','agent',s,'patient') for s in names}
    for s,k in keys.items():assert qualified(mem,k)==qualified(large,k)
    def state():
        snap=core.export_runtime_state(reuse_tensors=True,versions={});full=data_sha256(snap);cache=data_sha256(snap.pop('bpe_cache'));phys=data_sha256(snap)
        return dict(full=full,bpe_cache=cache,physics=phys,tick=int(core.chemistry.tick),cortical=int(core.moe_cortex.global_clock_tick))
    # Adjacent pure calls share exact predecessor because every post-call
    # full state hash must equal the initial cold owner. Native reference
    # encodings are checked separately, without redundant full-state exports.
    baseline=state()
    def compare(text):
        ids=encode(text);pure=state()
        assert baseline==pure
        return dict(text=text,ids=ids,before=baseline,pure=pure)
    rows=[];training={k:[] for k in keys.values()}
    for s in names:
        for t in TRAIN:
            row=compare(t.format(s));training[keys[s]].append(row['ids']);rows.append(dict(kind='train',source=s,**row))
    r=Resolver(mem,training)
    for s in names:
        for t in (*HELD,*NOVEL):
            row=compare(t.format(s));route=r.route(row['ids']);assert route is not None and route[0]==keys[s];rows.append(dict(kind='known',source=s,**row))
    tests=[]
    for s in ('held-99','held-101','unknown-4','unseen-73'):tests.append(('unknown',f'Report the observed status for {s}.'))
    for i,s in enumerate(names):
        tests.extend((('ambiguous',f'Report the observed status for {s} and {names[(i+1)%len(names)]}.'),('suffix',f'Report the observed status for {s}x.'),('boundary',f'Please explain about {s}.')))
    for kind,text in tests:
        row=compare(text);assert r.route(row['ids']) is None;rows.append(dict(kind=kind,**row))
    for text in ('  café — мир?  ','你好，世界！','  hello\n world  ','a\t b','', '  ', 'A🙂B'):
        rows.append(dict(kind='encoding',**compare(text)))
    from ziwago.app.tokenizer import _worker_bpe_state
    from ziwago.cortex.moe_cortex import export_runtime_tree
    previous=baseline['bpe_cache'];changes=0
    for v in rows:
        native=core.encode_text(v['text']);assert native==v['ids']
        cache=data_sha256(export_runtime_tree(_worker_bpe_state()[2]))
        changes+=int(cache!=previous);v['native_cache_before']=previous;v['native_cache_after']=cache;previous=cache
    final=state();assert baseline['physics']==final['physics'] and baseline['tick']==final['tick'] and baseline['cortical']==final['cortical'] and final['bpe_cache']==previous
    return dict(seed=seed,rows=rows,exact_sequences=len(rows),token_coordinates=sum(len(v['ids']) for v in rows),pure_state_changes=0,native_cache_changes=changes,native_physics_changes=0,physical_ticks=0,baseline=baseline,ordinary_native_final=final,qualified=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:out=native(core,a.seed)
    finally:core.close()
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(a.seed,out['exact_sequences'],out['token_coordinates'],out['native_cache_changes'])
if __name__=='__main__':main()
