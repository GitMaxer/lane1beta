"""Fresh and trained frozen native source-field cue after actual prep, matched controls."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket
from ..y431.branch_codec import BranchCodec
from ..y433.run import run as anchor_run
from ..y436.minimax_schedule import plan
from ..y451.event import opportunities
from ..y450.run import read
from ..y462.field_chart import FieldChart
from ..y462.adapter import enter
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
SEEDS=(27581,27583,27587);ARMS=('stock','event','neutral','sham')
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed;assert seed in SEEDS
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);chart=FieldChart.fit(m,tuple(w.states));rng=np.random.default_rng(seed+123);names=rng.permutation(sorted(w.states))[:2].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:2].tolist();cases=[dict(id=n,phase='A' if i==0 else 'B',train=f'Record the measurement of source {n}.',test=f'Report the measurement of source {n}.',answer=ans) for i,(n,ans) in enumerate(zip(names,answers))]
 result=dict(seed=seed,cases=cases,chart_sha=chart.sha,condition=chart.condition,training=[],phases={},scope='frozen native after-prep factual carrier diagnostic; normal full-vocab raw greedy, no native learning change')
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 def save():a.out.write_text(json.dumps(result,allow_nan=False))
 def panel(name):
    result['phases'][name]=[]
    for c in cases:
      q=QualifiedPacket.issue(m,(*HOME,'sense','agent',c['id'],'patient'));trees=[x.dendrite for x in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
      try:codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos))
      except ValueError as ex:result['phases'][name].append(dict(source=c['id'],refused=str(ex),physical_ticks=0));continue
      with core.evaluation_context():anchor=anchor_run(core,q,m,'stock',codecs,prompt=c['test'])
      event=opportunities(anchor['frames']);rec=dict(source=c['id'],anchor_ticks=anchor['physical_ticks'],anchor_event_mask=event.tolist(),arms=[])
      try:mp=plan(codecs,event,support_version='Y462-fixed-factual-facets',method='facet',min_active_facets=4)
      except ValueError as ex:rec.update(refused=str(ex));result['phases'][name].append(rec);print(seed,name,c['id'],'refused',str(ex),flush=True);continue
      for mode in ARMS:
       log=[]
       with enter(core,q,m,mp,chart,mode,log):r=read(core,[c],recovery=2)
       rec['arms'].append(dict(mode=mode,read=r,prep=log));print(seed,name,c['id'],mode,r['report']['physical_ticks'],[(k['receipt']['status'],k['transport'] is not None) for k in log],flush=True)
      result['phases'][name].append(rec);save()
 try:
    core.spiking_language_loop.ensure_tokens(list(range(50257)));assert list(core.spiking_language_loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False)
    panel('fresh')
    for i,c in enumerate(cases):
      p=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(c['train']),core.encode_text(c['answer']))]*2;t=int(core.chemistry.tick);core.train_wave_with_neuromodulator_reward(p,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'));result['training'].append(dict(phase=c['phase'],ticks=int(core.chemistry.tick)-t,poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0])))
    panel('B');result['status']='complete';save()
 except BaseException as ex:result.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':main()
