"""Independent actual archive audit; no native ticks counted in replay.
Rebuild source, map, actual current own-zone opportunities and receipt.
"""
import argparse,json,gzip,random
from hashlib import sha256
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket
from ..y431.branch_codec import BranchCodec
from ..y436.minimax_schedule import plan,PacketPin
from ..y451.event import opportunities
from ..y437.audit import features,identify,unpack
from .lane import admit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
MODES=('event_temporal','event_sham','early_temporal')
def dose(r):return tuple(tuple(sum(Fraction(float(v)) for v in unpack(k['realized']).ravel()) for k in rows) for rows in r['rows'])
def exact(r):return all(np.array_equal(unpack(k['delivered']).reshape(-1),unpack(k['realized']).reshape(-1)) for rows in r['rows'] for k in rows)
def classify(rows):
    p={i:np.mean([rows[i,j] for j in (0,1)],0) for i in range(8) if all((i,j) in rows for j in (0,1))};right=wrong=refused=0
    for i in range(8):
     for j in (2,3):
      if (i,j) not in rows or not p or i not in p:refused+=1;continue
      dd=sorted((float(np.sum((v-rows[i,j])**2)),k) for k,v in p.items())
      if len(dd)>1 and dd[1][0]-dd[0][0]<=max(dd[-1][0],1e-30)*1e-12:refused+=1;continue
      if dd[0][1]==i:right+=1
      else:wrong+=1
    return dict(correct=right,wrong=wrong,refused=refused,attempts=16)
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();out=[];torch.set_num_threads(1)
 for file in a.inputs:
  x=json.loads(file.read_text());seed=x['seed'];base=dict(seed=seed,compact_sha=sha256(file.read_bytes()).hexdigest())
  if 'preflight_refused' in x:out.append(dict(base,**x));continue
  rp=file.with_suffix('.raw.jsonl.gz');assert sha256(rp.read_bytes()).hexdigest()==x['raw_sha'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
  try:
   trees=[c.dendrite for c in core.moe_cortex.columns];pos=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)];codecs=tuple(BranchCodec.fit(t,p) for t,p in zip(trees,pos));w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);anchors={a['prompt_index']:a for a in x['anchors']};look={(r['source_index'],r['prompt_index'],r['mode']):r for r in x['runs']};maps={};rr={};physical=sum(a['physical_ticks'] for a in x['anchors'])
   with gzip.open(rp,'rt') as raw:
    for line in raw:
     wire=line.rstrip('\n');r=json.loads(wire);h=sha256(wire.encode()).hexdigest()
     if 'source_index' not in r:
      j=next(j for j,a in anchors.items() if a.get('anchor_sha')==h);event=opportunities(r['frames']);early=np.zeros_like(event);early[:3]=True
      maps[j]={n:plan(codecs,op,support_version='Y456-fixed-factual-facets',method='facet',min_active_facets=4) for n,op in [('event',event),('early',early)]};assert all(p.map_sha==anchors[j]['maps'][n]['map_sha'] for n,p in maps[j].items());continue
     i,j,mode=r['source_index'],r['prompt_index'],r['mode'];old=look[i,j,mode];assert old['raw_sha']==h;physical+=r['physical_ticks'];q=QualifiedPacket.issue(m,tuple(r['source_address']));pin=PacketPin.capture(q,m);mp=maps[j][mode.split('_')[0]];receipt=admit(mp,trees,q,m,pin,r);rec=asdict(receipt);rec['values']=None if receipt.values is None else receipt.values.hex();rec['eventful_ticks']=list(rec['eventful_ticks']);assert rec==old['receipt'];mesh,sp,ev,ze=features(r);rr[i,j,mode]=dict(rec=rec,mesh=mesh,sp=sp,ev=ev,ze=ze,dose=dose(r),exact=exact(r))
   assert physical==x['physical_ticks'] and len(rr)==len(look);summary={}
   for mode in MODES:
    hits={(i,j):r for (i,j,n),r in rr.items() if n==mode};qual={(i,j):np.frombuffer(bytes.fromhex(r['rec']['values']),dtype='<f8') for (i,j),r in hits.items() if r['rec']['values'] is not None};errs=[r['rec']['max_error'] for r in hits.values()];reasons={}
    for r in hits.values():reasons[r['rec']['reason']]=reasons.get(r['rec']['reason'],0)+1
    summary[mode]=dict(attempted=len(hits),planned=32,qualified=len(qual),reasons=reasons,max_error=max(errs) if errs else None,observed_slots=sum(r['rec']['observed_slots'] for r in hits.values()),assigned_slots=sum(r['rec']['assigned_slots'] for r in hits.values()),identity=classify(qual),mesh_identity=classify({k:r['mesh'] for k,r in hits.items()}),spike_identity=classify({k:r['sp'] for k,r in hits.items()}),mesh_events=sum(r['ev'] for r in hits.values()),zero_event_ticks=sum(r['ze'] for r in hits.values()))
   matched=0
   for i in range(8):
    for j in range(4):
     u=rr.get((i,j,'event_temporal'));v=rr.get((i,j,'event_sham'));matched+=int(u is not None and v is not None and u['exact'] and v['exact'] and u['dose']==v['dose'])
   res=dict(base,physical_ticks=physical,raw_sha=x['raw_sha'],summary=summary,matched_event_pairs=matched,anchors=[dict(prompt_index=a['prompt_index'],refused=a.get('refused')) for a in x['anchors']]);out.append(res);print(seed,physical,summary,matched,flush=True)
  finally:core.close()
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
