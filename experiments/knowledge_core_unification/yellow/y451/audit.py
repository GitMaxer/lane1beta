import argparse,json,random
from pathlib import Path
from hashlib import sha256
from fractions import Fraction
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket
from ..y431.branch_codec import BranchCodec
from ..y436.minimax_schedule import plan
from .event import opportunities,recover
from ..y437.audit import unpack
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def sums(r):
 return tuple(tuple(sum(Fraction(float(v)) for v in unpack(k['realized']).ravel()) for k in rows) for rows in r['rows'])
def exact(r):return all(np.array_equal(unpack(k['delivered']).reshape(-1),unpack(k['realized']).reshape(-1)) for rows in r['rows'] for k in rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();out=[];torch.set_num_threads(1)
 for file in a.inputs:
  x=json.loads(file.read_text());seed=x['seed'];base=dict(seed=seed,raw_sha=sha256(file.read_bytes()).hexdigest())
  if 'preflight_refused' in x:out.append(dict(base,physical_ticks=x['physical_ticks'],preflight_refused=x['preflight_refused'],planned=x['planned']));continue
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
  try:
   trees=[c.dendrite for c in core.moe_cortex.columns];codecs=tuple(BranchCodec.fit(t,tuple(d['positions'])) for t,d in zip(trees,x['codecs']));assert all(c.map_sha==d['map_sha'] for c,d in zip(codecs,x['codecs']));event=opportunities(x['anchor']['frames']);early=np.zeros_like(event);early[:3]=True
   maps={n:plan(codecs,op,support_version='Y451-fixed-factual-facets',method='facet',min_active_facets=4) for n,op in [('event',event),('early',early)]};assert all(v.map_sha==x['maps'][n]['map_sha'] for n,v in maps.items())
   w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);by={};physical=x['anchor']['physical_ticks']
   for r in x['runs']:
    q=QualifiedPacket.issue(m,tuple(r['source_address']));assert q.packet.source_pin==r['source'] and q.packet.h_sha==r['field_sha'] and np.array_equal(q.packet.h().ravel(),r['field']);physical+=r['physical_ticks'];name='event' if r['mode']=='stock' else r['mode'].split('_')[0];mp=maps[name]
    full,seen,qualified,slots=recover(mp,trees,r['rows'],r['frames'],r['scale'],require_events=False);gated,observed,_,_=recover(mp,trees,r['rows'],r['frames'],r['scale'],require_events=True);f=q.packet.h().reshape(2,128);e=r['event_receipt'];assert qualified==e['qualified_slots'] and slots==e['total_slots'] and bool(np.all(observed[f>0]))==e['event_complete'];assert abs(np.max(abs(full-f))-e['full_max_error'])<1e-14
    s=b''.join(unpack(q['spikes']).tobytes() for q in r['frames']);v=b''.join(unpack(q['mesh']).tobytes() for q in r['frames']);ev=sum(int((unpack(q['source'])>=0).sum()) for q in r['frames']);sp=sum(int(unpack(q['spikes']).sum()) for q in r['frames']);rec=dict(mode=r['mode'],qualified_slots=qualified,total_slots=slots,observed_support=int(np.count_nonzero(observed&(f>0))),required_support=int((f>0).sum()),event_complete=bool(np.all(observed[f>0])),full_error=float(np.max(abs(full-f))),event_error=float(np.max(abs(gated-f))),spikes=sp,mesh_events=ev,spike_sha=sha256(s).hexdigest(),mesh_sha=sha256(v).hexdigest(),exact=exact(r),dose=sums(r));by.setdefault(r['source'],{})[r['mode']]=rec
   groups={};pairs={}
   for mode in ('stock','event_temporal','event_sham','early_temporal','early_sham'):
    rr=[z[mode] for z in by.values()];groups[mode]=dict(sources=len(rr),qualified_slots=sum(q['qualified_slots'] for q in rr),total_slots=sum(q['total_slots'] for q in rr),observed_support=sum(q['observed_support'] for q in rr),required_support=sum(q['required_support'] for q in rr),event_complete=sum(q['event_complete'] for q in rr),full_error=max(q['full_error'] for q in rr),event_error=max(q['event_error'] for q in rr),spikes=sum(q['spikes'] for q in rr),mesh_events=sum(q['mesh_events'] for q in rr),distinct_spikes=len({q['spike_sha'] for q in rr}),distinct_mesh=len({q['mesh_sha'] for q in rr}))
   for n in ('event','early'):
    pairs[n]=sum(z[n+'_temporal']['exact'] and z[n+'_sham']['exact'] and z[n+'_temporal']['dose']==z[n+'_sham']['dose'] for z in by.values())
   res=dict(base,physical_ticks=physical,anchor_event_slots=[list(map(int,np.flatnonzero(event[:,z,0]))) for z in range(2)],groups=groups,exact_matched_pairs=pairs);out.append(res);print(seed,physical,groups,pairs,flush=True)
  finally:core.close()
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
