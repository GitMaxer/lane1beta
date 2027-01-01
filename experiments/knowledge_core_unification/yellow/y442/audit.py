"""Current factual support + actual anchor chemistry archive/read-only planning audit."""
import argparse,json,collections
from hashlib import sha256
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y425.zone_activation import Topology
from experiments.knowledge_core_unification.yellow.y428.routed_resonance import JoinPin,PhysicalMap
from experiments.knowledge_core_unification.yellow.y432.adaptive_cover import Observation as CAL
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
if __package__:
 from .physio_cover import unpack,frame_observation,choose_pair,temporal_feasibility
else:
 from physio_cover import unpack,frame_observation,choose_pair,temporal_feasibility

def audit(file,expected=None,live=False):
 raw=file.read_bytes();sha=sha256(raw).hexdigest();x=json.loads(raw);seed=x['seed']
 if expected is not None and sha!=expected:raise ValueError('raw archive SHA mismatch')
 if x.get('rollback_exact') is not True:raise ValueError('native rollback missing')
 # Archive baseline identifier is raw-file pin, not a native state hash;
 # only live anchor includes actual native baseline pin.
 baseline=x['baseline'] if live else 'archive:'+sha
 if live and not baseline:raise ValueError('live native snapshot pin missing')
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed)
 runs=[r for r in x['runs'] if r['mode']=='stock'];used={r['source_address'][5] for r in runs};cal=tuple(CAL(QualifiedPacket.issue(m,(*HOME,'sense','agent',s,'patient')),m,'cal-'+s) for s in sorted(w.states) if s not in used)
 mp=PhysicalMap.contiguous();top=Topology('fixed-8-unit-cost',(1,)*8,());out=[];geometry_cache={}
 codecs=[BranchCodec(tuple(c['positions']),tuple(c['electrodes']),tuple(c['gains']),c['width'],c['k'],c['map_sha']) for c in x['codecs']]
 for r in runs:
  q=QualifiedPacket.issue(m,tuple(r['source_address']));p=q.validate(m)
  if p.source_pin!=r['source'] or p.h_sha!=r['field_sha'] or not np.array_equal(np.asarray(r['field']).reshape(64,4),p.h()) or not r['complete'] or r['physical_ticks']!=len(r['frames']) or r['physical_ticks']!=8:raise ValueError('actual anchor source/clock mismatch')
  h=unpack(r['cleanup'][0]['q']);join=JoinPin.capture(h,q,m,mp,top)
  observations=[];decisions=[]
  for i,f in enumerate(r['frames']):
   # Actual native branch-step opportunities with exact clock and zero drive.
   if len(r['rows'])!=2 or len(f['active'])!=2:raise ValueError('missing native tree calls')
   for z,rs in enumerate(r['rows']):
    if len(rs)!=8 or rs[i]['index']!=i or rs[i]['tick']!=[f['tick'],f['tick']] or np.any(unpack(rs[i]['delivered'])) or np.any(unpack(rs[i]['realized'])) or unpack(rs[i]['raw_input']).shape[-1]!=codecs[z].width or unpack(rs[i]['branch_v']).shape[-1]!=codecs[z].k:raise ValueError('actual branch opportunity/zero sidecar mismatch')
   o=frame_observation(f,owner=str(seed),seed=seed,baseline=baseline,zone_state=f.get('zone_state') if live else None);observations.append(o)
   pp=choose_pair(h,q,m,join,mp,top,cal,o,expected_owner=str(seed),expected_seed=seed,expected_baseline=baseline,expected_tick=f['tick'],budget=8)
   u,v=pp.adaptive,pp.frozen
   delta=float(np.max(abs(np.asarray(u.gains)-np.asarray(v.gains)))) if u.drive is not None and v.drive is not None else None
   decisions.append(dict(tick=o.tick,frame_sha=o.frame_sha,scope=o.scope,phase=o.phase,atp_global=o.atp_mean,ado_global=o.ado_global,zone_atp=o.zone_atp,zone_ado=o.zone_ado,active=o.active,event_columns=o.event_columns,required_columns=pp.required_columns,effective_atp=pp.effective_atp,effective_ado=pp.effective_ado,common_budget=pp.common_budget,adaptive=u.status,frozen=v.status,adaptive_reason=u.reason,frozen_reason=v.reason,adaptive_zones=u.zones,frozen_zones=v.zones,matched_cost=pp.matched_cost,adaptive_cost=u.cost,frozen_cost=v.cost,adaptive_g=u.gains,frozen_g=v.gains,max_gain_delta=delta,full_support=u.support_complete and v.support_complete,physical_status=pp.physical_status,delivery_permitted=pp.delivery_permitted))
  key=(q.packet.source_pin,tuple((o.active,o.event_columns) for o in observations))
  if key not in geometry_cache:geometry_cache[key]=temporal_feasibility(codecs,observations,qualified=q,memory=m)
  out.append(dict(source=q.address[5],source_pin=p.source_pin,h_sha=p.h_sha,source_ingress=join.ingress_sha,decisions=decisions,temporal=geometry_cache[key]))
 return dict(seed=seed,raw_sha=sha,baseline=baseline,scope='live_actual_current_zone_anchor' if live else 'archived_global_only_anchor',original_ticks=sum(r['physical_ticks'] for r in runs),source_count=len(out),sources=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('--y433-compact',type=Path);p.add_argument('--y433',type=Path,nargs='*',default=[]);p.add_argument('--y438-dose',type=Path);p.add_argument('--y438',type=Path,nargs='*',default=[]);p.add_argument('--live',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=[]
 for paths,meta in ((a.y433,a.y433_compact),(a.y438,a.y438_dose)):
  if paths:
   pins={r['seed']:r['raw_sha'] for r in json.loads(meta.read_text())}
   for f in paths:
    seed=json.loads(f.read_text())['seed'];out.append(audit(f,pins[seed]));print('audited',seed,flush=True)
 if a.live:out.append(audit(a.live,live=True))
 a.out.write_text(json.dumps(dict(scope='detached g choices from actually observed native chemistry anchor; no delivery or learning',owners=out),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
