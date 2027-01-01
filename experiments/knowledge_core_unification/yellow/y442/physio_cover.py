"""Independent g from ACTUAL observed chemistry and complete support geometry.

Detached diagnostic only. Never delivers native drive or mutates h, HKB,
chemistry, learned controller or weights. Archive global chemistry does not
become per-zone chemistry. Physical branch/event availability stays separate.
"""
from dataclasses import dataclass
from hashlib import sha256
import json, math
import numpy as np
from experiments.knowledge_core_unification.yellow.y425.zone_activation import Chemistry,fingerprint
from experiments.knowledge_core_unification.yellow.y428.routed_resonance import JoinPin,PhysicalMap
from experiments.knowledge_core_unification.yellow.y432.adaptive_cover import search_cover,observed_masks,zone_masks
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan as temporal_plan, schedule as temporal_schedule, PacketPin, inverse


def pin(v):return sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def _frac(x):
 if isinstance(x,(bool,np.bool_)) or not isinstance(x,(float,int,np.floating,np.integer)) or not math.isfinite(x) or not 0<=x<=1:raise ValueError('bounded measured chemistry')
 return float(x)

def unpack(v):
 raw=bytes.fromhex(v['data']);a=np.frombuffer(raw,dtype=v['dtype']).reshape(v['shape'])
 if sha256(raw).hexdigest()!=v['sha'] or not np.isfinite(a).all():raise ValueError('packed native array mismatch')
 return a

@dataclass(frozen=True)
class Observation:
 owner:str
 seed:int
 baseline:str
 tick:int
 phase:str
 atp_mean:float
 ado_global:float
 zone_atp:tuple|None
 zone_ado:tuple|None
 active:tuple
 spikes:tuple
 mesh_events:int
 frame_sha:str
 scope:str

 def __post_init__(self):
  if any(type(x) is not str or not x for x in (self.owner,self.baseline,self.phase,self.frame_sha)) or self.scope not in ('archive_global','live_zone','synthetic') or type(self.seed) is not int or self.seed<0 or type(self.tick) is not int or self.tick<0:raise ValueError('invalid native observation identity')
  _frac(self.atp_mean);_frac(self.ado_global)
  if self.scope=='archive_global' and (self.zone_atp is not None or self.zone_ado is not None):raise ValueError('archive lacks actual regional chemistry')
  if (self.zone_atp is None)!=(self.zone_ado is None) or self.scope=='live_zone' and self.zone_atp is None:raise ValueError('missing regional chemistry')
  if self.zone_atp is not None:
   if type(self.zone_atp) is not tuple or type(self.zone_ado) is not tuple or len(self.zone_atp)!=2 or len(self.zone_ado)!=2:raise ValueError('expected two physical zones')
   for x in self.zone_atp+self.zone_ado:_frac(x)
   # Native frame global ATP is mean pool; zone_state is FP32 snapshot.
   if abs(sum(self.zone_atp)/2-self.atp_mean)>2e-7:raise ValueError('temporary/global-regional ATP contradiction')
   # Global adenosine and regional ADO are different native quantities; no equality assumption.
  if type(self.active) is not tuple or tuple(sorted(set(self.active)))!=self.active or not self.active or any(type(z) is not int or not 0<=z<2 for z in self.active) or type(self.spikes) is not tuple or len(self.spikes)!=2 or any(type(v) is not int or v<0 for v in self.spikes) or type(self.mesh_events) is not int or self.mesh_events<0 or any(self.spikes[z] for z in range(2) if z not in self.active):raise ValueError('native event/active zone contradiction')

 @property
 def event_columns(self):return tuple(z for z in self.active if self.spikes[z]>0 and self.mesh_events>0)


def frame_observation(frame,*,owner,seed,baseline,zone_state=None):
 """Strict parse of Y433/Y438 frame. zone_state only from native MeshChemicalSnapshot."""
 sp=unpack(frame['spikes']);source=unpack(frame['source']);unpack(frame['mesh'])
 if sp.shape!=(2,1,128) or not np.isin(sp,[0,1]).all() or source.dtype.kind not in 'iu':raise ValueError('native spike/source envelope')
 ch=frame['chem'];g=ch['global_state'];atp=ado=None
 if zone_state is not None:
  z=unpack(zone_state)
  if z.shape!=(2,3) or z.dtype!=np.dtype('float32'):raise ValueError('native zone_state layout')
  atp,ado=tuple(float(v) for v in z[:,0]),tuple(float(v) for v in z[:,1])
 return Observation(owner,seed,baseline,frame['tick'],ch['phase'],g['atp_mean'],g['ado'],atp,ado,tuple(sorted(frame['active'])),tuple(int(v.sum()) for v in sp),int((source>=0).sum()),pin((frame,zone_state)),'archive_global' if zone_state is None else 'live_zone')

@dataclass(frozen=True)
class Choice:
 mode:str
 status:str
 reason:str
 zones:tuple
 edges:tuple
 cost:int|None
 score:float|None
 gains:tuple
 support_complete:bool
 drive:bytes|None

@dataclass(frozen=True)
class Pair:
 observation_sha:str
 scope:str
 common_budget:int
 effective_atp:float
 effective_ado:float
 required_zones:tuple
 required_columns:tuple
 observed_event_columns:tuple
 adaptive:Choice
 frozen:Choice
 matched_cost:bool
 physical_status:str
 # Always false: this is an observation/planning diagnostic, not native authority.
 delivery_permitted:bool=False


def choose_pair(h,qualified,memory,join,physical_map,topology,cal,obs,*,expected_owner,expected_seed,expected_baseline,expected_tick,budget,dose=.9,physiology_penalty=.25):
 if type(obs) is not Observation or (obs.owner,obs.seed,obs.baseline,obs.tick)!=(expected_owner,expected_seed,expected_baseline,expected_tick):raise ValueError('stale/foreign physical observation')
 if type(join) is not JoinPin or join._owner_ref is not memory.owner or join!=JoinPin.capture(h,qualified,memory,physical_map,topology):raise ValueError('current HKB/map/geometry proof required')
 if type(budget) is not int or not 0<=budget<=topology.full_cost or not np.isfinite(dose) or not 0<dose<=1.e6 or not np.isfinite(physiology_penalty) or not 0<=physiology_penalty<=1:raise ValueError('invalid policy constants')
 initial=fingerprint(h);packet=qualified.validate(memory);source=packet.payload
 mandatory=tuple(z for z,m in enumerate(zone_masks(physical_map)) if m&qualified.field_mask)
 col=tuple(physical_map.facet_cells[z[0]][0]//128 for z in physical_map.zone_facets);required_columns=tuple(sorted({col[z] for z in mandatory}))
 atp=min([obs.atp_mean]+(list(obs.zone_atp) if obs.zone_atp is not None else []));ado=max([obs.ado_global]+(list(obs.zone_ado) if obs.zone_ado is not None else []))
 chem=Chemistry(atp,ado);common=min(budget,topology.full_cost*chem.ceiling()//512)
 def no(mode,reason):return Choice(mode,'refused',reason,(),(),None,None,(0.,)*8,False,None)
 def out(a,b):
  if fingerprint(h)!=initial or qualified.validate(memory).payload!=source or join!=JoinPin.capture(h,qualified,memory,physical_map,topology):raise ValueError('h or qualified source changed')
  physical_status='missing_current_event_support' if not set(required_columns)<=set(obs.event_columns) else 'archive_global_only' if obs.scope=='archive_global' else 'observed_event_support_not_delivery_authority'
  return Pair(obs.frame_sha,obs.scope,common,atp,ado,mandatory,required_columns,obs.event_columns,a,b,a.cost is not None and a.cost==b.cost,physical_status)
 if obs.phase!='awake':return out(no('adaptive','nonawake_phase'),no('chemical_frozen','nonawake_phase'))
 if common==0:return out(no('adaptive','metabolic_or_requested_budget'),no('chemical_frozen','metabolic_or_requested_budget'))
 # Respect actual current resource ceiling in both arms. Frozen policy only
 # freezes chemistry coefficients in g, never bypasses physiological safety.
 covers=search_cover(h,qualified,memory,join,physical_map,topology,cal,chem,budget=common,permitted_edges=(),max_candidates=64)
 if covers.omitted_count:return out(no('adaptive','incomplete_alternatives'),no('chemical_frozen','incomplete_alternatives'))
 if covers.feasible_count<2:return out(no('adaptive','insufficient_complete_cover_alternatives'),no('chemical_frozen','insufficient_complete_cover_alternatives'))
 masks,_,_=observed_masks(cal,qualified.address[1],exclude_pins=qualified.pins)
 utility=np.asarray([sum((m&row).bit_count() for row in masks)/(len(masks)*8) for m in zone_masks(physical_map)])
 # Regional terms only if actual per-zone data available. An archive uses
 # identical global deficit in every column, never fabricated zonal values.
 deficits=np.asarray([max(0.,1.-(obs.zone_atp[c] if obs.zone_atp is not None else obs.atp_mean)+(obs.zone_ado[c] if obs.zone_ado is not None else obs.ado_global)) for c in col])
 def one(mode):
  d=deficits if mode=='adaptive' else np.zeros(8)
  # Objective inherits exact CAL source support and cost. Chemistry adds only
  # bounded fixed bias, not learned reward. No observed source answers used.
  ranked=sorted([(float(c.objective)-physiology_penalty*sum(d[z] for z in c.hypothesis.zones),c) for c in covers.candidates],key=lambda v:(-v[0],v[1].cost,v[1].hypothesis.zones))
  if ranked[0][0]-ranked[1][0]<=1e-12:return no(mode,'ambiguous_complete_cover')
  score,c=ranked[0];zs=c.hypothesis.zones
  s=utility[list(zs)]-physiology_penalty*d[list(zs)];invtemp=2*np.clip(atp/(1+ado),.30,1.30) if mode=='adaptive' else 2.
  g=np.zeros(8);w=np.exp(invtemp*(s-s.max()));g[list(zs)]=w/w.sum()
  # Y428-style map, never native delivery authority. Full observed field must
  # survive every positive coordinate and common configured dose normalization.
  f=packet.h();v=np.zeros_like(f);mapped=np.zeros(256,dtype='<f8')
  for z,fs in enumerate(physical_map.zone_facets):v[list(fs)]=f[list(fs)]*g[z]
  if np.any((f>0)&(v<=0)) or not v.sum()>0:return no(mode,'partial_field')
  v=(v/v.sum())*dose
  for i,cells in enumerate(physical_map.facet_cells):mapped[list(cells)]=v[i]
  if not np.isfinite(mapped).all() or abs(mapped.sum()-dose)>1e-12*max(1.,dose) or np.any((mapped>0)&(mapped.astype(np.float32)<=0)):return no(mode,'unrepresentable_configured_dose')
  return Choice(mode,'configured_only','geometry_not_physical_authority',zs,c.hypothesis.edges,c.cost,score,tuple(float(x) for x in g),True,mapped.tobytes())
 return out(one('adaptive'),one('chemical_frozen'))


def temporal_feasibility(codecs,observations,*,slots=3,qualified=None,memory=None,dose=.9):
 """Y436 geometry vs spike-qualified capacity, using observed branch-call slots.

    Observations here are *archive/live anchor* frames with explicit active
    physical columns. Branch-call presence is validated separately by audit.
    No future opportunity or enabled branch is inferred from historical frames.
    """
 if len(observations)<slots or type(slots) is not int or slots<1:raise ValueError('missing mandatory opportunity frame')
 if any(b.tick!=a.tick+1 for a,b in zip(observations,observations[1:])):raise ValueError('nonconsecutive physical frames')
 k=codecs[0].k;analog=np.zeros((slots,2,k),bool);event=analog.copy()
 for i,o in enumerate(observations[:slots]):
  for z in o.active:analog[i,z,:]=True
  for z in o.event_columns:event[i,z,:]=True
 def probe(mask):
  try:
   p=temporal_plan(codecs,mask,support_version='y442-observed-anchor',method='facet',min_active_facets=4)
   result=dict(feasible=True,map_sha=p.map_sha,counts=p.counts)
   if qualified is not None:
    qpin=PacketPin.capture(qualified,memory);drives,scale=temporal_schedule(p,qualified,memory,pin=qpin,dose=dose,actual_opportunities=mask)
    decoded=inverse(p,drives,scale);field=qualified.packet.h().reshape(2,128)
    result.update(configured_field_inverse_error=float(np.max(abs(np.asarray(decoded)-field))),source_pin=qualified.packet.source_pin,configured_mass=float(sum(np.asarray(d).sum(dtype=np.float64) for d in drives)))
   return result
  except ValueError as ex:return dict(feasible=False,reason=str(ex))
 return dict(analog_geometry=probe(analog),event_qualified_geometry=probe(event),active_slots=int(analog.sum()),event_slots=int(event.sum()),physical_delivery=False)
