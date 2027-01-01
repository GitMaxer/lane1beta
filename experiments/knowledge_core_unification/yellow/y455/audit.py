"""Independent actual warmed event-aligned g receipt audit; no native replay."""
import argparse,json,random
from hashlib import sha256
from pathlib import Path
from fractions import Fraction
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan,PacketPin
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y448.audit import verify_warm,check_frame,qsum
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
if __package__:
 from .weighted_event import schedule_event,recover_event
else:
 from weighted_event import schedule_event,recover_event

def audit(file,assets):
 raw=file.read_bytes();x=json.loads(raw);seed=x['seed'];base=dict(seed=seed,raw_sha=sha256(raw).hexdigest(),planned=4)
 if 'preflight_refused' in x and not x.get('warmup'):return dict(base,preflight_refused=x['preflight_refused'],physical_ticks=0)
 if x.get('status')!='complete':raise ValueError('incomplete native study')
 warm,physical,warm_spikes,warm_events,atp,ado,presented,pool=verify_warm(x);anchor=x['anchor'];physical+=anchor['physical_ticks'];af=anchor['frames'][0]
 if anchor['physical_ticks']!=8 or [f['tick'] for f in anchor['frames']]!=list(range(33,41)):raise ValueError('warmed stock anchor clock mismatch')
 for f in anchor['frames']:check_frame(f)
 for rows in anchor['rows']:
  if len(rows)!=8 or any(np.any(unpack(v['delivered'])) or np.any(unpack(v['realized'])) for v in rows):raise ValueError('warmed stock anchor carried drive')
 actual=opportunities(anchor['frames']);neutral_first=x.get('neutral_first',True);event=actual.copy()
 if neutral_first:event[0]=False
 if actual.tolist()!=x['anchor_event_mask'] or event.tolist()!=x['planned_event_mask']:raise ValueError('anchor event mask mismatch')
 slots=[list(map(int,np.flatnonzero(event[:,z,:].any(1)))) for z in range(2)]
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  trees=[c.dendrite for c in core.moe_cortex.columns];codecs=tuple(BranchCodec.fit(t,tuple(d['positions'])) for t,d in zip(trees,x['codecs']))
  if not all(c.map_sha==d['map_sha'] for c,d in zip(codecs,x['codecs'])):raise ValueError('actual native branch map mismatch')
  try:mapping=plan(codecs,event,support_version='Y455-warmed-event-factual-facets-neutral0' if neutral_first else 'Y455-warmed-event-factual-facets-full8',method='facet',min_active_facets=4)
  except ValueError as ex:
   if 'preflight_refused' not in x or x['pairs'] or 'prospective_event_capacity:' not in x['preflight_refused']:raise
   return dict(base,neutral_first=neutral_first,physical_ticks=physical,preflight_refused=x['preflight_refused'],planned_event_slots=slots,anchor_slots=[list(map(int,np.flatnonzero(actual[:,z,:].any(1)))) for z in range(2)],current_atp=atp.tolist(),current_ado=ado.tolist())
  if 'preflight_refused' in x or mapping.map_sha!=x['map']['map_sha'] or [[list(v) for v in rr] for rr in mapping.assignments]!=x['map']['assignments']:raise ValueError('actual source-free mapping mismatch')
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);records=[]
  if len(x['pairs'])!=4 or {r['source_index'] for r in x['pairs']}!=set(range(8,12)):raise ValueError('planned source attempt absent')
  for pp in x['pairs']:
   info={k:pp[k] for k in pp if k!='runs'};info['arms']=[]
   q=QualifiedPacket.issue(m,tuple(pp['source_address']));p=q.validate(m);qpin=PacketPin.capture(q,m)
   if (p.source_pin,p.h_sha)!=(pp['source'],pp['source_field_sha']):raise ValueError('actual source proof mismatch')
   info['g_delta_max']=float(np.max(abs(np.asarray(pp['g_adaptive'])-np.asarray(pp['g_frozen'])))) if pp['adaptive_status']==pp['frozen_status']=='configured_only' else None
   if not pp['runs']:
    if not pp.get('refused'):raise ValueError('silent absent planned arm')
    info['exact_matched']=False;info['event_qualified_matched']=False;records.append(info);continue
   if tuple(r['mode'] for r in pp['runs'])!=('adaptive','chemical_frozen','sham'):raise ValueError('missing planned control arm')
   exact=[];event_complete=[];masses=[];spikes=[];mesh=[];drives=[]
   for arm in pp['runs']:
    physical+=arm['completed_physical_ticks']
    if arm['status']!='complete':
     for f in arm.get('partial_frames',[]):check_frame(f)
     if len(arm.get('partial_frames',[]))!=arm['completed_physical_ticks'] or [f['tick'] for f in arm.get('partial_frames',[])]!=list(range(33,33+arm['completed_physical_ticks'])):raise ValueError('partial actual frame count mismatch')
     fail=arm['adjustments'][-1];_,check=allocate(unpack(fail['actual_input']),unpack(fail['requested_delta']))
     if check['status']!=fail['status'] or check['status']=='exact' or fail['clock']!=[33+arm['completed_physical_ticks']]*2:raise ValueError('independent exact ULP refusal mismatch')
     info['arms'].append(dict(mode=arm['mode'],status=arm['status'],reason=arm.get('reason'),completed=arm['completed_physical_ticks'],partial_ticks=[f['tick'] for f in arm.get('partial_frames',[])],refusal_clock=arm['adjustments'][-1].get('clock')));exact.append(False);event_complete.append(False);continue
    r=arm['receipt'];mode=arm['mode'];gain=pp['g_frozen'] if mode=='chemical_frozen' else pp['g_adaptive']
    if arm['gain']!=gain or r['field_sha']!=p.h_sha or r['source']!=p.source_pin or r['physical_ticks']!=8 or not r['complete'] or [f['tick'] for f in r['frames']]!=list(range(33,41)):raise ValueError('actual warmed arm clock/source mismatch')
    f=np.array(r['field']).reshape(2,128)
    if not np.array_equal(f,p.h().reshape(2,128)):raise ValueError('altered actual factual field')
    ds,sc,units=schedule_event(mapping,q,m,qpin,gain,event,sham=mode=='sham',neutral_first=neutral_first)
    if tuple(tuple(v) for v in arm['mass_units'])!=units or tuple(tuple(v) for v in arm['slot_scales'])!=sc:raise ValueError('configured event schedule mismatch')
    first_match=r['frames'][0]==af
    if first_match!=arm['first_anchor_match']:raise ValueError('first slot receipt mismatch')
    first_input_match=all(rr[0]['raw_input']==anchor['rows'][z][0]['raw_input'] for z,rr in enumerate(r['rows']))
    if first_input_match!=arm.get('first_input_match',first_input_match):raise ValueError('first slot actual input receipt mismatch')
    first_control=first_match if neutral_first else first_input_match
    mass=[];drive=[];adjusted=0;ok=True
    for z,rows in enumerate(r['rows']):
     if len(rows)!=8:raise ValueError('missing mandatory branch calls')
     for j,k in enumerate(rows):
      if k['index']!=j or k['tick']!=[33+j,33+j]:raise ValueError('actual branch clock mismatch')
      conf=unpack(k['delivered']);got=unpack(k['realized']).reshape(conf.shape);expected=ds[z][j]
      status=k['adjust_status'];ok&=bool(status['status']=='exact' and np.array_equal(conf,got) and np.array_equal(conf>0,expected>0) and qsum(conf)==qsum(expected))
      if np.any(expected>0):
       ulp=np.abs(conf.view(np.uint32).astype(np.int64)-expected.view(np.uint32).astype(np.int64));ok&=bool(ulp.max()<=16)
      if not np.any(expected) and np.any(conf):raise ValueError('unplanned event slot sidecar')
      mass.append(str(qsum(got)));drive.append(got.tobytes());adjusted+=int(status['changed'])
    er=recover_event(mapping,trees,r['rows'],r['frames'],sc,gain,f)
    if er!=arm['event_receipt']:raise ValueError('actual event-qualified inverse receipt mismatch')
    sp=[];me=[];spn=evn=0
    for row in r['frames']:
     s,e,ss,mm=check_frame(row);spn+=s;evn+=e;sp.append(ss);me.append(mm)
    exact.append(bool(ok and first_control));event_complete.append(bool(er['event_complete'] and er['qualified_slots']==er['total_slots']));masses.append(mass);spikes.append(b''.join(sp));mesh.append(b''.join(me));drives.append(b''.join(drive))
    info['arms'].append(dict(mode=mode,status='complete',first_anchor_match=first_match,first_input_match=first_input_match,exact_realized=bool(ok),spikes=spn,mesh_events=evn,adjusted_ulps=adjusted,dose=mass,drive_sha=sha256(drives[-1]).hexdigest(),**{k:v for k,v in er.items() if k!='actual_event_mask'},actual_event_slots=[list(map(int,np.flatnonzero(np.asarray(er['actual_event_mask'])[:,z,:].any(1)))) for z in range(2)]))
   matched=bool(len(exact)==3 and all(exact) and len(masses)==3 and masses[0]==masses[1]==masses[2]);info['exact_matched']=matched;info['event_qualified_matched']=bool(matched and len(event_complete)==3 and all(event_complete))
   if matched:info.update(adaptive_frozen_distinct_drive=drives[0]!=drives[1],adaptive_frozen_distinct_spikes=spikes[0]!=spikes[1],adaptive_frozen_distinct_mesh=mesh[0]!=mesh[1],adaptive_sham_distinct_spikes=spikes[0]!=spikes[2],adaptive_sham_distinct_mesh=mesh[0]!=mesh[2]);records.append(info)
   else:records.append(info)
  return dict(base,neutral_first=neutral_first,physical_ticks=physical,warmup_ticks=32,warmup_spikes=warm_spikes,warmup_mesh_events=warm_events,warmed_baseline=x['baseline'],current_atp=atp.tolist(),current_ado=ado.tolist(),global_ado=pool['global_ado'],planned_event_slots=slots,anchor_slots=[list(map(int,np.flatnonzero(actual[:,z,:].any(1)))) for z in range(2)],records=records)
 finally:core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();torch.set_num_threads(1)
 out=[audit(f,a.assets) for f in a.inputs];a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
