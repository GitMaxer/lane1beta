"""Independent archive audit of true warm-up, exact slot dose and actual branch response."""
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
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack,pin
from experiments.knowledge_core_unification.yellow.y446.weighted import schedule
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def qsum(a):return sum(Fraction(float(v)) for v in a.ravel())

def check_frame(f):
 sp=unpack(f['spikes']);src=unpack(f['source']);me=unpack(f['mesh']);z=unpack(f['zone_state'])
 if sp.shape!=(2,1,128) or not np.isin(sp,[0,1]).all() or src.dtype.kind not in 'iu' or z.shape!=(2,3) or any(np.any((z[:,i]<0)|(z[:,i]>1)) for i in (0,1)):raise ValueError('invalid physical frame')
 return int(sp.sum()),int((src>=0).sum()),sp.tobytes(),me.tobytes()

def verify_warm(x):
 warm=x['warmup'];queries=warm['queries'];physical=0
 if len(queries)!=4 or warm['physical_ticks']!=32 or warm['birth_sha']==warm['warmed_sha'] or x['baseline']!=warm['warmed_sha'] or x['baseline_rng']!=warm['warmed_rng'] or x['warmed_final_sha']!=x['baseline'] or x['final_warmed_clocks']!=[32,32] or x['monitored_learning_unchanged'] is not True:raise ValueError('actual committed warm checkpoint mismatch')
 prev=warm['birth_sha'];warm_spikes=warm_events=0
 for i,c in enumerate(queries):
  if c['query']!=i or c['before']!=prev or c['start']!=[i*8,i*8] or c['end']!=[(i+1)*8,(i+1)*8] or len(c['frames'])!=8 or [f['tick'] for f in c['frames']]!=list(range(i*8+1,(i+1)*8+1)):raise ValueError('warm-up clock/state chain gap')
  prev=c['after'];physical+=8
  for f in c['frames']:
   sp,ev,*_=check_frame(f);warm_spikes+=sp;warm_events+=ev
 if prev!=warm['warmed_sha']:raise ValueError('warm state chain mismatch')
 last=queries[-1]['frames'][-1];pool=x['current_pool'];presented=unpack(pool['presented_zone']);atp=np.asarray(pool['zone_atp']);ado=np.asarray(pool['zone_ado'])
 if pool['tick']!=32 or pool['last_frame_sha']!=pin(last) or x['observation_pin']!=pin(pool) or pool['presented_zone']!=last['zone_state'] or not np.all(np.isfinite(np.r_[atp,ado])) or np.any((np.r_[atp,ado]<0)|(np.r_[atp,ado]>1)) or abs(atp.mean()-pool['atp_mean'])>1e-14:raise ValueError('current pool/frame mismatch')
 return warm,physical,warm_spikes,warm_events,atp,ado,presented,pool

def audit(file,assets):
 raw=file.read_bytes();x=json.loads(raw);seed=x['seed'];base=dict(seed=seed,raw_sha=sha256(raw).hexdigest(),planned=4)
 if 'preflight_refused' in x:return dict(base,preflight_refused=x['preflight_refused'],physical_ticks=0)
 if x.get('status')!='complete':raise ValueError('unfinished warmed trial archive')
 warm,physical,warm_spikes,warm_events,atp,ado,presented,pool=verify_warm(x)
 anchor=x['anchor'];physical+=anchor['physical_ticks'];af=anchor['frames'][0]
 if anchor['physical_ticks']!=8 or [f['tick'] for f in anchor['frames']]!=list(range(33,41)):raise ValueError('warmed stock anchor clock mismatch')
 for f in anchor['frames']:check_frame(f)
 for rows in anchor['rows']:
  if len(rows)!=8 or any(np.any(unpack(v['delivered'])) or np.any(unpack(v['realized'])) for v in rows):raise ValueError('warmed stock anchor sidecar not zero')
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  trees=[c.dendrite for c in core.moe_cortex.columns];codecs=[BranchCodec.fit(t,tuple(d['positions'])) for t,d in zip(trees,x['codecs'])]
  if not all(c.map_sha==d['map_sha'] for c,d in zip(codecs,x['codecs'])):raise ValueError('native branch map mismatch')
  w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);records=[]
  if len(x['pairs'])!=4 or {r['source_index'] for r in x['pairs']}!=set(range(8,12)):raise ValueError('planned source attempt absent')
  for pp in x['pairs']:
   info={k:pp[k] for k in pp if k!='runs'};info['arms']=[]
   q=QualifiedPacket.issue(m,tuple(pp['source_address']));p=q.validate(m)
   if (p.source_pin,p.h_sha)!=(pp['source'],pp['source_field_sha']):raise ValueError('actual source/field proof mismatch')
   info['g_delta_max']=float(np.max(abs(np.asarray(pp['g_adaptive'])-np.asarray(pp['g_frozen'])))) if pp['adaptive_status']==pp['frozen_status']=='configured_only' else None
   if not pp['runs']:
    if not pp.get('refused'):raise ValueError('silent absent arm')
    info['exact_matched']=False;records.append(info);continue
   if tuple(r['mode'] for r in pp['runs'])!=('adaptive','chemical_frozen','sham'):raise ValueError('missing planned control arm')
   exact=[];masses=[];spikes=[];mesh=[];drives=[]
   for arm in pp['runs']:
    physical+=arm['completed_physical_ticks']
    if arm['status']!='complete':
     for f in arm.get('partial_frames',[]):check_frame(f)
     if len(arm.get('partial_frames',[]))!=arm['completed_physical_ticks']:raise ValueError('partial actual frame count mismatch')
     info['arms'].append(dict(mode=arm['mode'],status=arm['status'],reason=arm.get('reason'),completed=arm['completed_physical_ticks']));exact.append(False);continue
    r=arm['receipt'];mode=arm['mode'];gain=pp['g_frozen'] if mode=='chemical_frozen' else pp['g_adaptive']
    if arm['gain']!=gain or r['field_sha']!=p.h_sha or r['source']!=p.source_pin or r['physical_ticks']!=8 or not r['complete'] or [f['tick'] for f in r['frames']]!=list(range(33,41)):raise ValueError('actual warmed arm clock/source mismatch')
    f=np.array(r['field']).reshape(2,128)
    if not np.array_equal(f,p.h().reshape(2,128)):raise ValueError('altered actual factual field')
    ds,sc,units=schedule(codecs,f,gain,sham=mode=='sham')
    if tuple(tuple(v) for v in arm['mass_units'])!=units or tuple(tuple(v) for v in arm['slot_scales'])!=sc:raise ValueError('configured schedule receipt mismatch')
    first_match=r['frames'][0]==af
    if first_match!=arm['first_anchor_match']:raise ValueError('first neutral slot receipt mismatch')
    rec=[];mass=[];drive=[];adjusted=0;ok=True
    for z,(rows,c,t) in enumerate(zip(r['rows'],codecs,trees)):
     if len(rows)!=8:raise ValueError('missing mandatory branch calls')
     first=rows[1:4];dts={d['dt'] for d in first}
     if len(dts)!=1:raise ValueError('branch step mismatch')
     rr=c.recover(t,[unpack(k['prior_v'])[0] for k in first],[unpack(k['branch_v'])[0] for k in first],[unpack(k['raw_input'])[0] for k in first],dts.pop(),1.)
     for j,pos in enumerate(c.positions):
      scale=sc[z][j//c.k];gg=gain[(z*128+pos)//32]
      if gg:rr[pos]/=scale*gg
     rec.append(rr)
     for j,k in enumerate(rows):
      if k['index']!=j or k['tick']!=[33+j,33+j]:raise ValueError('actual branch clock mismatch')
      conf=unpack(k['delivered']);got=unpack(k['realized']).reshape(conf.shape);expected=ds[z][j] if j<len(ds[z]) else np.zeros_like(conf)
      status=k['adjust_status'];ok&=bool(status['status']=='exact' and np.array_equal(conf,got) and np.array_equal(conf>0,expected>0) and qsum(conf)==qsum(expected))
      if np.any(expected>0):
       ulp=np.abs(conf.view(np.uint32).astype(np.int64)-expected.view(np.uint32).astype(np.int64));ok&=bool(ulp.max()<=16)
      if j not in (1,2,3) and np.any(conf):raise ValueError('nonzero unplanned drive')
      mass.append(str(qsum(got)));drive.append(got.tobytes());adjusted+=int(status['changed'])
    events=[];sp=[];me=[];spn=evn=0
    for row in r['frames']:
     s,e,ss,mm=check_frame(row);spn+=s;evn+=e;sp.append(ss);me.append(mm);events.append(bool(s and e))
    exact.append(bool(ok and first_match));masses.append(mass);spikes.append(b''.join(sp));mesh.append(b''.join(me));drives.append(b''.join(drive))
    info['arms'].append(dict(mode=mode,status='complete',first_anchor_match=first_match,exact_realized=bool(ok),max_field_error=float(np.max(abs(np.stack(rec)-f))),spikes=spn,mesh_events=evn,event_mask=events,adjusted_ulps=adjusted,dose=mass,drive_sha=sha256(drives[-1]).hexdigest()))
   matched=bool(len(exact)==3 and all(exact) and len(masses)==3 and masses[0]==masses[1]==masses[2]);info['exact_matched']=matched
   if matched:info.update(adaptive_frozen_distinct_drive=drives[0]!=drives[1],adaptive_frozen_distinct_spikes=spikes[0]!=spikes[1],adaptive_frozen_distinct_mesh=mesh[0]!=mesh[1],adaptive_sham_distinct_spikes=spikes[0]!=spikes[2],adaptive_sham_distinct_mesh=mesh[0]!=mesh[2])
   records.append(info)
  return dict(base,physical_ticks=physical,warmup_ticks=32,warmup_spikes=warm_spikes,warmup_mesh_events=warm_events,warmed_baseline=x['baseline'],current_atp=atp.tolist(),current_ado=ado.tolist(),global_ado=pool['global_ado'],presented_atp=presented[:,0].tolist(),presented_ado=presented[:,1].tolist(),current_vs_presented_max=float(np.max(abs(np.c_[atp,ado]-presented[:,:2]))),records=records)
 finally:core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();torch.set_num_threads(1)
 out=[audit(f,a.assets) for f in a.inputs];a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
