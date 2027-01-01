"""Retrospective diagnostic on Y433/Y429 actual archives, never a new native run."""
import argparse,json
from hashlib import sha256
from pathlib import Path
from fractions import Fraction
import collections
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
if __package__:
 from .opportunity_credit import Slot
else:
 from opportunity_credit import Slot

def unpack(v):
 b=bytes.fromhex(v['data']);a=np.frombuffer(b,dtype=v['dtype']).reshape(v['shape'])
 if sha256(b).hexdigest()!=v['sha'] or not np.isfinite(a).all():raise ValueError('raw tensor digest')
 return a

def dosage(a):return sum((Fraction(float(v)) for v in a.ravel()),Fraction())

def y433(raw,compact):
 pin=sha256(raw.read_bytes()).hexdigest();x=json.loads(raw.read_text());seed=x['seed'];summary=next(r for r in compact if r['seed']==seed)
 if pin!=summary['raw_sha'] or not x['rollback_exact']:raise ValueError('Y433 archive mismatch')
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);groups={}
 for r in x['runs']:
  q=QualifiedPacket.issue(m,tuple(r['source_address']));p=q.validate(m)
  if r['source']!=p.source_pin or r['field_sha']!=p.h_sha or not np.array_equal(np.asarray(r['field']).reshape(64,4),p.h()) or not r['complete'] or (r['physical_ticks']!=8 or len(r['frames'])!=8):raise ValueError('actual HKB field coverage mismatch')
  slots=[];ticks=[]
  for i,f in enumerate(r['frames']):
   spikes=unpack(f['spikes']);events=unpack(f['source']);unpack(f['mesh']);ticks.append(f['tick'])
   if spikes.shape!=(2,1,128) or not np.isin(spikes,[0,1]).all() or events.dtype.kind not in 'iu':raise ValueError('actual spike/source envelope')
   doses=[]
   for z,rs in enumerate(r['rows']):
    if len(rs)!=8 or rs[i]['index']!=i or rs[i]['tick']!=[f['tick'],f['tick']]:raise ValueError('actual branch clock mismatch')
    for key in ('delivered','realized','prior_v','raw_input','branch_v','branch','integrated'):unpack(rs[i][key])
    doses.append(dosage(unpack(rs[i]['realized'])))
   if i>=3 and any(doses):raise ValueError('unplanned delivered dose')
   ch=f['chem']['global_state'];slots.append(Slot(i,tuple(sorted(f['active'])),tuple(int(a.sum()) for a in spikes),int((events>=0).sum()),tuple(doses),ch['atp_mean'],ch['ado']))
  if any(b!=a+1 for a,b in zip(ticks,ticks[1:])):raise ValueError('physical frame gap')
  groups.setdefault(r['source'],{})[r['mode']]=slots
 if len(groups)!=4 or any(set(g)!={'stock','temporal','collapsed','sham'} for g in groups.values()):raise ValueError('source arm inventory')
 results=[]
 for source,g in groups.items():
  masks={k:tuple(s.event for s in v) for k,v in g.items()};anchor=masks['stock'];t=g['temporal'];z=g['sham'];same_slots=all(a.total==b.total for a,b in zip(t,z));same_window=sum(a.total for a in t)==sum(a.total for a in z)
  op=any(anchor[:3]) and all(all(mask[i] for i,v in enumerate(anchor) if v) for mask in masks.values())
  results.append(dict(source=source,anchor_opportunities=[i for i,v in enumerate(anchor) if v],all_masks=masks,original_strict=all(all(v) for v in masks.values()),response_only_opportunity=op,exact_window_dose=same_window,exact_slot_dose=same_slots,slot_dose_temporal=[str(s.total) for s in t],slot_dose_sham=[str(s.total) for s in z],slot_dose_collapsed=[str(s.total) for s in g['collapsed']],quality_available=False,chemical_frozen_available=False,credit=False))
 return dict(seed=seed,raw_sha=pin,physical_ticks=sum(r['physical_ticks'] for r in x['runs']),sources=results)

def y429(raw):
 x=json.loads(raw.read_text());out=[]
 if x.get('status')!='complete':raise ValueError('Y429 incomplete actual run')
 for phase,rows in x['read'].items():
  for r in rows:
   g=r['generation'];quality=g['rows'][0];masks=[]
   if g['registered_vocab_count']!=50257 or g['observed_rollout_receipts_verified'] is not True or not r['rollback_exact'] or quality['native_surface_verified'] is not True:raise ValueError('actual generation qualification missing')
   for f in r['rows']:
    sp=unpack(f['spikes']);ms=unpack(f['mesh_source']);n=int((ms>=0).sum())
    if n!=f['current_events'] or not np.isin(sp,[0,1]).all():raise ValueError('Y429 actual physical row mismatch')
    masks.append(bool(sp.sum()>0 and n>0))
   complete=quality['completed_correct'];empty=quality['empty'];eos=quality['learned_eos']
   if complete and (empty or not eos):raise ValueError('invalid native response quality')
   out.append(dict(phase=phase,source=quality['case_id'],arm=r['arm'],opportunity_count=sum(masks),mandatory=len(masks),empty=empty,eos=eos,complete=complete,credit=False))
 return dict(raw_sha=sha256(raw.read_bytes()).hexdigest(),seed=x['seed'],reads=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('--compact',type=Path,required=True);p.add_argument('--y433',type=Path,nargs='+',required=True);p.add_argument('--y429',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 c=json.loads(a.compact.read_text());x=[y433(r,c) for r in a.y433];y=y429(a.y429);a.out.write_text(json.dumps(dict(scope='archive consistency and retrospective diagnostic only; no prospective opportunity preregistration in original experiments',y433=x,y429=y),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
