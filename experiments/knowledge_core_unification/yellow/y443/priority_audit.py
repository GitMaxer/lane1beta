"""Independent native source-priority candidate/actual mask, grid-cost and
first production frame audit. Equal within-source intervention is distinct
from equal cross-source dose; source admission confounds are explicit.
"""
from hashlib import sha256
from pathlib import Path
import argparse,json
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from .anchor_audit import audit as anchor_audit
from experiments.knowledge_core_unification.yellow.y391.guard import BASE,Q,CAP,GUARD

def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).reshape(v['shape'])

def audit(doc):
 out=anchor_audit(doc);w=world(doc['seed']+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=doc['seed']);table={};stats=dict(calls=0,admitted=0,refused=0,identical_masks=0,admitted_source_support=0,tonic_l1=0.,max_margin_error=0.);pairs=[]
 for rec in doc['read']['B']:
  packet=QualifiedPacket.issue(m,tuple(rec['source_address'])).packet;assert packet.h_sha==rec['h_sha'] and packet.source_pin==rec['source_pin'];src=rec['source_address'][5];arm=rec['arm'];assert (src,arm) not in table;table[src,arm]=rec
  d=rec['decoder_first_tick'];assert d['tick']==rec['generation']['rows'][0]['raw_decisions'][0]['physical_observation']['frame_ticks'][0];assert d['clocks'][1]==[d['clocks'][0][0]+1,d['clocks'][0][1]+1];assert int((unpack(d['mesh_source'])>=0).sum())==d['current_events']
  assert set(d['columns'])==set(d['pyramidal'])==set(map(str,d['active']))
  if arm.startswith('continued'):assert abs(d['delivered_configured_ampa']-.4)<1e-7
  else:assert d['delivered_configured_ampa']==0
  assert abs(sum(float(unpack(x['drive']).sum()) for x in d['columns'].values())-d['delivered_configured_ampa'])<1e-7
  for i,r in enumerate(rec['rows']):
   for z,p in r['pyramidal'].items():
    v=p['local']
    if not v:continue
    stats['calls']+=1;assert v['anchor_target']==rec['anchor_targets'][i][int(z)]
    if 'candidates' not in v:assert not v['admitted_mask'];stats['refused']+=1;continue
    gap=np.asarray(v['predictor_gap']);slope=np.asarray(v['predictor_slope']);e=np.asarray(v['eligible_mask'],bool);p0=packet.h().reshape(2,128)[int(z)]
    for k,c in enumerate(v['candidates']):
     if c['cost_l1_q'] is None:continue
     q=np.asarray(c['current_q']);mask=np.asarray(c['mask'],bool);priority=p0 if k==0 else np.roll(p0,17)
     assert q.shape==mask.shape==(128,) and int(q.sum())==0 and int(abs(q).sum())==c['cost_l1_q']
     current=BASE+q/Q;assert min(current)>=0 and max(current)<=CAP
     margin=gap+slope*q/Q;np.testing.assert_array_equal(mask,e&(margin>0));assert np.all(margin[e&mask]>GUARD) and np.all(margin[e&~mask]<=-GUARD)
     assert int(mask.sum())==v['anchor_target'] and int(np.sum(mask&(priority>0)))==c['source_support'];assert abs(float(priority[mask].sum())-c['priority_overlap'])<1e-10
    c0,c1=v['candidates'];expected=c0['cost_l1_q'] is not None and c1['cost_l1_q'] is not None and c0['cost_l1_q']==c1['cost_l1_q']<=64*Q
    assert bool(v['admitted_mask'])==bool(expected)
    if expected:
     stats['admitted']+=1;k=v['selected'];c=v['candidates'][k];assert k==(arm=='priority_sham')
     mask=np.asarray(c['mask'],bool);np.testing.assert_array_equal(mask,unpack(p['spikes']).reshape(-1).astype(bool));np.testing.assert_array_equal(BASE+np.array(c['current_q'])/Q,unpack(v['tonic_current']).reshape(-1));assert v['prediction_mask_equal'] and v['prediction_count_error']==0
     assert v['tonic_l1_actual']==c['cost_l1_q']/Q;stats['tonic_l1']+=v['tonic_l1_actual'];stats['identical_masks']+=int(v['mask_equal']);stats['admitted_source_support']+=c['source_support'];stats['max_margin_error']=max(stats['max_margin_error'],v.get('max_margin_error',0.))
    else:stats['refused']+=1;assert v['tonic_l1_actual']==0
 names=sorted({s for s,_ in table})
 for arm in doc['arms']:
  a,b=[table[s,arm] for s in names];assert a['baseline_sha']==b['baseline_sha'] and a['rng_sha']==b['rng_sha']
  def lane(p,q):
   return dict(spike_equal=p['spikes']['sha']==q['spikes']['sha'],mesh_equal=p['mesh']['sha']==q['mesh']['sha'],event_source_equal=p['mesh_source']['sha']==q['mesh_source']['sha'],max_mesh_delta=float(np.max(abs(unpack(p['mesh'])-unpack(q['mesh'])))),events=[p['current_events'],q['current_events']])
  def cost(r):return sum((p['local'] or {}).get('tonic_l1_actual',0.) for n in r['rows'] for p in n['pyramidal'].values())
  pairs.append(dict(arm=arm,source_pair=names,prep=[lane(p,q) for p,q in zip(a['rows'],b['rows'])],first_decoder=lane(a['decoder_first_tick'],b['decoder_first_tick']),tonic_l1=[cost(a),cost(b)]))
 matches=[]
 for src in names:
  for A,B in [('priority_field','priority_sham'),('continued_field','continued_sham')]:
   a,b=table[src,A],table[src,B];assert a['baseline_sha']==b['baseline_sha'] and a['rng_sha']==b['rng_sha']
   R=a['rows']+[a['decoder_first_tick']];S=b['rows']+[b['decoder_first_tick']];assert all(x['active']==y['active'] and abs(x['delivered_configured_ampa']-y['delivered_configured_ampa'])<1e-7 for x,y in zip(R,S));assert cost(a)==cost(b)
   matches.append(dict(source=src,arms=[A,B],matched_ampa=True,matched_tonic=True,tonic_l1=cost(a),same_spikes=all(x['spikes']['sha']==y['spikes']['sha'] for x,y in zip(R,S))))
 out['priority']=stats;out['pairs']=pairs;out['within_source_matches']=matches;return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(audit(json.loads(a.input.read_text())),indent=2,allow_nan=False)+'\n')
