"""Independent audit of four published AGN-1 Actions artifacts. Aggregates only.
No raw trajectories or owner data exported. No new physical ticks.
"""
from pathlib import Path
import argparse,hashlib,json,zipfile,numpy as np,statistics
PINS={'17817-full':'05ba18015dfe49eb1ee2a22e7cb2a8bb84e937188de3267702020806e9ca764e','17817-64':'cf5ac8bf5506f4eba8c764d557ee60c397c2a3a203c393edf858478fd26b15be','17819-full':'7c2122b1f4295a190352502c6d55e3daa855cee680378cef8cf02475220a02ee','17819-64':'fa1123a55b45b4a9e072b09410408954dcdd297cc75a2e3f1154507c75a7c14f'}
ARTIFACT={'17817-full':18426140943,'17817-64':18425448620,'17819-full':18426726823,'17819-64':18425309075}
MODES=('stock','flat','typed','adaptive')

def a(x):return np.asarray(x,float)
def sha(x):return hashlib.sha256(x).hexdigest()
def close(x,y,tol=1e-6):return abs(x-y)<=tol*max(1.,abs(x),abs(y))
def row(r):
 assert r['physical_ticks']==1 and r['tick']==r['tick_start']+1
 assert r['spike_count']==int(np.count_nonzero(r['spikes']))
 assert len(r['branches'])==len(r['active_experts'])==2
 q=[]
 for b in r['branches']:
  assert b['tick']==r['tick'] and b['zone'] in r['active_experts']
  assert sum(b['contact_ownership_counts'])==64 and len(b['contact_ownership_counts'])==7
  assert b['delivered_contacts']<=32 and sum(b['per_branch_contacts'])==b['delivered_contacts']
  assert b['relative_norm']<=.250001
  if 'delivered' in b:
   norm=float(np.linalg.norm(a(b['delivered'])));assert close(norm,b['delivered_norm'])
  else:norm=b['delivered_norm'];assert norm==0
  assert b['spike_count']==np.count_nonzero(b['soma_spikes'])
  q.append(dict(norm=norm,contacts=b['delivered_contacts'],g=float(a(b['tree_conductance']).mean()) if 'tree_conductance' in b else None,plateaus=int(np.count_nonzero(b['plateau'])),raw_projection_l2=float(np.linalg.norm(a(b['base_raw_projection'])-a(b['presented_raw_projection']))) if 'base_raw_projection' in b else None,proj_ns=b['contact_projection_ns'],adapter_ns=b['adapter_total_ns']))
 return dict(spikes=r['spike_count'],load=float(a(r['observed_load']).sum()),atp_drop=float((a(r['chemistry_before_atp'])-a(r['chemistry_after_atp'])).mean()),ado_rise=float((a(r['chemistry_after_ado'])-a(r['chemistry_before_ado'])).mean()),ff=sum(x['ff_abs'] for x in r['currents']),fb=sum(x['fb_abs'] for x in r['currents']),inh=sum(x['inh_abs'] for x in r['currents']),geometry_ns=r['geometry_ns'],physical_ns=r['physical_ns'],settlement_ns=r['settlement_ns'],elapsed_ns=r['elapsed_ns'],branches=q)

def aggregate(rows):
 z=[row(r) for r in rows];b=[v for r in z for v in r['branches']];n=len(b);assert n==2*len(rows)
 out=dict(ticks=len(rows),spikes=sum(r['spikes'] for r in z),plateaus=sum(v['plateaus'] for v in b),mean_load=sum(r['load'] for r in z)/n,total_atp_drop=sum(r['atp_drop'] for r in z),mean_ado_rise=sum(r['ado_rise'] for r in z)/len(z),mean_norm=np.mean([v['norm'] for v in b]).item(),contacts=sum(v['contacts'] for v in b),median_total_ns=statistics.median(r['elapsed_ns'] for r in z),median_geometry_ns=statistics.median(r['geometry_ns'] for r in z),median_physical_ns=statistics.median(r['physical_ns'] for r in z),median_settlement_ns=statistics.median(r['settlement_ns'] for r in z),median_projection_ns=statistics.median(v['proj_ns'] for v in b),mean_raw_projection_l2=statistics.mean(v['raw_projection_l2'] for v in b if v['raw_projection_l2'] is not None) if any(v['raw_projection_l2'] is not None for v in b) else None)
 return out

def audit(p,tag):
 assert sha(p.read_bytes())==PINS[tag];z=zipfile.ZipFile(p);assert set(z.namelist())=={'native.json','native.log'};d=json.loads(z.read('native.json'))
 assert d['origin']=='actual_integrated_flat_cpu' and d['total_ticks']==177 and d['primary_ticks']==168 and d['native_learning_frozen'] and d['no_language_decode'] and not d['production_enabled'] and d['physical_afferents_total']==64 and d['native_branches']==7
 assert d['disabled_parity']['bit_exact'] and d['disabled_parity']['ticks']==6 and len(d['disabled_parity']['paths'])==2
 for path in d['disabled_parity']['paths']:
  assert len(path['rows'])==3;aggregate(path['rows'])
 assert d['paired']['same_state'] and d['paired']['matched_dose'] and d['paired']['same_routes'] and len(d['paired']['trials'])==3 and d['paired']['ticks']==3
 xs={x['mode']:x for x in d['paired']['trials']};assert all(x['rollback'] for x in xs.values());paired={m:row(x['row']) for m,x in xs.items()}
 # Recompute actual exact spike equality and realized contact norm.
 u,v=xs['flat']['row'],xs['typed']['row'];assert u['sensory_sha']==v['sensory_sha'] and u['active_experts']==v['active_experts'];assert u['spikes']==v['spikes']
 for z in u['active_experts']:
  x=next(q for q in u['branches'] if q['zone']==z);y=next(q for q in v['branches'] if q['zone']==z);assert abs(x['delivered_norm']-y['delivered_norm'])<=1e-6
 out={}
 for mode,a0 in d['arms'].items():
  tr=a0['training'];ev=a0['evaluation'];assert len(tr)==18 and [r['tick'] for r in tr]==list(range(1,19));assert len(ev)==8 and all(x['rollback'] and [r['tick'] for r in x['rows']]==[19,20,21] for x in ev);assert a0['native_weights_unchanged']
  test=[r for c in ev for r in c['rows']];x=aggregate(tr);y=aggregate(test)
  for obs,ref in [(x,a0['train_metrics']),(y,a0['eval_metrics'])]:
   assert obs['ticks']==ref['ticks'] and obs['spikes']==ref['spikes'];assert close(obs['mean_load'],ref['mean_normalized_load']);assert close(obs['total_atp_drop'],ref['sum_atp_drop']);assert obs['contacts']==ref['delivered_contacts']
  pairs=[]
  for v in a0['selectivity']['collision_pairs']:
   i,j=v['pair'];u,w=ev[i]['rows'],ev[j]['rows'];assert all(s['sensory_sha']==t['sensory_sha'] for s,t in zip(u,w,strict=True));s=sum(int(np.count_nonzero(a(f['spikes'])!=a(g['spikes']))) for f,g in zip(u,w,strict=True));pairs.append(dict(pair=[i,j],spike_identity_changes=s,first_branch_l2=v['branch_l2'],first_voltage_l2=v['voltage_l2']))
  assert all(r['physical_ticks']==1 for r in test)
  unique_spike=len({json.dumps([r['spikes'] for r in case['rows']],separators=(',',':')) for case in ev});assert unique_spike==1
  # Test aggregate profile equality across whole trajectories, not merely counts.
  out[mode]=dict(training=x,held=y,held_unique_spike_trajectories=unique_spike,held_unique_branch_first=a0['selectivity']['unique_branch_profiles'],matched_collision_pairs=pairs,native_weight_sha=a0['native_weight_sha'],native_weights_unchanged=a0['native_weights_unchanged'],updates=sum(int(q['accepted']) for r in tr for q in r['updates']),goa_updates=sum(r['goa_updates'] for r in tr),held_rollback=len(ev))
 assert len({a0['initial_sha'] for a0 in d['arms'].values()})==1 and len({v['native_weight_sha'] for v in out.values()})==1
 return dict(seed=d['seed'],event_budget=d['event_budget'],tag=tag,artifact=ARTIFACT[tag],zip_sha256=PINS[tag],total_ticks=d['total_ticks'],paired_same_state=True,paired_soma_equal=True,disabled_parity=True,paired=paired,arms=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);q=p.parse_args();q.output.write_text(json.dumps({'campaigns':[audit(q.folder/(k+'.zip'),k) for k in PINS],'scope':'existing actual integrated Flat CPU evidence audit; no new native ticks; timing descriptive across separate CI runners; no physical energy units'},indent=2,allow_nan=False))
