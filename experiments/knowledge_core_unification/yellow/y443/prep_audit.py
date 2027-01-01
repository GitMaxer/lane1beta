"""Independent numeric audit of prep receipts and native generation scores."""
from hashlib import sha256
import argparse,json
from pathlib import Path
import numpy as np
import torch

def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha']
 return np.frombuffer(b,dtype=v['dtype']).reshape(v['shape'])

def row_feature(r,key):
 if key in ('basal','v_d','v_a'):
  # Include missing zone as zero with route identity separately visible.
  return np.stack([unpack(r['pyramidal'][str(i)][key]).reshape(-1) if str(i) in r['pyramidal'] else np.zeros(128) for i in range(2)]).reshape(-1)
 return unpack(r[key]).reshape(-1)

def audit(doc):
 result=dict(seed=doc['seed'],training_ticks=sum(r['physical_ticks'] for r in doc['training']),stages={})
 for phase,recs in doc['read'].items():
  table={};arm_stats={}
  for a in recs:
   assert a['rollback_exact'] and a['generation']['observed_rollout_receipts_verified'] and a['generation']['registered_vocab_count']==50257
   src=a['source_address'][5];arm=a['arm'];assert (src,arm) not in table;table[src,arm]=a
   n=a['physical_ticks'];assert n==len(a['rows']);assert n<=a['generation_physical_ticks'];assert tuple(a['end'])==(a['start'][0]+n,a['start'][1]+n)
   count=0;events=0;tonic=0.;dose=0.
   for idx,r in enumerate(a['rows']):
    assert tuple(r['clocks'][0])==(a['start'][0]+idx,a['start'][1]+idx);assert tuple(r['clocks'][1])==(a['start'][0]+idx+1,a['start'][1]+idx+1)
    assert set(map(str,r['active']))==set(r['columns'])==set(r['pyramidal'])
    expected=np.stack([unpack(r['pyramidal'][str(i)]['spikes']).reshape(-1) if str(i) in r['pyramidal'] else np.zeros(128) for i in range(2)]).reshape(-1)
    np.testing.assert_array_equal(expected,unpack(r['spikes']).reshape(-1))
    d=sum(float(torch.from_numpy(unpack(x['drive']).copy()).sum()) for x in r['columns'].values());assert d==r['delivered_configured_ampa']
    dose+=d;count+=int(unpack(r['spikes']).sum());events+=int(np.sum(unpack(r['mesh_source'])>=0));assert int(np.sum(unpack(r['mesh_source'])>=0))==r['current_events']
    tonic+=sum((x['local'] or {}).get('tonic_l1_actual',0.) for x in r['pyramidal'].values())
    for key in ('basal','v_d','v_a','spikes','mesh'):row_feature(r,key)
   g=a['generation']['rows'][0];v=arm_stats.setdefault(arm,dict(attempts=0,natural_eos=0,immediate_eos=0,empty=0,exact=0,correct=0,prep_ticks=0,total_ticks=0,spikes=0,events=0,configured_ampa=0.,tonic_l1=0.,cleanup_admitted=0))
   v['attempts']+=1;v['natural_eos']+=int(g['learned_eos']);v['immediate_eos']+=int(g['immediate_eos']);v['empty']+=int(g['empty']);v['exact']+=int(g['content_exact']);v['correct']+=int(g['completed_correct']);v['prep_ticks']+=n;v['total_ticks']+=a['generation_physical_ticks'];v['spikes']+=count;v['events']+=events;v['configured_ampa']+=dose;v['tonic_l1']+=tonic;v['cleanup_admitted']+=sum(int(x['admitted']) for x in a['cleanup'])
  controls=[];separations=[]
  for src in sorted({s for s,_ in table}):
   for x,y in [('stock','post'),('post','sham'),('post_comp','sham_comp')]:
    if (src,x) not in table or (src,y) not in table:continue
    A=table[src,x];B=table[src,y];assert A['baseline_sha']==B['baseline_sha'] and A['rng_sha']==B['rng_sha'] and A['h_sha']==B['h_sha']
    record=dict(source=src,arms=[x,y],same_cleanup=[c['result']['sha'] for c in A['cleanup']]==[c['result']['sha'] for c in B['cleanup']],same_tick_count=len(A['rows'])==len(B['rows']),all_attempts_paired=len(A['rows'])==len(B['rows']),lanes={})
    for k in ('basal','v_d','v_a','spikes','mesh'):
     pairs=list(zip(A['rows'],B['rows']));record['lanes'][k]=dict(equal=sum(np.array_equal(row_feature(a,k),row_feature(b,k)) for a,b in pairs),paired=len(pairs),max_delta=max((float(np.max(abs(row_feature(a,k).astype(float)-row_feature(b,k)))) for a,b in pairs),default=0.))
    if x in ('post','post_comp'):
     record['matched_same_seam_dose']=len(A['rows'])==len(B['rows']) and all(a['active']==b['active'] and abs(a['delivered_configured_ampa']-b['delivered_configured_ampa'])<1e-7 for a,b in zip(A['rows'],B['rows']))
    controls.append(record)
  for arm in arm_stats:
   subjects=[a for (s,m),a in table.items() if m==arm]
   if len(subjects)<2:continue
   for i in range(len(subjects)):
    for j in range(i+1,len(subjects)):
     a,b=subjects[i],subjects[j];record=dict(arm=arm,pair=[a['source_address'][5],b['source_address'][5]],cleanup_distinct=[k['idx'] for k in a['cleanup']]!=[k['idx'] for k in b['cleanup']],cleanup_result_equal=[k['result']['sha'] for k in a['cleanup']]==[k['result']['sha'] for k in b['cleanup']],h_distinct=a['h_sha']!=b['h_sha'],all_attempts_paired=len(a['rows'])==len(b['rows']),lanes={})
     for k in ('basal','v_d','spikes','mesh'):
      pairs=list(zip(a['rows'],b['rows']));record['lanes'][k]=dict(distinct=sum(not np.array_equal(row_feature(x,k),row_feature(y,k)) for x,y in pairs),paired=len(pairs))
     separations.append(record)
  result['stages'][phase]=dict(arms=arm_stats,controls=controls,source_separations=separations)
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(audit(json.loads(a.input.read_text())),indent=2,allow_nan=False)+'\n')
