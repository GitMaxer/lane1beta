"""Actual archived same-current-root cross-subset diagnostic.
Independent per-zone branch, local soma, Mesh source ownership and admission
are separate comparisons. No presumed independence, no new physical ticks.
"""
import json,sys,hashlib,itertools
from pathlib import Path
from collections import Counter
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import unpack,digest,event_pair
def eq(a,b):return digest(a)==digest(b)
def raw_valid(c,root):
 assert digest(c['raw'])==c['sha']
 r=c['restored']
 assert r['rng']==root['pre_rng'] and r['same_life']
 if 'snapshot_sha' in r:assert r['snapshot_sha']==root['snapshot_sha']
 else:assert r['sha']==root['pre_sha']

def compare(a,b,z):
 x,y=a['raw'],b['raw'];r,s=x['receipt'],y['receipt']
 assert r['decision']['tick']==s['decision']['tick']
 if not eq(r['decision']['targets'][z],s['decision']['targets'][z]):return None
 target=unpack(r['decision']['targets'][z]);positive=bool(np.any(target>0))
 f,g=r['frame'],s['frame'];ev1=event_pair(f,f['tick']);ev2=event_pair(g,g['tick'])
 assert tuple(r['events'])==ev1 and tuple(s['events'])==ev2
 br1,br2=x['branch_rows'][z],y['branch_rows'][z];l1,l2=x['local_rows'][z],y['local_rows'][z]
 sp1=unpack(f['spikes'])[z];sp2=unpack(g['spikes'])[z];m1=unpack(f['source'])==z;m2=unpack(g['source'])==z
 same_mask=np.array_equal(m1,m2);same_sp=np.array_equal(sp1,sp2);local=l1 is not None and l2 is not None
 same_tonic=local and 'actual_tonic_arg' in l1 and 'actual_tonic_arg' in l2 and eq(l1['actual_tonic_arg'],l2['actual_tonic_arg'])
 same_local=local and all(eq(l1[k],l2[k]) for k in ('inputs','pool_pre','actual_chem'))
 same_native=bool(local and 'native_s' in l1 and 'native_s' in l2 and all(eq(l1[k],l2[k]) for k in ('native_s','native_v_s_pre_reset','native_theta_eff')))
 result=dict(positive=positive,branch_equal=eq(br1,br2),delivery_equal=eq(r['deliveries'][z],s['deliveries'][z]),local_available_both=local,local_inputs_equal=bool(local and eq(l1['inputs'],l2['inputs'])),local_pool_equal=bool(local and eq(l1['pool_pre'],l2['pool_pre'])),local_chem_equal=bool(local and eq(l1['actual_chem'],l2['actual_chem'])),local_tonic_equal=bool(same_tonic),local_same_all=bool(same_local and same_tonic),local_native_output_equal=same_native,zone_spike_equal=bool(same_sp),any_spike=bool(np.any(sp1>0) or np.any(sp2>0)),mesh_mask_equal=bool(same_mask),any_mesh=bool(np.any(m1) or np.any(m2)),mesh_values_equal=bool(same_mask and np.array_equal(unpack(f['mesh'])[m1],unpack(g['mesh'])[m2])),event_equal=ev1[z]==ev2[z],qual_equal=r['qualified'][z]==s['qualified'][z],same_local_spike_but_mesh_diff=bool(same_sp and not same_mask),same_local_spike_but_event_diff=bool(same_sp and ev1[z]!=ev2[z]),same_local_input_tonic_but_spike_diff=bool(same_local and same_tonic and not same_sp),own_mesh_event_diff=bool(ev1[z]!=ev2[z]))
 return result

def audit(path):
 r=path.read_bytes();d=json.loads(r);assert d['status']=='complete';out=dict(seed=d['seed'],archive_sha=hashlib.sha256(r).hexdigest(),arms=[],examples=[])
 for a in d['attempts']:
  reps=a.get('representations') or {'fixed':a}
  for name,rep in reps.items():
   for mode,arm in rep['arms'].items():
    if 'preview' not in mode:continue
    sums={'positive':Counter(),'zero':Counter()}
    for ix,row in enumerate(arm['records']):
     for c in row['candidates']:raw_valid(c,row)
     for x,y in itertools.combinations(row['candidates'],2):
      for z in range(2):
       v=compare(x,y,z)
       if v is None:continue
       k='positive' if v.pop('positive') else 'zero';s=sums[k];s['pairs']+=1
       for kk,val in v.items():s[kk]+=bool(val)
       if v['same_local_spike_but_event_diff'] or v['same_local_input_tonic_but_spike_diff']:
        out['examples'].append(dict(source=a['source'],representation=name,mode=mode,index=ix,zone=z,subsets=[x['subset'],y['subset']],same_local_spike_but_event_diff=v['same_local_spike_but_event_diff'],same_local_input_tonic_but_spike_diff=v['same_local_input_tonic_but_spike_diff'],root=row['snapshot_sha']))
    out['arms'].append(dict(source=a['source'],representation=name,mode=mode,positive=dict(sums['positive']),zero=dict(sums['zero'])))
 return out
if __name__=='__main__':print(json.dumps([audit(Path(x)) for x in sys.argv[1:]],indent=2))
