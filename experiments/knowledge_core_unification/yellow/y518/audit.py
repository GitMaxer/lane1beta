"""Actual prolonged neutral stock load audit and fixed chemistry-feature
counterfactual. No physical action or policy efficacy claim.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y483.adapter import pre_features,unpack
from experiments.knowledge_core_unification.yellow.y485.online import event_pair
from experiments.knowledge_core_unification.yellow.y501.tonic import verify,unpack as tonic_unpack,BASE
from experiments.knowledge_core_unification.yellow.y491.domain_model import Policy
from experiments.knowledge_core_unification.yellow.y512.policy import load,HISTORY_SHA
from experiments.knowledge_core_unification.yellow.y517.policy import TRAINED_SHA
SEEDS=(28181,28183,28187);WINDOWS=(0,256,512);LENGTH=64

def req(v,why):
 if not v:raise ValueError(why)
def models(npath,tpath):
 n=load(npath,HISTORY_SHA);t=load(tpath,TRAINED_SHA);out={}
 # All fixed observational diagnostics. Only neutral history had prior
 # neutral held qualification; trained models and others do not.
 for name,d in [('neutral',n),('trained',t)]:
  for k in ('history','phys','phys_q','recurrent','chem'):
   out[f'{name}_{k}']=Policy(**d['models']['union'][k]['model'])
 return out

def count():return dict(tp=0,fp=0,unknown=0,accepted_stock=0,accepted_reach=0,refused=0)
def record(c,a,stock,reachable):
 if not a:c['refused']+=1;return
 y=stock or reachable if reachable is not None else (True if stock else None)
 if y is None:c['unknown']+=1
 else:c['tp']+=int(y);c['fp']+=int(not y)
 c['accepted_stock']+=int(stock);c['accepted_reach']+=int(reachable is True)
def run(path,policies):
 raw=path.read_bytes();d=json.loads(raw);seed=d['seed'];req(seed in SEEDS and d['status']=='complete','complete fixed owner');start=d['start'][0];req(d['start']==[start,start] and [w['offset'] for w in d['windows']]==list(WINDOWS),'fixed starting windows')
 warm=d['warmup'];req([f['tick'] for f in warm]==list(range(start-7,start+1)),'actual warmup');hist=[list(event_pair(f,f['tick'])) for f in warm];loads={r['elapsed']:r for r in d['load_frames']};req(len(loads)==384,'fixed intermediate actual load count')
 win={w['offset']+i+1:(w,r,i) for w in d['windows'] for i,r in enumerate(w['rows'])};req(len(win)==192 and set(win).isdisjoint(loads) and set(win)|set(loads)==set(range(1,577)),'all actual postwarm elapsed ticks')
 sums={k:{m:{'current':count(),'frozen':count(),'changed_decisions':0} for m in policies} for k in WINDOWS};local=unknown=stock_n=reach_n=0;chem={k:dict(atp_min=1.,atp_max=0.,ado_min=1.,ado_max=0.,global_max=0.,unsafe=0,phase_counts={}) for k in WINDOWS};allphase={};elapsed_chem=[];initial=None
 def chemistry(x):
  if 'chem' in x:
   a=np.array(x['chem']);return str(x['phase']),a[:,0],a[:,1],float(a[0,3])
  return str(x['phase']),np.asarray(x['atp']),np.asarray(x['ado']),float(x['global_ado'])
 for i in range(1,577):
  tick=start+i
  if i in loads:
   r=loads[i];req(r['pre']['tick']==tick-1 and r['post']['tick']==tick,'actual load chemistry clocks');ev=list(event_pair(r['frame'],tick));phase,atp,ado,g=chemistry(r['pre']);hist.append(ev)
  else:
   w,r,j=win[i];p=r['pre'];req(p['clock']==[tick-1,tick-1] and p['history']==hist[-8:] and p['slot']==j%8,'actual causal pre history/clock');req(j!=0 or w['history']==hist[-8:],'window warm history');ev=list(event_pair(r['frame'],tick));req(ev==r['targets'],'actual own spike Mesh label');phase,atp,ado,g=chemistry(p);features=[pre_features(p,z) for z in range(2)]
   if initial is None:initial=[list(x['chem']) for x in features]
   c=chem[w['offset']];c['atp_min']=min(c['atp_min'],float(atp.min()));c['atp_max']=max(c['atp_max'],float(atp.max()));c['ado_min']=min(c['ado_min'],float(ado.min()));c['ado_max']=max(c['ado_max'],float(ado.max()));c['global_max']=max(c['global_max'],g);c['phase_counts'][phase]=c['phase_counts'].get(phase,0)+1;c['unsafe']+=int(not features[0]['safe'])
   for z in range(2):
    ll=r['local'][z];reach=None
    if ll is not None:
     req(ll['tick']==[tick,tick] and ll['chem']['tick']==tick and np.all(unpack(ll['actual_tonic'])==BASE) and np.all(unpack(ll['inputs']['args'][3])==BASE),'actual unmodified current local stock tonic')
     pr=unpack(p['pyr_raw'][z]['refr']).reshape(-1);cr=unpack(ll['current_refr']).reshape(-1);req(bool(np.array_equal(pr,cr))==ll['refr_matches_pre'],'current/pre refractory control')
     q=ll['plan']
     if q is not None:
      verify(q);req(q['tick']==tick and q['zone']==z and q['chem']==ll['chem'] and q['spent_before_units']==0,'hypothetical current plan')
      ag=unpack(ll['actual_v_s_pre_reset']).reshape(-1).astype('f4')-unpack(ll['actual_theta_eff']).reshape(-1).astype('f4');act=unpack(ll['actual_s']).reshape(-1)>0;valid=bool(np.array_equal(ag,tonic_unpack(q['gap'])) and np.array_equal(act,tonic_unpack(q['stock_spike'])));req(valid==ll['comparator_valid'],'exact actual comparator parity')
      if valid:reach=bool(q['status']=='active_planned' and q['extra_units']>0);req(not(reach and np.any(act)),'only stock-zero hypothetical reach');local+=1
    req(reach==r['reachable'][z],'actual independent hypothetical reach label');unknown+=int(reach is None);stock_n+=int(ev[z]);reach_n+=int(reach is True)
    p0=dict(features[z]);p0['safe']=bool(p0['safe'] and np.any(unpack(p['pyr_raw'][z]['refr'])<=0));pf=dict(p0,chem=initial[z]) # actual safety stays current
    for name,model in policies.items():
     a=model.predict({'pre':p0})['accepted'];b=model.predict({'pre':pf})['accepted'];u=sums[w['offset']][name];record(u['current'],a,ev[z],reach);record(u['frozen'],b,ev[z],reach);u['changed_decisions']+=int(a!=b)
   hist.append(ev)
  allphase[phase]=allphase.get(phase,0)+1
  elapsed_chem.append((float(atp.min()),float(ado.max()),g))
 req(d['physical_ticks']==584+(20 if d['trained'] else 0),'all actual physical ticks count')
 return dict(seed=seed,archive_sha=sha256(raw).hexdigest(),physical_ticks=d['physical_ticks'],local_valid=local,local_unknown=unknown,actual_stock=stock_n,hypothetical_reach=reach_n,phase_counts=allphase,min_atp=min(x[0] for x in elapsed_chem),max_ado=max(x[1] for x in elapsed_chem),max_global_ado=max(x[2] for x in elapsed_chem),chemistry=chem,windows=sums)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--neutral',type=Path,required=True);p.add_argument('--trained',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ps=models(a.neutral,a.trained);rows=[run(a.directory/f'{seed}.json',ps) for seed in SEEDS];a.out.write_text(json.dumps(rows,separators=(',',':'),allow_nan=False)+'\n');print([(r['seed'],r['physical_ticks'],r['local_valid'],r['actual_stock'],r['hypothetical_reach'],r['min_atp'],r['max_ado'],r['phase_counts']) for r in rows])
