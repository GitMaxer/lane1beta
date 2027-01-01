"""Audit exactly one stock shadow per current Y569 group, no new ticks."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y569.audit import review
from experiments.knowledge_core_unification.yellow.y571.calibrate import prepare,observe,fit_cal,evaluate_held,verify_fit_cal,need,metrics
CAL=(28381,28383);HELD=(28387,)
def load(path):
 b=path.read_bytes();doc=json.loads(b);seed=doc['seed'];need(seed in CAL+HELD and doc['status']=='complete' and len(doc['groups'])==8,'fixed actual owner archive')
 cc={tuple(c['edge']):c for c in doc['connectors']};need(set(cc)=={(s,(s+d)%4) for s in range(4) for d in (1,2)},'complete current native configured eight connectors')
 prev=doc['warmup'][-1];rows=[];group_roots=[]
 for g in doc['groups']:
  stock=g['stock'];t=stock['frame']['tick'];need(g['clock']==[t-1,t-1] and stock['weights']==doc['connector_weight'],'current stock clock/weight pin')
  # The observed active route precedes connector forward. Build predictors
  # before validating/reading current output targets.
  prior={int(k):v for k,v in stock['previous'].items()}
  active=stock['frame']['active'];need(len(active)==2,'actual native top2')
  pre=[]
  for z in active:
   ids=list(dict.fromkeys(((z-1)%4,(z-2)%4)));scope=digest([doc['h_sha'],doc['source_pin'],g['root'],t,doc['connector_weight']])
   pre.append(prepare(seed,g['root'],t,z,[cc[(s,z)] for s in ids],[prior[s] for s in ids],scope))
  # Independent existing Y569 connector arithmetic from the original
  # signed local witnesses and actual previous frame; includes target x_fb
  # and broadcast equality. Candidate/committed outcomes are not labels.
  a=review(stock,prev,cc)
  for p in pre:
   z=p['target'];out=[r for r in a['edges'] if r['edge'][1]==z]
   total=np.zeros_like(unpack(a['columns'][z]['x_fb']))
   for e in out:total=total+unpack(e['raw'])
   x=total if a['broadcast'] is None else total+unpack(a['broadcast'])[None,:]
   need(np.array_equal(x,unpack(a['columns'][z]['x_fb'])),'actual target x_fb parity incl separate broadcast')
   rows.append((p,observe(p,out,total)))
  # Next group's actual previous event is an observed committed frame,
  # only to establish prior clock and source snapshot alignment.
  prev=g['actual']['frame'];group_roots.append(g['root'])
 need(len(set(group_roots))==8 and len(rows)==16,'fixed distinct current observations')
 return rows,dict(seed=seed,archive_sha=hashlib.sha256(b).hexdigest(),groups=8,receivers=16,rows_sha=digest(rows),actual_new_ticks=0)
def run(root):
 rows={};meta=[]
 for s in CAL:
  a,m=load(root/f'{s}.json');rows[s]=a;meta.append(m)
 ca=[x for s in CAL for x in rows[s]];seal=fit_cal(ca,CAL);verify_fit_cal(seal,ca,CAL)
 for s in HELD:
  a,m=load(root/f'{s}.json');rows[s]=a;meta.append(m)
 he=[x for s in HELD for x in rows[s]];r=evaluate_held(seal,he,HELD)
 # Compact output only; no raw connectors, h, source identities or
 # per-edge weights, source spikes, outputs or predictor norm values.
 return dict(protocol='one_stock_shadow_per_current_group_no_outcome_predictor',archives=meta,cal_owners=CAL,held_owners=HELD,cal_seal=seal,result=r,all_fixed={k:metrics(ca+he,1.,k) for k in ('uniform','count','frob')},physical_authority=False,additional_ticks=0)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();r=run(a.root);s=json.dumps(r,indent=2);print(s) if a.out is None else a.out.write_text(s+'\n')
