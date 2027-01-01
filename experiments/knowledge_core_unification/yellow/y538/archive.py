"""Small retrospective owner-disjoint diagnostic of action-conditioned
preview labels. All features are available before candidate preview:
current chemical state, actual previous committed events, planned subset
mass/count, mode; no source/answer or candidate current outputs.
False positive would only spend a speculative computation; never physical
authority. Misses may alter future route, so no native outcome claims.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
import numpy as np
from scipy.special import expit
from experiments.knowledge_core_unification.yellow.y491.domain_model import _fit_logistic
from experiments.knowledge_core_unification.yellow.y485.online import event_pair

def gather(path):
 raw=path.read_bytes();doc=json.loads(raw);seed=doc['seed'];assert doc['status']=='complete'
 hist0=doc['rest_history'];assert len(hist0)==8
 rows=[]
 for a in doc['attempts']:
  plan=a['plans']['fixed']
  for mode,arm in a['arms'].items():
   if mode=='always_stock':continue
   history=[list(v) for v in hist0]
   for i,r in enumerate(arm['records']):
    assert len(history)>=8;tick=r['receipt']['decision']['tick'];p=r['pre'];chem=p[0]['chem'];assert chem['tick']==tick-1 and p[1]['chem']==chem
    hist=[float(v) for row in history[-8:] for v in row];c=[*chem['atp'],*chem['ado'],chem['global_ado'],float(chem['phase']=='awake')]
    selected=tuple(r['selected']) if r['selected'] is not None else None
    for cand in r['candidates']:
     sub=tuple(cand['subset']);d=cand['raw']['receipt']['decision'];assert sub==tuple(z for z,b in enumerate(d['batches']) if b is not None)
     mass=[float(F(*plan['batches'][z][d['batches'][z]]['mass'])) if z in sub else 0. for z in range(2)]
     slots=[len(plan['batches'][z][d['batches'][z]]['positions']) if z in sub else 0 for z in range(2)]
     action=[float(z in sub) for z in range(2)]+mass+slots+[float(mode=='preview_stock'),float(mode=='preview_active'),float(mode=='preview_reverse')]
     rows.append(dict(owner=seed,source=a['source'],mode=mode,index=i,tick=tick,subset=list(sub),chem=c,history=hist,action=action,label=cand['status']=='qualified',chosen=sub==selected,receipt_sha=cand['sha']))
    # Only actual committed event history enters the next feature, not any speculative observation.
    ev=list(event_pair(r['receipt']['frame'],tick));assert ev==r['receipt']['events'];history.append(ev)
 return dict(seed=seed,raw_sha=sha256(raw).hexdigest(),rows=rows)

def features(r,mode):
 if mode=='action':return r['action']
 if mode=='chem_action':return r['chem']+r['action']
 if mode=='history_action':return r['history']+r['action']
 if mode=='all':return r['chem']+r['history']+r['action']
 raise ValueError('fixed model type')
def fit_eval(train,test,mode):
 X=np.asarray([features(r,mode) for r in train],dtype='f8');y=np.asarray([r['label'] for r in train],dtype='f8');Z=np.asarray([features(r,mode) for r in test],dtype='f8')
 assert len(set(y.tolist()))==2
 mu,sd,w=_fit_logistic(X,y,np.ones(len(y)),4.);train_score=expit(np.c_[np.ones(len(X)),(X-mu)/sd]@w);scores=expit(np.c_[np.ones(len(Z)),(Z-mu)/sd]@w)
 result=dict(train_owner=train[0]['owner'],test_owner=test[0]['owner'],model=mode)
 for th in (.2,.5):
  # fixed fallback: if tick is a multiple of8, preview all candidate subsets
  # regardless of forecast; no future native outcome used.
  acc=[bool(s>=th or r['index']%8==0) for s,r in zip(scores,test,strict=True)]
  result[str(th)]=dict(attempts=len(test),kept=sum(acc),skipped=len(test)-sum(acc),tp=sum(a and r['label'] for a,r in zip(acc,test)),fp=sum(a and not r['label'] for a,r in zip(acc,test)),fn=sum(not a and r['label'] for a,r in zip(acc,test)),missed_original_chosen=sum(not a and r['chosen'] for a,r in zip(acc,test)),original_chosen=sum(r['chosen'] for r in test))
 result['train_brier']=float(np.mean((train_score-y)**2));result['test_brier']=float(np.mean((scores-np.array([r['label'] for r in test]))**2))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();o=[gather(a.directory/f'{s}.json') for s in (28223,28227)]
 rows=[fit_eval(o[i]['rows'],o[1-i]['rows'],mode) for i in (0,1) for mode in ('action','chem_action','history_action','all')]
 d=dict(scope='retrospective two-owner action-conditioned preview labels, owner-disjoint fitting but prior outcomes known; no new model qualification or native claims',owners=[dict(seed=x['seed'],raw_sha=x['raw_sha'],n=len(x['rows']),positive=sum(r['label'] for r in x['rows'])) for x in o],results=rows)
 a.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');print([(r['test_owner'],r['model'],r['0.5']) for r in rows])
