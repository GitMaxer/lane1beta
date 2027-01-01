"""Independent native stock replay, strict CAL seal, no native ticks."""
import argparse,json,hashlib
from fractions import Fraction as F
from pathlib import Path
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y569.audit import review
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y571.calibrate import prepare,observe,fit_cal,verify_fit_cal,evaluate_held,metrics,pin,need
CAL=(28411,28413,28417,28419,28421,28423,28427,28429)
HELD=(28431,28433,28437,28439,28441,28443,28447,28449)
def verify_group(g,prev,previous_group=None):
 s=g['stock'];t=s['frame']['tick'];p=g['pre_route'];active=s['frame']['active']
 need(g['clock']==[t-1,t-1] and g['post_clock']==[t,t] and prev['tick']==t-1,'exact stock current tick/clock')
 need(all(pin(g[k]) for k in ('root','post_root','rng','post_rng')) and g['root']!=g['post_root'],'current native root/RNG receipt')
 if previous_group is not None:need(g['root']==previous_group['post_root'] and g['rng']==previous_group['post_rng'] and g['clock']==previous_group['post_clock'],'contiguous actual owner root/RNG/clock')
 need(len(active)==2 and len(set(active))==2 and active==p['route'] and len(p['last_active'])==4,'actual native router order')
 need(all(type(v) is int and v<t for v in p['last_active']) and {z for z,v in enumerate(p['last_active']) if v==t-1}==set(prev['active']),'actual previous last-active native clock')
 gate=unpack(p['gate']);inp=unpack(p['route_input']);need(gate.shape==(4,) and gate.dtype==np.float32 and inp.dtype==np.float32 and inp.ndim==2 and inp.shape[0]==1,'actual router input and gate witnesses')
 need(set(s['previous'])=={str(z) for z in range(4)} and set(map(int,s['columns']))==set(active),'complete current prior and active receivers')
 need(all(r['gain']==1. for r in s['edges']) and all(c['learn'] is False for c in s['columns'].values()),'stock-only no connector modulation or learning')
 need('candidate' not in g and 'actual' not in g,'one continuous stock observation only')
 return True
def load(path):
 b=path.read_bytes();doc=json.loads(b);seed=doc['seed'];need(seed in CAL+HELD and doc['cohort']==('cal' if seed in CAL else 'held') and doc['speculative_ticks']==0,'fixed owner/partition and no speculative computations')
 meta=dict(seed=seed,status=doc['status'],archive_sha=hashlib.sha256(b).hexdigest(),physical_ticks=doc['physical_ticks'],training_ticks=doc.get('training_ticks',0),warmup_ticks=doc.get('warmup_ticks',0),observed_ticks=doc.get('observed_ticks',0),groups=len(doc['groups']),receivers=0,eligible=False,error=doc.get('error'))
 if not doc['groups']:
  return [],meta
 need(len(doc['warmup'])==8 and doc['training_ticks']==20 and doc['warmup_ticks']==8,'actual fixed training and warmup')
 # Same real typed h/source generation and signed configured connector
 # witnesses. Original matrices remain only in local raw file.
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[0],'patient'));need(q.packet.h_sha==doc['h_sha'] and q.packet.source_pin==doc['source_pin'],'actual typed source h pin')
 cc={tuple(c['edge']):c for c in doc['connectors']};need(set(cc)=={(s,(s+d)%4) for s in range(4) for d in (1,2)},'complete native eight connectors')
 need(doc['connector_weight']==data_sha256({k:(torch.from_numpy(unpack(v['indices']).copy()),torch.from_numpy(unpack(v['weights']).copy())) for k,v in cc.items()}),'actual native connector signed weight/index SHA')
 prev=doc['warmup'][-1];previous=None;rows=[];roots=[]
 for g in doc['groups']:
  verify_group(g,prev,previous);stock=g['stock'];t=stock['frame']['tick'];need(stock['weights']==doc['connector_weight'],'frozen current stock connector weight pin')
  # Actual router order/previous event snapshot available before current
  # connector outputs. Build source-free predictor separately first.
  pri={int(k):v for k,v in stock['previous'].items()};pre=[]
  for z in g['pre_route']['route']:
   ids=list(dict.fromkeys(((z-1)%4,(z-2)%4)));scope=digest([doc['h_sha'],doc['source_pin'],g['root'],t,doc['connector_weight']])
   pre.append(prepare(seed,g['root'],t,z,[cc[(s,z)] for s in ids],[pri[s] for s in ids],scope))
  # Independent actual native connector arithmetic, actual prior
  # alignment and target x_fb parity including workspace.
  a=review(stock,prev,cc)
  for p in pre:
   z=p['target'];out=[r for r in a['edges'] if r['edge'][1]==z]
   total=np.zeros_like(unpack(a['columns'][z]['x_fb']))
   for e in out:total=total+unpack(e['raw'])
   x=total if a['broadcast'] is None else total+unpack(a['broadcast'])[None,:]
   need(np.array_equal(x,unpack(a['columns'][z]['x_fb'])),'actual target x_fb parity')
   rows.append((p,observe(p,out,total)))
  previous=g;prev=stock['frame'];roots.append(g['root'])
 need(len(roots)==len(set(roots)) and len(rows)==len(roots)*2,'one target pair per actual current stock tick')
 support=dict(tp=0,fp=0,fn=0,tn=0)
 for p,o in rows:
  for prior,actual in zip(p['edges'],o['measures'],strict=True):
   a=prior['logit_frob'] is not None;b=F(*actual['l1'])>0;support['tp' if a and b else 'fp' if a else 'fn' if b else 'tn']+=1
 meta.update(support=support,receivers=len(rows),rows_sha=digest(rows),all_fixed={k:metrics(rows,1.,k)['owner_balanced'] for k in ('uniform','count','frob')},two_positive=metrics(rows,1.,'frob')['double'])
 if doc['status']=='complete':
  need(doc['observed_ticks']==64 and doc['observed_receivers']==128 and doc['physical_ticks']==92 and len(rows)==128,'all fixed64 actual stock observations')
  need(doc['rollback_exact'] and doc['rollback']==dict(owner=doc['rest_sha'],rng=doc['rest_rng'],clock=doc['rest_clock'],root=doc['rest_root'],weight=doc['weight'],connector_weight=doc['connector_weight'],h_unchanged=True),'ordinary exact full owner eval rollback')
  meta['eligible']=True
 return rows,meta
def cohort(root,owners):
 rows=[];meta=[]
 for s in owners:
  path=root/f'{s}.json';a=[]
  try:
   if not path.exists():raise ValueError('missing declared owner attempt')
   a,m=load(path)
  except Exception as ex:
   d=json.loads(path.read_text()) if path.exists() else {}
   m=dict(seed=s,status=d.get('status','missing'),eligible=False,physical_ticks=d.get('physical_ticks',0),training_ticks=d.get('training_ticks',0),warmup_ticks=d.get('warmup_ticks',0),observed_ticks=d.get('observed_ticks',0),groups=len(d.get('groups',[])),receivers=0,audit_error=type(ex).__name__+': '+str(ex))
  rows.extend(a);meta.append(m)
 return rows,meta
def seal_cal(root):
 ca,meta=cohort(root,CAL);all_complete=all(m['eligible'] for m in meta)
 seal=fit_cal(ca,CAL);verify_fit_cal(seal,ca,CAL)
 # Independent acquisition guard stronger than share gate: no incomplete
 # actual owner admitted even if prefix happened to contain positive rows.
 admitted=all_complete and seal['status']=='sealed_cal_observed_transport_only'
 out=dict(status='cal_admitted' if admitted else 'cal_refusal_held_unopened',cal_owners=CAL,held_planned=HELD,held_opened=False,all_complete=all_complete,cal_meta=meta,cal_seal=seal,cal_committed_ticks=sum(m['physical_ticks'] for m in meta),cal_speculative_ticks=0,physical_authority=False)
 return dict(out,sha=digest(out))
def finish(root,receipt):
 need(receipt['sha']==digest({k:v for k,v in receipt.items() if k!='sha'}) and receipt['status']=='cal_admitted' and receipt['held_opened'] is False,'exact admitted sealed CAL before HELD')
 ca,cm=cohort(root,CAL);need(digest(cm)==digest(receipt['cal_meta']) and verify_fit_cal(receipt['cal_seal'],ca,CAL),'original CAL archive and seal replay after HELD')
 he,hm=cohort(root,HELD);r=evaluate_held(receipt['cal_seal'],he,HELD);complete=all(m['eligible'] for m in hm)
 out=dict(status=r['status'] if complete else 'qualification_refusal_incomplete_held_acquisition',cal_receipt_sha=receipt['sha'],held_meta=hm,held_all_complete=complete,held_committed_ticks=sum(m['physical_ticks'] for m in hm),held_speculative_ticks=0,combined_committed_ticks=receipt['cal_committed_ticks']+sum(m['physical_ticks'] for m in hm),result=r,physical_authority=False)
 if not complete:out['result']=dict(r,status='qualification_refusal_incomplete_held_acquisition',temperature=None)
 return dict(out,sha=digest(out))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--owner',type=int);p.add_argument('--seal-cal',action='store_true');p.add_argument('--finish',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
 if a.owner is not None:
  rows,m=load(a.root/f'{a.owner}.json');r=m
 elif a.seal_cal:r=seal_cal(a.root)
 elif a.finish:r=finish(a.root,json.loads((a.root/'cal_seal.json').read_text()))
 else:p.error('choose --owner/--seal-cal/--finish')
 s=json.dumps(r,indent=2);print(s) if a.out is None else a.out.write_text(s+'\n')
