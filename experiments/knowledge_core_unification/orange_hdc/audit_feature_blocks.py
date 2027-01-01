import json,sys,hashlib,collections
from pathlib import Path
import numpy as np
import torch
import panel as rp
from native_context_map import typed_mask
from ziwago.organism.trainer_handoff import data_sha256
from drift_isometry import norm
BLOCKS={'afferent':(0,64),'history':(64,128),'transition':(128,384),'population':(384,512),'rates':(512,516)}
PANEL={q.source_id:q for q in rp.source_panel()}

def raw_feature(z):
 a=np.asarray(z['feature'],dtype=np.float32);assert a.shape==(516,)and data_sha256(torch.from_numpy(a))==z['feature_sha'];return a.astype(np.float64)
def onset(q):
 z=next((x for x in q['rows']if x['position']==0 and x.get('eventful')and 'feature'in x),None);return None if z is None else raw_feature(z)
def inverse(x,sid,arm):
 if arm=='raw':return x.copy()
 q=PANEL[sid];m=typed_mask(516,q.cue.role,q.context.literal,q.operation,'typed'if arm in('typed','typed_sign')else 'shared').numpy();return x*m

def gain(x,g,mode):
 a=x.copy();a[384:512]*=g;energy=float(a@a);base=float(x@x)
 if mode=='population':return a
 if mode=='uniform':return x*np.sqrt(energy/base)
 # Equal removed energy from fixed transition half, if feasible; otherwise explicit unsupported.
 t=x[128:256];loss=base-energy;capacity=float(t@t)
 if loss>capacity+1e-12:return None
 a=x.copy();a[128:256]*=np.sqrt(max(0.,1-loss/max(capacity,1e-30)));return a

def pairs(X,Y):
 d=X@Y.T;n=(np.linalg.norm(X,axis=1)[:,None]*np.linalg.norm(Y,axis=1)[None,:]);return d,d/n

def summarize(d,c):
 z=d<0;return dict(pairs=int(d.size),negative=int(z.sum()),negative_dot_abs_mean=float(np.abs(d[z]).mean())if z.any()else 0.,negative_cos_abs_mean=float(np.abs(c[z]).mean())if z.any()else 0.,negative_dot_abs_total=float(np.abs(d[z]).sum()),mean_cos=float(c.mean()))

def run(p):
 raw=p.read_bytes();r=json.loads(raw);assert r['status']=='complete';out=[]
 for arm,a in r['arms'].items():
  if arm not in('raw','shared','typed','typed_sign'):continue
  e=a['evaluations'];old=e['A6'];late=e['B3'];drift=[]
  for sid in r['A']+r['AH']:
   x=onset(old[sid]);y=onset(late[sid]);
   if x is None or y is None:continue
   d=norm(x)-norm(y);total=float(d@d);drift.append(dict(sid=sid,total=total,change_fraction={k:float(d[lo:hi]@d[lo:hi])/max(total,1e-30)for k,(lo,hi)in BLOCKS.items()},old_energy={k:float(norm(x)[lo:hi]@norm(x)[lo:hi])for k,(lo,hi)in BLOCKS.items()},new_energy={k:float(norm(y)[lo:hi]@norm(y)[lo:hi])for k,(lo,hi)in BLOCKS.items()}))
  records={}
  for l in a['lessons']:
   for c in l['credit']:
    if c.get('local')is None or not c.get('native_updated'):continue
    z=c['local'];phase='STOP'if c['target']==50256 else 'ONSET';
    if phase=='ONSET':records[l['phase'],l['sid']]=raw_feature(z)
  Ash=[s for s in r['A']if ('A',s)in records];Bsh=[s for s in r['B']if ('B',s)in records];assert len(Ash)==len(Bsh)==4;X=np.stack([records['A',s]for s in Ash]);Y=np.stack([records['B',s]for s in Bsh]);stats={}
  for space,xx,yy in [('bound',X,Y),('physical_inverse',np.stack([inverse(x,s,arm)for x,s in zip(X,Ash)]),np.stack([inverse(y,s,arm)for y,s in zip(Y,Bsh)]))]:
   d,c=pairs(xx,yy);blocks={k:(xx[:,lo:hi]@yy[:,lo:hi].T).tolist()for k,(lo,hi)in BLOCKS.items()};gains=[]
   for gain0 in(1.,.25,0.):
    for mode in ('population','uniform','transition_sham'):
     xq=[gain(x,gain0,mode)for x in xx];yq=[gain(y,gain0,mode)for y in yy];idx=[i for i,x in enumerate(xq)if x is not None];jdx=[i for i,x in enumerate(yq)if x is not None];
     if not idx or not jdx:gains.append(dict(gain=gain0,mode=mode,eligible_pairs=0,all_pairs=len(xx)*len(yy)));continue
     xq=np.stack([xq[i]for i in idx]);yq=np.stack([yq[i]for i in jdx]);d0,c0=pairs(xq,yq);cross=np.array([PANEL[Ash[i]].context.literal for i in idx])[:,None]!=np.array([PANEL[Bsh[i]].context.literal for i in jdx])[None,:];gains.append(dict(cross_context=summarize(d0[cross],c0[cross]),same_context=summarize(d0[~cross],c0[~cross]),gain=gain0,mode=mode,eligible_pairs=d0.size,all_pairs=len(xx)*len(yy),old_norm_ratio=float(np.mean(np.linalg.norm(xq,axis=1)/np.linalg.norm(xx[idx],axis=1))),new_norm_ratio=float(np.mean(np.linalg.norm(yq,axis=1)/np.linalg.norm(yy[jdx],axis=1))),**summarize(d0,c0)))
   stats[space]=dict(base=summarize(d,c),block_dots=blocks,gains=gains)
  context_geometry=[]
  for phase in ('A6','B3'):
   for train,held in ((r['A'],r['AH']),(r['B'],r['BH'])):
    tr=[(s,onset(e[phase][s]))for s in train];te=[(s,onset(e[phase][s]))for s in held];tr=[(s,x)for s,x in tr if x is not None];te=[(s,x)for s,x in te if x is not None];
    if len(tr)<3 or not te:continue
    for space in ('bound','physical_inverse'):
     for gg in (1.,.25,0.):
      for mode in ('population','uniform','transition_sham'):
       rr=[(s,gain(x if space=='bound'else inverse(x,s,arm),gg,mode))for s,x in tr];hh=[(s,gain(x if space=='bound'else inverse(x,s,arm),gg,mode))for s,x in te];rr=[(s,x)for s,x in rr if x is not None];hh=[(s,x)for s,x in hh if x is not None];groups=sorted({PANEL[s].context.literal for s,x in rr});
       if len(groups)!=2 or not hh:continue
       centers=np.stack([norm(np.stack([norm(x)for s,x in rr if PANEL[s].context.literal==k]).mean(0))for k in groups]);q=norm(np.stack([x for s,x in hh]));y=np.array([groups.index(PANEL[s].context.literal)for s,x in hh]);scores=q@centers.T;context_geometry.append(dict(phase=phase,cohort=train[0],space=space,gain=gg,mode=mode,queries=len(hh),correct=int(sum(scores.argmax(1)==y)),margins=(scores[np.arange(len(y)),y]-scores[np.arange(len(y)),1-y]).tolist()))
  out.append(dict(arm=arm,drift=drift,train_A=Ash,train_B=Bsh,interference=stats,context_geometry=context_geometry))
 return dict(seed=r['seed'],source=p.name,source_sha=hashlib.sha256(raw).hexdigest(),arms=out)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[run(Path(x))for x in sys.argv[2:]];p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
