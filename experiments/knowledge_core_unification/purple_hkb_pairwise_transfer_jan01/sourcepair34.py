"""Fresh actual source split and balanced complete three-context ambiguity cues."""
import numpy as np
from source32 import *
from source33 import build as build_drift,phases as drift_phases,revision,focus as drift_focus,FRESH,DRIFT
FIT34=(80701,80703,80709);CAL34=(80711,80713);PAIR_CAL34=(80721,80723)
HELD34={80731:(256,4,'persistent'),80733:(512,5,'flat'),80739:(512,6,'raw')}
DRIFT34={80731:(0,1),80733:(1,2),80739:(2,0)}
def build(seed):
 require(seed in HELD34,'unknown fresh pairwise held source');FRESH.update(HELD34);DRIFT.update(DRIFT34);w=build_drift(seed);t=w['drift_type'];before,after=w['bridge_fields'][t];rng=np.random.default_rng(seed+807500);w['moderate_exemplar']=(partial(before,rng,2),partial(after,rng,2));return w
def phases(w):
 t=w['drift_type'];event=f'bridge-exemplar-{t}';yield 'moderate_sparse',revision(w,event,*w['moderate_exemplar']);yield 'restore_moderate',revision(w,event,*w['bridge_fields'][t]);yield from drift_phases(w)
def triple_path(w):
 cc,roles,objects=w['axes'];r=roles[0];xs=w['xs'];qs=[]
 for j in range(w['depth']):
  if j<w['s1']:k=(cc[0],r,xs[j]);y=product(w,k)
  else:
   k=(cc[1],r,xs[j]);v=np.stack([product(w,(c,r,xs[j])) for c in cc[1:4]]);s=v.sum(axis=0);sgn=np.sign(s);same=np.abs(s)==3;groups=[np.flatnonzero((~same)&(v[i]!=sgn)) for i in range(3)];n=min(map(len,groups));keep=same.copy()
   for g in groups:keep[g[:n]]=True
   y=np.where(keep,sgn,0.);scores=v@y;require(len(set(map(float,scores)))==1 and np.mean(keep)>=.25 and float(scores[0])/np.sum(abs(y))>=.35,'balanced actual three-way source cue not supported')
  markers=tuple(w['markers'][f][x] for f,x in zip(FACTORS,k));qs.append(FactorCue(w['width'],tuple(map(float,y)),markers,w['base_fields'][xs[j]]))
 return PathCue(tuple(qs))
def requests(w,phase):
 pair=[(r,'pair') for r in drift_focus(w,phase)]
 if phase=='initial':
  triple=[]
  for t in range(3):
   for k in ('clean','noisy','partial'):
    triple.append(next(r for r in w['panel'] if r['expected']==t and r['variant']==k and not r['adversarial']))
  for k in ('severe','mixed','unknown','indistinguishable','coherent_wrong'):triple.append(next(r for r in w['panel'] if r['variant']==k))
 else:
  t=w['drift_type'];u=w['rival_type'];triple=[next(r for r in w['panel'] if r['expected']==t and r['variant']==k and not r['adversarial']) for k in ('clean','partial')]
  triple.append(next(r for r in w['panel'] if r['expected']==u and r['variant']=='clean' and not r['adversarial']))
 return tuple(pair+[(r,'triple') for r in triple])
