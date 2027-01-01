"""Synthetic independently controlled channel provider; selectors never receive latent paths."""
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write
from world import packet,EMPTY,random_field
import fixtures as prior
from corroborate import *
DEV=(76101,76103,76109);HELD=(76201,76203,76209,76213)
ARMS=('single_greedy','naive_two_routes','strict_static','strict_adaptive')
KINDS=('clean','clean','partial','bad_domain_A','bad_domain_B','collusion_AB','weak_bad_A','mixed','unknown')
PROBS={'a':.94,'alias':.96,'b':.76,'c':.65}
Q_AVAIL={'context':1.,'role0':.8,'role1':.65,'role2':.75,'role3':.70,'middle':1.,'endpoint':.92}
def build(seed,arms=ARMS,cal=False):
 w=prior.build(seed,arms);w['registry']=Registry(w['body']._namespace());rng=np.random.default_rng(seed+212000);cases=[]
 p=w['paths'];q0=w['cases'][0]['q']
 for i,kind in enumerate(KINDS):
  if cal:kind='clean' if i==0 else 'partial'
  q=dict(q0);truth=() if kind=='unknown' else (p[int(rng.integers(len(p)))],)
  if kind=='unknown':q['cue']=random_field(rng)
  other=tuple(x for x in p if x not in truth);adversary=(other[int(rng.integers(len(other)))],) if truth else ()
  if kind=='mixed':truth=(truth[0],adversary[0])
  sources={}
  for n in QUESTIONS:
   # Alias route availability correlated with A, but not identical source packets.
   availability_draw={c:float(rng.random()) for c in CHANNELS};availability_draw['alias']=availability_draw['a']
   for c in CHANNELS:
    available=kind not in ('partial','mixed') or availability_draw[c]<PROBS[c]*Q_AVAIL[n]
    # Development clean should not dominate calibrated availability.
    if cal and kind=='clean':available=availability_draw[c]<PROBS[c]*Q_AVAIL[n]
    weak=(kind=='partial' and rng.random()<.14)
    wrong=(kind in ('bad_domain_A','collusion_AB','weak_bad_A') and c in ('a','alias')) or (kind in ('bad_domain_B','collusion_AB') and c=='b')
    if kind=='weak_bad_A' and wrong:weak=True
    src=adversary if wrong else truth
    values=tuple(sorted({x.val(n) for x in src})) if available else ()
    sources[n,c]=(values,weak)
  cases.append(dict(i=i,kind=kind,q=q,truth=truth,adversary=adversary,external=sources))
 w['cases']=cases;return w

def location(w,case,arm):return (w['tag']+'-queries',prior.qid(w['tag'],case['i'],arm))
def packets(w,case,arm,name,channel):
 scope,ident=location(w,case,arm);values,weak=case['external'][name,channel];out=[]
 for j,value in enumerate(values):
  event=ident+'-'+name+'-'+channel+'-'+str(j)
  for g in range(1 if weak else 2):
   out.append(Write(packet(event,f'{event}-witness-{g}',ident,'observe-'+name,value,EMPTY,w['edgefield'],(scope,'query-evidence-'+channel,0)),None))
 return tuple(out)
def observe(w,case,arm,action):
 before=w['snapshot'].state;ops=packets(w,case,arm,*action)
 if ops:
  change=w['snapshot'].update(ops);st=w['snapshot'].state;require(st[1:]==before[1:] and st[0]>before[0] and not change['geometry_changed'] and not change['affected'],'query channel observation modified knowledge graph')
 return dict(before=before,after=w['snapshot'].state,writes=len(ops))
