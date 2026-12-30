"""Prospective V2, calibration support increased: end-to-end current cue/identity/category receipts → typed adaptive charts.
Authored geometry and observed type labels; no native owner, fact authority,
or learned text categorization. All source groups declared in this fixture.
V1 calibrated six departures per source; even six wins gives binomial tail
1/64=.015625 > frozen .01. V2 fresh seeds and ten departures per source;
unchanged gate, fit size, held size, geometry law and source receipt rules.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .qualified_typed_stream import QualifiedTypedStream
from .geometry import unit
from .source_typed_perception import source_signal
from ..global_merge.smoke import BASE,SHARED
import sys
sys.path.extend(map(str,(*SHARED,BASE.parent/'hmce'/'typed_atlas',BASE.parent/'hmce'/'ukc_bridge')))
from knowledge_core import KnowledgeCore,Cue
from typed_atlas import Atlas,Category,CategorySpec,IdentityWitness,Owner,Source,Span
from typed_view import TypedKnowledgeView
SEEDS=(4363,4373)

def panel(seed):
 rng=np.random.default_rng(seed);q=np.linalg.qr(rng.normal(size=(64,64)))[0];rot=np.stack([np.linalg.qr(rng.normal(size=(3,3)))[0]for _ in range(4)]);core=KnowledgeCore();owner=Owner('typed-stream');atlas=Atlas(owner,categories=(CategorySpec('mode',exclusive=True),));bridge=TypedKnowledgeView(core,atlas,owner);stream=QualifiedTypedStream(bridge,'s','attribute','object','mode',('literal','metaphor'));pins={};panels=[]
 for split,n in [('fit',24),('cal',20),('held',16)]:
  episodes=[]
  for category,delta in [('literal',1),('metaphor',-1)]:
   for eid,start in enumerate(rng.permutation(np.arange(n)%4)):
    c=int(start);z=unit3(rng.normal(size=3));cue_rows=[];group=f'{split}-{category}-{eid}'
    for t in range(3):
     identity=f'{group}-{t}';vec=unit(q[:,c]+.36*q[:,4:7]@z+.0018*rng.normal(size=64));core.add_anchor(identity,vec);a=atlas.mint(owner,identity);raw=b'x type';pp=[]
     for i in range(2):pp.append(atlas.register(owner,Source(f'{identity}-type{i}',0,f'{group}-type{i}',raw,(IdentityWitness(a,Span(0,1,b'x')),),(Category(a,'mode',category,True,Span(2,6,b'type')),))))
     bridge.bind(identity,a,pp[0]);pins[identity]=pp
     witnesses=tuple((f'{identity}-cue{i}',f'{group}-cue{i}')for i in range(2))
     for event,g in witnesses:core.observe_cue('s',identity,'attribute',identity,event,g)
     cue_rows.append(Cue('attribute',identity,witnesses,identity));z=(rot[c]if delta==1 else rot[(c-1)%4].T)@z;c=(c+delta)%4
    episodes.append(tuple(cue_rows))
  panels.append(tuple(episodes))
 f,c,h=panels;stream.extend(f);stream.extend(c,calibration=True);out=[]
 for ep in h:
  for steps in(1,2):
   p=stream.predict(ep[0],steps);_,y=source_signal(core,'s',(ep[steps],),'object');cos=None if p.vector is None else float(p.vector@y);out.append(dict(source=ep[0].identity,steps=steps,status=p.status,cos=cos,authority=p.execution_permitted))
 spaces=stream.spaces;atlas.revoke(owner,pins[f[0][1].identity][1]);stale=stream.stale;assert stale==(tuple(c.query_id for c in f[0]),)
 return dict(seed=seed,fit=len(f),cal=len(c),held=len(h),spaces=spaces,n=len(out),accepted=sum(r['cos']is not None for r in out),cos_ge_095=sum(r['cos']is not None and r['cos']>=.95 for r in out),authority=sum(r['authority']for r in out),stale_whole_episode=stale,rows=out)
def unit3(z):return z/np.linalg.norm(z)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[panel(s)for s in SEEDS];a.out.write_text(json.dumps(dict(scope='exact local current observably typed cue receipts over authored geometry; no external authentication/native activation',rows=rows),indent=2)+'\n');print([(r['seed'],r['spaces'],r['accepted'],r['cos_ge_095'],r['n'],r['stale_whole_episode'])for r in rows])
