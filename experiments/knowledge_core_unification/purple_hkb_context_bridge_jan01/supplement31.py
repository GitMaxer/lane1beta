import json
from pathlib import Path
from source31 import *
from path31 import *
from bench29 import theta
from carrier29 import CarrierAdapter
from public29 import Flat
from hashlib import sha256
SIZES.update({80311:(256,5),80313:(512,7)})
def queries(w):
 c0,c1,c2=w['axes'][0];r0,r1,r2=w['axes'][1];out={};s1,s2=w['s1'],w['s2']
 for kind in ('switch_roles','context_return','return_roles','alias_y'):
  qs=[]
  for j in range(w['depth']):
   o=w['ys'][j] if kind=='alias_y' else w['xs'][j];c=c0 if j<s1 or kind in ('context_return','return_roles') and j>=s2 else c1;k=(c,r0,o);markers=tuple(w['markers'][f][v] for f,v in zip(FACTORS,k));y=product(w,k)
   if kind in ('switch_roles','return_roles'):y=(y+product(w,(c,r1,o)))*.5
   qs.append(FactorCue(w['width'],tuple(map(float,y)),markers,w['base_fields'][o]))
  out[kind]=PathCue(tuple(qs))
 return out
def changes(w):
 c0,c1,c2=w['axes'][0];x=w['xs'][w['s1']];later=w['xs'][w['s2']];y=w['ys'][w['s1']];bf=w['bf']
 yield 'duplicate',writes(w,'supplement-duplicate',c0,BRIDGE[1],c1,x,bf['duplicate'])
 yield 'weak',writes(w,'supplement-weak',c0,BRIDGE[2],c1,x,bf['weak'],(0,))
 yield 'revoke_weak',revoke(w,'supplement-weak')
 yield 'return_bridge',writes(w,'supplement-return',c1,BRIDGE[1],c0,later,bf['reverse'])
 yield 'weak_y_only',writes(w,'supplement-weak-y',c0,BRIDGE[2],c1,y,bf['alias'],(0,))
 yield 'revoke_return',revoke(w,'supplement-return')
 yield 'revoke_duplicate',revoke(w,'supplement-duplicate')
def run(seed,mode):
 w=build(seed,mode);a=CarrierAdapter(w,theta());bp=BridgePublic(FactorPublic(a));q=queries(w);out=[];active_duplicate=False;weak=False;can_return=False
 def it():yield 'initial',();yield from changes(w)
 for phase,ops in it():
  if ops:
   old=bp.solve(q['switch_roles']);require(w['body'].write(ops).status=='source_and_memory_current','source supplement commit');require(not bp.verify(old,q['switch_roles']),'stale supplement proof');n=len(w['body'].owner._journal);change=bp.sync_after_external();require(change['status']=='current' and not change['source_replayed'] and len(w['body'].owner._journal)==n,'source supplement sync replay')
  if phase=='duplicate':active_duplicate=True
  if phase=='weak':weak=True
  if phase=='revoke_weak':weak=False
  if phase=='return_bridge':can_return=True
  if phase=='revoke_return':can_return=False
  if phase=='revoke_duplicate':active_duplicate=False
  b=CarrierAdapter(w,theta());bi=BridgeIndex(b);packed=(b.A[:,None,:]*b.O[None,:,:]).reshape(-1,b.access_width).astype(np.int8);d=Direct(b);recv=BridgePublic(FactorPublic(b));rows=[]
  for k,qq in q.items():
   g=graph_bridge(a,bp.index,qq);r,dpstats=dp_strict(g);enumerated,exstats=enum_strict(g);require(r==enumerated,'supplement DP/enum mismatch');wire=frame_bridge(a,bp.index,qq,g,r);fg=graph_bridge(b,bi,qq,packed,d.route);require(frame_bridge(b,bi,qq,fg,enum_strict(fg)[0])==wire and recv.solve(qq)==wire,'supplement exact current proof mismatch')
   multiplier=2 if active_duplicate else 1
   if k=='switch_roles':require(r['count']==multiplier*2**w['depth'] and r['status']==('unresolved_refusal' if weak else 'ambiguous_paths'),'role×bridge path multiplicity')
   if k in ('context_return','return_roles'):
    if can_return:
     count=multiplier*(2**w['depth'] if k=='return_roles' else 1);require(r['count']==count and not g['cycles'] and r['status']==('candidate_only' if count==1 else 'ambiguous_paths'),'explicit context revisit not a source-object cycle')
    else:require(r['status']=='unresolved_refusal','unproven return bridge')
   if k=='alias_y':require(r['status']=='unresolved_refusal','aliased object weak bridge authorized')
   rows.append(dict(kind=k,result=r,dp=dpstats,enumeration=exstats,bridge_reads=sum(v['read'] is not None for v in g['bridge_evidence'].values()),unresolved=g['unresolved'],frame_sha=sha256(wire).hexdigest(),wire_B=len(wire)))
   if phase in ('initial','duplicate','return_bridge') and k in ('switch_roles','context_return','return_roles'):Path(f'supplement-example-{seed}-{phase}-{k}.json').write_bytes(wire+b'\n')
  out.append(dict(phase=phase,state=a.state,rows=rows));print(seed,phase,[(r['kind'],r['result']['status'],r['result']['count']) for r in rows],flush=True)
 Path(f'supplement-{seed}.json').write_text(json.dumps(dict(seed=seed,mode=mode,phases=out),indent=1))
if __name__=='__main__':
 run(80311,'persistent');run(80313,'flat')
