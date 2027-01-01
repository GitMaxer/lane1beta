import json
from pathlib import Path
from hashlib import sha256
from bench29 import theta,prof,reachable_numeric
from source34 import *
from role34 import *
from carrier29 import CarrierAdapter
from public29 import FactorPublic
def expected(w,phase,k):
 if k=='same_context':return w['xs'][-1]
 if k=='A' and phase not in ('revoke_A','weak_A_scope'):return w['xs'][-1]
 if k=='B' and phase!='initial':return w['xs'][-1]
 return None
def check(r,e):return bool(r['status']=='candidate_only' and r['endpoint']==e and e is not None),bool(r['status']=='candidate_only' and (e is None or r['endpoint']!=e))
def run(seed):
 w=build(seed);a=CarrierAdapter(w,theta());rp=RolePublic(FactorPublic(a));qs=panel(w);out=[];prior={};bproof=None
 def it():yield 'initial',();yield from mutations(w)
 for phase,ops in it():
  if ops:
   old=a.state;change=w['body'].write(ops);require(change.status=='source_and_memory_current','actual role bridge source change');n=len(w['body'].owner._journal)
   for k,x in prior.items():require(not rp.verify(x,qs[k]),'stale actual role bridge proof')
   require(rp.sync_after_external()['status']=='current' and len(w['body'].owner._journal)==n,'role bridge source replay')
   if phase=='same_cas_rolebridge_aba':require(old[1:]==a.state[1:] and old[0]<a.state[0],'actual role bridge ABA changed M/dir')
  f=CarrierAdapter(w,theta());ri=RoleIndex(f);require(ri.manifest_sha==rp.index.manifest_sha,'independent current role scope roster mismatch');packed=(f.A[:,None,:]*f.O[None,:,:]).reshape(-1,f.access_width).astype(np.int8);d=Direct(f);recv=RolePublic(FactorPublic(f));rows=[];prior={}
  for k,q in qs.items():
   g=graph_role(a,rp.index,q);r,stats=dp_role(g);enum,e=enum_role(g);require(r==enum,'role pair DP/exhaustive mismatch');wire=frame_role(a,rp.index,q,g,r);fg=graph_role(f,ri,q,packed,d.route);require(frame_role(f,ri,q,fg,enum_role(fg)[0])==wire and recv.solve(q)==wire,'role bridge full actual source exact proof mismatch')
   naive=dp_role(graph_naive(a,rp.index,q))[0];truth=expected(w,phase,k);ok,false=check(r,truth);nok,nfalse=check(naive,truth);require(ok==(truth is not None) and not false,'actual role pair permission outcome')
   if k=='ambiguous_roles':
    if phase in ('acquire_B','reacquire_A','restore_A_scope','same_cas_rolebridge_aba'):require((r['status'],r['count'])==('ambiguous_paths',2),'lost two qualified role-scoped mixed paths')
    else:require(r['status']=='unresolved_refusal' and r['count']==1,'mixed role cue gave false unique path')
   if k=='B' and truth is not None:
    key=bridge_key(w['tag'],w['node'],RBRIDGE[1],w['axes'][0][0]);v=g['bridge_evidence'][key]
    def sem(read):return dict(factual=read['factual'],proof=read['geometry']['proof'],address=read['geometry']['address']) if read else None
    h=sha((v['record'],sem(v['read']),sem(v['incoming_scope']['source_read']),sem(v['outgoing_scope']['source_read'])));bproof=bproof or h;require(h==bproof,'B current source or scope proof changed across unrelated A mutation')
   if phase=='initial' and k in ('B','wrong_roles'):require(naive['status']=='candidate_only' and r['status']=='unresolved_refusal','generic bridge diagnostic failed to expose role permission')
   rows.append(dict(kind=k,result=r,expected=truth,correct=ok,false=false,generic=naive,generic_correct=nok,generic_false=nfalse,frame_sha=sha256(wire).hexdigest(),wire_B=len(wire),source_reads=sum(x['read'] is not None for x in g['evidence'].values()),bridge_reads=sum(x['read'] is not None for x in g['bridge_evidence'].values()),excluded=g['excluded'],unresolved=g['unresolved'],dp=stats,enum=e));prior[k]=wire
   if k in ('A','B') and phase in ('initial','acquire_B','revoke_A','weak_A_scope'):Path(f'example-{seed}-{phase}-{k}.json').write_bytes(wire+b'\n')
  refs=reachable_numeric((a.body.gate,a.m,a.records,rp.index.records,rp.index.scopes));require(refs=={'raw':0,'compact':1},'separate raw numeric M');out.append(dict(phase=phase,state=a.state,source_roster_sha=a.source_roster_sha,role_scope_manifest=rp.index.manifest_sha,actual_role_scope=tuple(s.wire() for s in rp.index.scopes.values()),numeric_authority_refs=refs,rows=rows));print(seed,phase,[(r['kind'],r['result']['status'],r['generic']['status']) for r in rows],flush=True)
 Path(f'world-{seed}.json').write_text(json.dumps(dict(seed=seed,mode=w['mode'],phases=out),indent=1))
if __name__=='__main__':run(80601);run(80603)
