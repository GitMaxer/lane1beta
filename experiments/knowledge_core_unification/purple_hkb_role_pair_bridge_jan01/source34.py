"""Actual separate role-pair-scoped source bridge fixture."""
import numpy as np
from source29 import KnowledgeBody,Memory,BodyInterface,CodecPolicy,CompactGate,PersistentCompactGate,PersistentAtlas,SoleSurface
from fixture27 import FACTORS,DESC,DROLES,PRED,ROLES,DESCTARGET,random_field,rec,packet,EMPTY
from source31 import BROLE
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.hkb.contract import require
from public29 import FactorCue
from deep30 import PathCue
from search27 import product
RBRIDGE=('role-pair-bridge-A34','role-pair-bridge-B34')
SCOPE_IN='role-scope-incoming34';SCOPE_OUT='role-scope-outgoing34';SCOPE_ROLES=('bridge-predicate34','semantic-relation34')
SIZES={80601:(256,4,'persistent'),80603:(512,6,'flat')}
KINDS=('A','B','wrong_roles','alias_object','same_context','ambiguous_roles')
def build(seed):
 width,depth,mode=SIZES[seed];rng=np.random.default_rng(seed);tag='role-bridge-'+str(seed);cc=(tag+'-context-0',tag+'-context-1');rr=PRED[:2];xs=tuple(tag+f'-x-{i}' for i in range(depth+1));ys=tuple(tag+f'-y-{i}' for i in range(depth+1));objects=xs+ys;schema={p:ROLES[p] for p in rr}|{DESC[f]:DROLES for f in FACTORS}|{p:BROLE for p in RBRIDGE}|{SCOPE_IN:SCOPE_ROLES,SCOPE_OUT:SCOPE_ROLES};owner=KnowledgeBody(tag,list(cc)+list(rr)+list(objects)+list(RBRIDGE)+[DESCTARGET],schema,deep_limit=4096);axes=(cc,rr,objects);markers={f:{v:random_field(rng) for v in axis} for f,axis in zip(FACTORS,axes)};markers['context'][cc[1]]=markers['context'][cc[0]];markers['role'][rr[1]]=markers['role'][rr[0]]
 for x,y in zip(xs,ys):markers['object'][y]=markers['object'][x]
 base={x:random_field(rng) for x in objects}
 for x,y in zip(xs,ys):base[y]=base[x]
 for f,axis in zip(FACTORS,axes):
  for v in axis:rec(owner,tag,'descriptor-'+v,v,DESC[f],DESCTARGET,EMPTY,markers[f][v],(tag,'registry',0))
 for c in cc:
  for seq in (xs,ys):
   for j in range(depth):
    for p in rr:rec(owner,tag,'edge-'+c+'-'+p+'-'+seq[j],seq[j],p,seq[j+1],EMPTY,base[seq[j]],(tag,c,0))
 fields={};scope={RBRIDGE[0]:(rr[0],rr[1]),RBRIDGE[1]:(rr[1],rr[0])};node=xs[depth//2]
 for b,(inc,out) in scope.items():
  for p,t in ((SCOPE_IN,inc),(SCOPE_OUT,out)):
   f=random_field(rng);fields[b,p]=f;rec(owner,tag,'scope-'+b+'-'+p,b,p,t,EMPTY,f,(tag,'role-bridge-registry',0))
 for b in RBRIDGE:fields[b]=random_field(rng)
 rec(owner,tag,'actual-bridge-A',cc[0],RBRIDGE[0],cc[1],EMPTY,fields[RBRIDGE[0]],(tag,node,1))
 policy=CodecPolicy(tuple(sorted(schema)),seed,representation='flat' if mode=='flat' else 'compact',locality='direct' if mode=='flat' else 'context',layout_budget=1<<25,column_cache_budget=1<<20,decision_cache_budget=1<<19)
 if mode=='persistent':PersistentAtlas.attach(owner);gate=PersistentCompactGate(owner,policy,50_000_000)
 else:gate=CompactGate(owner,policy,50_000_000)
 return dict(seed=seed,width=width,depth=depth,mode=mode,tag=tag,axes=axes,markers=markers,base_fields=base,xs=xs,ys=ys,fields=fields,node=node,body=SoleSurface(gate))
def scope_key(tag,b,p):return (tag,'role-bridge-registry',0,p,SCOPE_ROLES[0],b,SCOPE_ROLES[1])
def bridge_key(tag,node,b,origin):return (tag,node,1,b,BROLE[0],origin,BROLE[1])
def live(w,event):return [(pin,row) for pin,row in w['body'].owner._active.values() if row.scope==w['tag'] and row.event==event]
def revoke(w,event):return tuple(Revoke(_receipt(pin)) for pin,row in live(w,event))
def bridge_write(w,b,event):
 c0,c1=w['axes'][0];tag=w['tag'];return tuple(Write(packet(event,f'{tag}-{event}-witness-{g}',c0,b,c1,EMPTY,w['fields'][b],(tag,w['node'],1)),None) for g in (0,1))
def mutations(w):
 yield 'acquire_B',bridge_write(w,RBRIDGE[1],'actual-bridge-B')
 yield 'revoke_A',revoke(w,'actual-bridge-A')
 yield 'reacquire_A',bridge_write(w,RBRIDGE[0],'restored-bridge-A')
 event='scope-'+RBRIDGE[0]+'-'+SCOPE_IN;pin,row=live(w,event)[0];yield 'weak_A_scope',(Revoke(_receipt(pin)),)
 tag=w['tag'];r0=w['axes'][1][0];yield 'restore_A_scope',(Write(packet(event,f'{tag}-new-scope-witness',RBRIDGE[0],SCOPE_IN,r0,EMPTY,w['fields'][RBRIDGE[0],SCOPE_IN],(tag,'role-bridge-registry',0)),None),)
 rep=KnowledgeBody.loads(w['body'].owner.dumps());ops=bridge_write(w,RBRIDGE[1],'temporary-role-bridge-ABA');pins=tuple(rep.write(x.packet,expected_prior=None).receipt for x in ops);del rep
 yield 'same_cas_rolebridge_aba',ops+tuple(Revoke(x) for x in pins)
def panel(w):
 c0,c1=w['axes'][0];r0,r1=w['axes'][1];mid=w['depth']//2;out={}
 for kind in KINDS:
  qs=[]
  for j in range(w['depth']):
   o=w['ys'][j] if kind=='alias_object' else w['xs'][j];c=c0 if j<mid or kind=='same_context' else c1;r=r0
   if kind in ('A','alias_object') and j==mid:r=r1
   if kind=='B' and j==mid-1:r=r1
   k=(c,r,o);markers=tuple(w['markers'][f][x] for f,x in zip(FACTORS,k));bound=product(w,k)
   if kind=='ambiguous_roles' and j in (mid-1,mid):bound=(bound+product(w,(c,r1,o)))*.5
   qs.append(FactorCue(w['width'],tuple(map(float,bound)),markers,w['base_fields'][o]))
  out[kind]=PathCue(tuple(qs))
 return out
