import numpy as np
from source29 import KnowledgeBody,Memory,BodyInterface,CodecPolicy,CompactGate,PersistentCompactGate,PersistentAtlas,SoleSurface
from fixture27 import FACTORS,DESC,DROLES,PRED,ROLES,DESCTARGET,random_field,rec,packet,EMPTY,marker_cue
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.hkb.contract import require
from public29 import FactorCue
from search27 import product,sparse,mixfield
SIZES={80201:(256,4),80203:(512,6),80209:(512,8)}
MODES=('raw','flat','persistent')
KINDS=('clean','context_mix','continuity_mix','missing_role','partial','noisy','unknown','broken_order','first_alias','distant','role_mix','switch_context')
def build(seed,mode):
 width,depth=SIZES[seed];rng=np.random.default_rng(seed);tag='strict-factor-path-'+str(seed);cc=tuple(tag+'-context-'+str(i) for i in range(3));rr=PRED[:3];xs=tuple(tag+'-x-'+str(i) for i in range(depth+1));ys=tuple(tag+'-y-'+str(i) for i in range(depth+1));objects=xs+ys;schema={p:ROLES[p] for p in rr}|{DESC[f]:DROLES for f in FACTORS};owner=KnowledgeBody(tag,list(cc)+list(rr)+list(objects)+[DESCTARGET],schema,deep_limit=4096);axes=(cc,rr,objects);markers={f:{v:random_field(rng) for v in axis} for f,axis in zip(FACTORS,axes)};markers['context'][cc[1]]=markers['context'][cc[0]];markers['role'][rr[1]]=markers['role'][rr[0]];markers['role'][rr[2]]=markers['role'][rr[0]]
 for x,y in zip(xs,ys):markers['object'][y]=markers['object'][x]
 fields={};base={x:random_field(rng) for x in objects}
 for x,y in zip(xs,ys):base[y]=base[x]
 for f,axis in zip(FACTORS,axes):
  for v in axis:rec(owner,tag,'descriptor-'+v,v,DESC[f],DESCTARGET,EMPTY,markers[f][v],(tag,'registry',0))
 for c in cc[:2]:
  for seq in (xs,ys):
   for j in range(depth):
    o=seq[j];target=seq[j+1];v=base[o]
    for p in rr[:2]:
     k=(c,p,o);rec(owner,tag,event(k),o,p,target,EMPTY,v,(tag,c,0));fields[k]=v
 # Third context and role remain actual descriptors but all their products absent.
 require(mode in MODES,'unknown source mode')
 if mode=='raw':body=BodyInterface(Memory.acquire(owner,tuple(schema),width=width,seed=seed),owner)
 else:
  policy=CodecPolicy(tuple(sorted(schema)),seed,representation='flat' if mode=='flat' else 'compact',locality='direct' if mode=='flat' else 'context',layout_budget=1<<25,column_cache_budget=1<<20,decision_cache_budget=1<<19)
  if mode=='persistent':PersistentAtlas.attach(owner);gate=PersistentCompactGate(owner,policy,50_000_000)
  else:gate=CompactGate(owner,policy,50_000_000)
  body=SoleSurface(gate)
 return dict(seed=seed,width=width,depth=depth,tag=tag,axes=axes,markers=markers,fields=fields,base_fields=base,xs=xs,ys=ys,body=body)
def event(k):return 'edge-'+'-'.join(k)
def live(w,k):return [(pin,row) for pin,row in w['body'].owner._active.values() if row.scope==w['tag'] and row.event==event(k)]
def revision(w,k,new):
 c,p,o=k;return tuple(Write(packet(event(k),row.group,o,p,new,EMPTY,w['base_fields'][o],(w['tag'],c,0),revision=row.revision+1),row.revision) for pin,row in live(w,k))
def mutations(w):
 c0,c1,c2=w['axes'][0];r0,r1,r2=w['axes'][1];xs,ys=w['xs'],w['ys'];mid=w['depth']//2;key=(c0,r0,xs[mid]);other=(c1,r0,xs[mid])
 yield 'revision',revision(w,key,ys[mid+1])
 yield 'undo',revision(w,key,xs[mid+1])
 yield 'cycle',revision(w,key,xs[0])
 yield 'restore_cycle',revision(w,key,xs[mid+1])
 yield 'weak',(Write(packet('weak-other','single-weak-witness',xs[mid],r0,ys[mid+1],EMPTY,w['base_fields'][xs[mid]],(w['tag'],c0,0)),None),)
 yield 'revoke_weak',tuple(Revoke(_receipt(pin)) for pin,row in w['body'].owner._active.values() if row.event=='weak-other')
 yield 'revoke_context',tuple(Revoke(_receipt(pin)) for pin,row in live(w,other))
 # New actual edge with independent distinct event/receipt, rather than revive deleted revision.
 c,p,o=other;yield 'reacquire_context',tuple(Write(packet('reacquired-'+event(other),f'{w["tag"]}-witness-{g}',o,p,xs[mid+1],EMPTY,w['base_fields'][o],(w['tag'],c,0)),None) for g in (0,1))
 # The final target is not a left-side route. Its descriptor can disappear while every edge stays.
 descriptor_event='descriptor-'+xs[-1]
 yield 'revoke_endpoint_descriptor',tuple(Revoke(_receipt(pin)) for pin,row in w['body'].owner._active.values() if row.event==descriptor_event)
 yield 'reacquire_endpoint_descriptor',tuple(Write(packet('reacquired-'+descriptor_event,f'{w["tag"]}-witness-{g}',xs[-1],DESC['object'],DESCTARGET,EMPTY,w['markers']['object'][xs[-1]],(w['tag'],'registry',0)),None) for g in (0,1))
 rep=KnowledgeBody.loads(w['body'].owner.dumps());scope=(w['tag']+'-aba','outside',0);ops=tuple(Write(packet('temporary-aba','aba-witness-'+str(g),xs[0],r0,xs[1],EMPTY,w['base_fields'][xs[0]],scope),None) for g in (0,1));pins=tuple(rep.write(x.packet,expected_prior=None).receipt for x in ops);del rep
 yield 'same_cas_aba',ops+tuple(Revoke(x) for x in pins)
def panel(w):
 rng=np.random.default_rng(w['seed']+883000);c0,c1,c2=w['axes'][0];r0,r1,r2=w['axes'][1];xs,ys=w['xs'],w['ys'];mid=w['depth']//2;out={}
 for kind in KINDS:
  qs=[]
  for j in range(w['depth']):
   k=(c0,r0,ys[j] if kind=='distant' else xs[j]);other=None
   if kind=='context_mix':other=(c1,r0,xs[j])
   if kind=='continuity_mix' and j>0:other=(c0,r0,ys[j])
   if kind=='first_alias' and j==0:other=(c0,r0,ys[j])
   if kind=='missing_role' and j==mid:other=(c0,r2,xs[j])
   if kind=='role_mix':other=(c0,r1,xs[j])
   if kind=='switch_context' and j>=mid:k=(c1,r0,xs[j])
   if kind=='broken_order' and j==mid:k=(c0,r0,ys[j])
   y=product(w,k);markers=tuple(w['markers'][f][v] for f,v in zip(FACTORS,k));content=w['base_fields'][k[2]]
   if other is not None:
    y=(y+product(w,other))*.5
    require(all(a==w['markers'][f][v] for a,f,v in zip(markers,FACTORS,other)),'expected fixture descriptor aliases')
   if kind=='partial' and j==mid:
    y=sparse(y,rng,.25,.1);markers=tuple(marker_cue(v,rng,f,.12,2) for f,v in zip(FACTORS,markers))
   if kind=='noisy':y=sparse(y,rng,.65,.15);markers=tuple(marker_cue(v,rng,f,.15,1) for f,v in zip(FACTORS,markers))
   if kind=='unknown' and j==mid:y=sparse(rng.choice((-1,1),w['width']).astype(float),rng,.5);markers=tuple(random_field(rng) for _ in FACTORS)
   qs.append(FactorCue(w['width'],tuple(map(float,y)),markers,content))
  out[kind]=tuple(qs)
 return out
