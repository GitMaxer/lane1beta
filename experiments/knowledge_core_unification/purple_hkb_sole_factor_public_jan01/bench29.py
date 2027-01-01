import json,time,statistics,tracemalloc,types,gc
from pathlib import Path
from source29 import *
from carrier29 import *
from public29 import *
from fixture27 import target_key
from search27 import panel
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Route
from experiments.knowledge_core_unification.purple_compact_sole_jan01.gate import source_cost
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
THETA_PIN='6ee23a2bc0c5ee59bb3584989fb29332e5c124520165e1f102cc3c84811eee76'
PHASES=('initial','new_combo','new_identity','new_role','new_context','local_revision','weak_competitor','revoke_competitor','revoke_combo','same_cas_aba')
FOCUS={
 'new_combo':('distant','missing_combo','missing_mix','old','new_identity','unknown'),
 'new_identity':('distant','missing_mix','new_identity','new_role','old','partial_distant'),
 'new_role':('distant','missing_mix','new_role','new_context','old','unknown'),
 'new_context':('distant','missing_mix','new_context','new_identity','new_role','mixed_existing'),
 'local_revision':('distant','old','old_revised','missing_mix','new_context','mixed_existing'),
 'weak_competitor':('distant','old','old_revised','missing_mix','mixed_existing','unknown'),
 'revoke_competitor':('distant','old','old_revised','missing_mix','mixed_existing','partial_distant'),
 'revoke_combo':('distant','old_revised','missing_combo','missing_mix','new_context','unknown'),
}
def theta():
 f=Path(__file__).parent.parent/'purple-hkb-partial-factor-adapter-jan01'/'theta.json';a=json.loads(f.read_bytes());p=a.pop('theta_sha');require(p==THETA_PIN==sha(a),'frozen actual Theta mismatch');return a
def prof(fn):t=time.perf_counter_ns();x=fn();return x,time.perf_counter_ns()-t

def reachable_numeric(o):
 seen=set();raw=compact=0;skip=(type,types.ModuleType,types.FunctionType,types.BuiltinFunctionType,types.MethodType,types.CodeType,np.ndarray)
 def walk(x):
  nonlocal raw,compact
  if id(x) in seen or isinstance(x,skip):return
  seen.add(id(x))
  if type(x)is Memory:raw+=1
  if type(x)is CompactM:compact+=1
  if isinstance(x,dict):
   for k,v in x.items():walk(k);walk(v)
  elif isinstance(x,(tuple,list,set,frozenset)):
   for y in x:walk(y)
  elif isinstance(x,MappingProxyType):
   for y in gc.get_referents(x):walk(y)
  elif not isinstance(x,(str,bytes,bytearray,int,float,bool,complex,type(None))):
   if hasattr(x,'__dict__'):walk(vars(x))
   for c in type(x).__mro__:
    sl=getattr(c,'__slots__',())
    if type(sl)is str:sl=(sl,)
    for k in sl:
     if k not in ('__dict__','__weakref__') and hasattr(x,k):walk(getattr(x,k))
 walk(o);return dict(raw=raw,compact=compact)

def memory(a,flat):
 b=a.body;g=b.gate;m=a.m
 if type(b)is BodyInterface:
  raw=m.allocation();s=source_cost(b.owner,g.incidence,g.issued.root);numeric=raw['payload']+raw['directory']+raw['generation_and_epoch'];base=s['total']+numeric+8*len(m.pages)+128
 else:
  z=g.allocation();base=z['combined'];numeric=z['m_wire']
 seen=set();stock=heap(g,seen);common=heap((a.records,a.slots,a.routes,a.axes,a.banks,a.dims,a.active,a.manifest,a.theta,a.weights,a.blocked,a.cursor.sources,a.cursor.events,a._prov,a._pages_index),seen);factor=heap((a.A,a.O),set(seen));fheap=heap(flat.full,set(seen));x=a.footprint();metadata=x['manifest_B']+x['cursor_metadata_B']+x['anchor_int8_B']+x['active_index_B']
 refs=reachable_numeric((g,a.records,a.slots,a.routes,a._prov,a._pages_index,a.m));require(refs==({'raw':1,'compact':0} if type(b)is BodyInterface else {'raw':0,'compact':1}),'duplicate numeric M in current factor authority')
 return x|dict(carrier_numeric_B=numeric,carrier_total_logical_B=base,factor_total_logical_B=base+metadata+x['factor_pair_object_float_B'],flat_total_logical_B=base+metadata+x['full_complement_matrix_B'],carrier_heap_B=stock,shared_adapter_heap_B=common,factor_matrix_heap_B=factor,flat_matrix_heap_B=fheap,factor_total_heap_B=stock+common+factor,flat_total_heap_B=stock+common+fheap,numeric_authority_refs=refs,access_width=a.access_width,page_widths=tuple(sorted({len(p.vector) if type(b)is BodyInterface else p.width for p in m.pages})),qualified_routes=len(a.active),possible_products=int(np.prod(a.shape)))

def expected(q,phase):
 i=PHASES.index(phase);k=q['kind']
 if k=='old':return q['truth'] if i<5 else None
 if k=='old_revised':return q['truth'] if i>=5 and i!=6 else None
 if k in ('distant','noisy_distant','partial_distant'):return q['truth']
 if k in ('missing_combo','missing_mix'):return q['truth'] if 1<=i<8 else None
 if k in ('new_identity','new_role','new_context'):return q['truth'] if i>=PHASES.index(k) else None
 return None

def eval_frame(f,truth):
 good=f.candidate==truth and truth is not None;return bool(good),bool(f.candidate is not None and not good)
def sem(f):
 read=f.source_read
 source=None
 if read is not None:source=dict(factual=read['factual'],geometry_proof=read['geometry']['proof'],levels=read['geometry']['levels'],address=read['geometry']['address'],status=read['geometry']['status'])
 return dict(status=f.status,winning_product=f.winning_product,candidate=f.candidate,exact_top_two=f.exact_top_two,factor_resonances=f.factor_resonances,source=source)
def run(seed,mode,t):
 w,carrier_ns=prof(lambda:build(seed,mode));a,boot_ns=prof(lambda:CarrierAdapter(w,t));public=FactorPublic(a);follower=CarrierAdapter(w,t);fpub=FactorPublic(follower);queries={q['kind']:q for q in panel(w)};phases=[];old_distant=a.routes[w['distant']].wire()
 print('carrier',seed,mode,a.shape,a.source_roster_sha,flush=True)
 def iterator():
  yield 'initial',()
  yield from mutations(w)
 for phase,ops in iterator():
  delta=follow=pending=None;up=fo=None
  if ops:
   if phase=='new_combo' and mode!='raw':
    q=FactorCue.from_panel(queries['missing_mix'],w['width']);old=public.propose_factor(q);g=w['body'].gate;generous=g.combined_budget;cap=g.allocation()['combined'];g.combined_budget=cap
    p,pend_ns=prof(lambda:a.update(ops));require(p['status']=='source_committed_memory_pending','actual combined hard cap did not commit pending')
    pf=public.propose_factor(q);require(pf.status=='pending_memory' and pf.candidate is None and pf.source_read is None and not public.verify_factor(old,q),'stale/pending public factor accepted')
    c,pred,o=w['future']['combo'];packet=_probe(target_key(w['tag'],c,pred,o)).wire();read=public.read(packet)
    require(read.factual['status']=='observed' and read.geometry['status']=='pending_memory' and read.generation is None and public.verify_read(read,packet),'committed direct factual source pending geometry not separated')
    fp=fpub.propose_factor(q);require(fp.status=='pending_memory' and fp.source_read is None,'follower pending factor read')
    pending=dict(cap=cap,pending=p,source_read=json.loads(read.wire()),factor_frame=json.loads(pf.wire()),old_frame_rejected=True,pending_ns=pend_ns,pending_numeric_refs=reachable_numeric(g))
    delta,up=prof(lambda:a.resume(generous));follow,fo=prof(lambda:follower.follow());pending['reissue_state']=a.state
   else:
    delta,up=prof(lambda:a.update(ops));require(delta['status']=='source_and_memory_current','unexpected source pending');follow,fo=prof(lambda:follower.follow())
   require(a.manifest_sha==follower.manifest_sha,'independent current delta factor manifest mismatch')
   if phase=='same_cas_aba':require(delta['before'][1:]==delta['after'][1:] and delta['before'][0]<delta['after'][0],'actual source-only ABA changed numeric carrier')
  full,full_ns=prof(lambda:CarrierAdapter(w,t));fullpub=FactorPublic(full);require(a.manifest_sha==full.manifest_sha==follower.manifest_sha and a.source_roster_sha==full.source_roster_sha,'complete current carrier source roster mismatch')
  require(a.routes[w['distant']].wire()==old_distant,'distant source route altered');flat,flat_boot_ns=prof(lambda:Flat(a));cost=memory(a,flat);records=[]
  selected=tuple(queries) if phase in ('initial','same_cas_aba') else FOCUS[phase]
  for j,kind in enumerate(selected):
   q=queries[kind];cue=FactorCue.from_panel(q,w['width']);p,prep_ns=prof(lambda:prepare(a,cue));d,dn=prof(lambda:dense(p));s,sn=prof(lambda:stripe(p));f,fln=prof(lambda:flat.query(p));require(same(d,s) and same(d,f),'exact full complement rank mismatch')
   frame,pub_ns=prof(lambda:public.propose_factor(cue));rf,recv_ns=prof(lambda:fullpub.propose_factor(cue));require(frame.wire()==rf.wire() and frame.exact_top_two==d,'independent current public factor frame mismatch')
   if j==0:require(fpub.verify_factor(frame,cue),'delta independent public receiver mismatch')
   truth=expected(q,phase);good,bad=eval_frame(frame,truth)
   # Existing public typed field route, separate hypothesis lane; exact query route given only for this comparison.
   legacy=None;legacy_ns=None
   if kind in ('distant','missing_mix'):
    c,pred,o=q['target'];route=Route((w['tag'],c,0),pred,ROLES[pred][0],ROLES[pred][1],q['content']);lr,legacy_ns=prof(lambda:public.propose((route,)))
    require(type(lr)is ProposalFrame and not lr.source_authority and not lr.execution_permitted,'legacy public proposal authority changed')
    legacy=dict(status=lr.status,selected=lr.selected,verified=public.verify_proposal(lr,(route,)))
   sample=None
   if phase in ('initial','same_cas_aba') and kind=='missing_mix':
    sample=json.loads(frame.wire());Path(f'example-{seed}-{mode}-{phase}.json').write_bytes(encode(sample))
   records.append(dict(kind=kind,truth=truth,target=q['target'],correct=good,false=bad,sem=sem(frame),frame_sha=sha256(frame.wire()).hexdigest(),wire_bytes=len(frame.wire()),prep_ns=prep_ns,dense_ns=dn,stripe_ns=sn,flat_ns=fln,public_ns=pub_ns,receiver_ns=recv_ns,legacy=legacy,legacy_ns=legacy_ns))
   print(seed,mode,phase,kind,frame.status,good,bad,flush=True)
  shift=dict(phase=phase,state=a.state,carrier=a.authority,policy_sha=a.policy_sha,source_roster_sha=a.source_roster_sha,source_journal_sha=sha256(w['body'].owner.dumps()).hexdigest(),manifest_sha=a.manifest_sha,delta=delta,follow=follow,pending=pending,update_ns=up,follow_ns=fo,full_boot_ns=full_ns,flat_boot_ns=flat_boot_ns,memory=cost,queries=records)
  phases.append(shift)
  print('phase complete',seed,mode,phase,delta and (delta['refreshed'],delta['reused'],delta['decoded_pages']),flush=True)
 meta=dict(seed=seed,width=w['width'],mode=mode,carrier=a.authority,carrier_boot_ns=carrier_ns,index_boot_ns=boot_ns,theta_sha=a.theta_sha)
 for j in range(2):
  raw=encode(dict(meta=meta,phases=phases[j*5:(j+1)*5]));require(len(raw)<500000,'source evidence cap');Path(f'world-{seed}-{mode}-{j}.json').write_bytes(raw)
 print('complete',seed,mode,flush=True)
 return phases

def compare(arms):
 exact=0
 for ps in zip(*arms,strict=True):
  p0=ps[0]
  for p in ps[1:]:
   require(p['phase']==p0['phase'] and p['state'][0]==p0['state'][0] and p['source_journal_sha']==p0['source_journal_sha'] and p['source_roster_sha']==p0['source_roster_sha'],'cross-carrier current source journals/roster differ')
   for a,b in zip(p0['queries'],p['queries'],strict=True):require(a['sem']==b['sem'],'cross-carrier current factor/source semantics differ');exact+=1
  require(ps[2]['state']==ps[3]['state'] and ps[2]['manifest_sha']!=ps[3]['manifest_sha'],'stock/persistent compact numeric pin or distinct authority mismatch')
 return exact
if __name__=='__main__':
 t=theta()
 for seed in SIZES:
  arms=[run(seed,mode,t) for mode in MODES];print('cross exact',seed,compare(arms),flush=True)
