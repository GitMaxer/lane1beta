"""Native genuine event-dependent mapping with same identity role and facet."""
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import stable_preflight as prior
import role_source_panel as rp
import stable_scoped_query as sq
import scoped_writer as sw
import transport as ct
from acquired_position_runner import available
SEED=3079
NAMES=('Jack','Emma','Noah','Lucy')
NAME_IDS=(3619,18966,18394,22162)
MODES=('scope_only','event_geometry','assignment_swap')
COLORS=('red','blue','green','pink')
COLOR_IDS=(2266,4171,4077,11398)
import event_source as es
import event_row_writer as ew
import event_row_controller as ec

def req(v,m):
 if not v:raise RuntimeError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def panel_source():
 events=[];truth={}
 for split,templates in [('train',(0,1)),('heldout',(2,))]:
  for i,pair in enumerate(((0,1),(2,3))):
   for j in (0,1):
    g,r=(NAMES[n]for n in (pair if j==0 else pair[::-1]))
    for k,role in enumerate(rp.ROLES):
     for n,place in enumerate(es.PLACES):
      for t in templates:
       key=f'{split}-{i}-{j}-{role}-{place}-{t}'
       events.append(es.event(key,split,t,g,r,role,place))
       truth[key]=COLORS[(pair[j^k]+2*k+n)%4]
 for key,sentence,role,names,status in (
  ('unknown-person',b'Leo gave a note to Jack. Who gave the note?','giver',(('Leo','giver'),('Jack','receiver')),'witnessed'),
  ('ambiguous-giver',b'Jack or Emma gave a note to Noah. Who gave the note?','giver',(('Jack','giver'),('Emma','giver'),('Noah','receiver')),'ambiguous'),
  ('conflicting-giver',b'Jack gave a note to Emma. Actually Noah gave it. Who gave the note?','giver',(('Jack','giver'),('Noah','giver'),('Emma','receiver')),'conflict')):
  events.append(rp.SourceEvent(key,0,sentence,'negative',0,role,tuple(rp.span(sentence,name,r)for name,r in names),status))
 req(len(events)==len({e.raw for e in events})==51,'fixed case inventory')
 return tuple(events),truth
def lesson_schedule(events,wave):
 train=[e for e in events if e.split=='train'];req(len(train)==32,'fixed event train inventory')
 off=(wave*7)%32;return tuple(train[(i+off)%32]for i in range(32))
def run(a,emit):
 req(all(sha(m.__file__)==h for m,h in(prior.PINS|orig.PINS).items()),'exact imported helper source guard')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 start=time.monotonic();req(available()>=4194304,'resource start')
 def guard():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and available()>=1572864,'bounded fresh owner')
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);writer=None
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  events,truth=panel_source();decl=rp.declaration(events);rows=[]
  for e in events:
   resp=truth.get(e.source_id);p=tuple(core.encode_text(e.prompt));out=tuple(core.encode_text(resp))if resp else()
   req(p and orig.ar.EOS not in p and (not resp or out==(COLOR_IDS[COLORS.index(resp)],)),'fixed actual BPE')
   rows.append(dict(key=e.source_id,prompt=e.prompt,prompt_ids=p,response=resp,response_ids=out,split=e.split,word=resp,source_role=e.requested_role,template=e.template))
  req(len({r['prompt_ids']for r in rows})==51,'distinct actual BPE sources')
  mapping={r['key']:r for r in rows};pin=nr.digest(core)
  emit(dict(stage='start',mode=a.mode,seed=a.seed,source=orig.ar.RUNTIME,torch=torch.__version__,owner=pin,cases=rows,source_declaration=decl,event_row_controller_sha=sha(ec.__file__),context_declaration=[dict(source_id=e.source_id,role=e.context.role,start=e.context.start,end=e.context.end,literal=e.context.literal)for e in events if type(e)is es.EventSource]))
  scope_binding='event_geometry' if a.mode=='assignment_swap' else a.mode;writer=ew.ScopedWriter(core,events,scope_binding);controller=ec.QueryController(core,writer,'stable_role',emit);query=ct.ContextTransport(controller,'off',emit)
  def panel(ls,tag,mode=a.mode,controller=query,max_tokens=2):
   return orig.panel(core,Flat,ls,ids,nr,observe,GenerationCase,score_raw,tag,mode,controller,emit,guard,max_tokens=max_tokens)
  initial=panel([r for r in rows if r['split']=='heldout'],'stock-initial','stock',None)
  anchor,body=orig.anchor(core,rows,decl,initial,nr,a.seed)
  emit(dict(stage='initial_anchor',sha256=anchor,body=body))
  req(nr.digest(core)==pin and not writer.rows and core.chemistry.tick==0,'pristine owner rollback')
  if a.mode=='assignment_swap':writer.scope.set_geometry_assignment('swapped','train')
  for wave in range(1,4):
   guard();schedule=[mapping[e.source_id]for e in lesson_schedule(events,wave)]
   req(len(schedule)==32 and all(r['split']=='train' for r in schedule),'train schedule')
   emit(dict(stage='wave_begin',wave=wave))
   orig.train_wave(core,Flat,schedule,Pair,wave,a.mode,writer,query,emit,nr,guard)
   req(core.chemistry.tick==320*wave,'native training clock')
  if a.mode=='assignment_swap':writer.scope.set_geometry_assignment('true','eval')
  post=panel([r for r in rows if r['split']!='negative'],'post-A')
  negative=panel([r for r in rows if r['split']=='negative'],'negative')
  def authority(r):return [e for e in r['scoped']if e['stage']=='scoped_selected_row' and e['authority']]
  for k,r in post.items():
   e=writer.events[k];rec=writer.receipts[(k,e.selected())];eligible=writer.scope.eligible_rows(writer.ro,writer.rows,rec)
   emit(dict(stage='authority_check',key=k,eligible=list(eligible),selected=[x['row']for x in authority(r)],apical=[x['row']for x in r['scoped']if x['stage']=='scoped_apical' and x['trace_status']=='unique']))
  req(all(not authority(r) and not any(e['stage']=='context_transport' and e['applied']for e in r['scoped'])for r in negative.values()),'false source/transport authority')
  # Context-only revocation must not mint a different source authority.
  selected=next(k for k in post if k.startswith('heldout-'))
  receipt=writer.context_receipts[selected];writer.registry.revoke(receipt.occurrence_id)
  revoked=panel([mapping[selected]],'context-revoked')
  req(not authority(revoked[selected]),'revoked location source authority')
  emit(dict(stage='terminal',status='COMPLETE',mode=a.mode,seed=a.seed,clock=int(core.chemistry.tick),source_rows=len(writer.rows),keys=len({r.receipt.key for r in writer.rows}),train_exact=sum(r['exact'] for r in post.values()if r['split']=='train'),heldout_exact=sum(r['exact'] for r in post.values()if r['split']=='heldout'),strict_A24=all(r['exact'] for r in post.values()),final_owner=nr.digest(core),B_started=False,release_permitted=False,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.monotonic()-start))
 finally:
  if writer is not None:writer.close()
  core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--seed',type=int,default=SEED);a=p.parse_args()
 a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),'unique output')
 written=0
 with a.out.open('x')as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(',',':'),ensure_ascii=True)+'\n';written+=len(l);req(written<=450*1024**2,'evidence bound');f.write(l);f.flush()
  try:run(a,emit)
  except sw.AdmissionAbstention as e:emit(dict(stage='terminal',status='NOT_ACCEPTED',reason=str(e),discarded_disposable_owner=True,release_permitted=False))
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=='__main__':main()
