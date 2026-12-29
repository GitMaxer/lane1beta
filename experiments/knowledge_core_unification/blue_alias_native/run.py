"""Native alias transfer via independent immutable ground observations."""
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
SEED=3013
NAMES=('Jack','Emma','Noah','Lucy')
NAME_IDS=(3619,18966,18394,22162)
MODES=('literal','canonical','canonical_context')
ALIASES=('John','Zoe','Paul','Rose')
from alias_ledger import Ledger,Ground
import alias_writer as aw
import alias_controller as ac
import alias_transport as at
def ground_ledger():
 records=[]
 for i,(primary,alias) in enumerate(zip(NAMES,ALIASES)):
  for name in (primary,alias):
   for j in (0,1):records.append(Ground(name,'id-'+str(i),'independent-'+str(j),name+'-'+str(j)))
 for k in (0,1):
  for j in (0,1):records.append(Ground('Ash','id-'+str(k),'independent-'+str(j),'Ash-'+str(k)+'-'+str(j)))
 ledger=Ledger(records);req(all(ledger.reference('id-'+str(i))==n for i,n in enumerate(NAMES)),'predeclared lexicographic reference')
 req(ledger.resolve('Ash')is None and ledger.resolve('Leo')is None,'ambiguous and unknown alias refused')
 return ledger

def req(v,m):
 if not v:raise RuntimeError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def panel_source():
 events=[];truth={}
 for split,pairs,templates in [('train',((0,1),(2,3)),(0,1)),('heldout',((0,2),(1,3)),(2,))]:
  for i,pair in enumerate(pairs):
   for j in (0,1):
    g,r=(NAMES[n]for n in (pair if j==0 else pair[::-1]))
    for k,role in enumerate(rp.ROLES):
     for t in templates:
      key=f'{split}-{i}-{j}-{role}-{t}'
      events.append(rp.source_event(key,split,t,g,r,role))
      truth[key]=NAMES[pair[j^k]]
 for key,sentence,role,names,status in (
  ('unknown-person',b'Leo gave a note to Jack. Who gave the note?','giver',(('Leo','giver'),('Jack','receiver')),'witnessed'),
  ('ambiguous-giver',b'Jack or Emma gave a note to Noah. Who gave the note?','giver',(('Jack','giver'),('Emma','giver'),('Noah','receiver')),'ambiguous'),
  ('conflicting-giver',b'Jack gave a note to Emma. Actually Noah gave it. Who gave the note?','giver',(('Jack','giver'),('Noah','giver'),('Emma','receiver')),'conflict')):
  events.append(rp.SourceEvent(key,0,sentence,'negative',0,role,tuple(rp.span(sentence,name,r)for name,r in names),status))
 req(len(events)==len({e.raw for e in events})==27,'fixed case inventory')
 return tuple(events),truth
def all_sources():
 a,truth=panel_source();alias=[]
 for e in a:
  if e.split!='heldout':continue
  by={o.role:o.literal for o in e.occurrences}
  ai={r:ALIASES[NAMES.index(n)]for r,n in by.items()}
  for family in ('selected','partner','both'):
   g,r=[(ai[role] if family=='both' or (family=='selected')==(role==e.requested_role)else by[role])for role in rp.ROLES]
   k='alias-'+family+'-'+e.source_id
   alias.append(rp.source_event(k,'heldout',2,g,r,e.requested_role));truth[k]=truth[e.source_id]
 raw=b'Ash gave a note to Jack. Who gave the note?'
 negative=rp.SourceEvent('ambiguous-alias',0,raw,'negative',0,'giver',(rp.span(raw,'Ash','giver'),rp.span(raw,'Jack','receiver')))
 events=a+tuple(alias)+(negative,);req(len(events)==52 and len({e.raw for e in events})==52,'distinct source inventory')
 return a,events,truth
def run(a,emit):
 req(all(sha(m.__file__)==h for m,h in(prior.PINS|orig.PINS).items()),'exact imported helper source guard')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 start=time.monotonic();req(available()>=4194304,'resource start')
 def guard():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and available()>=1572864,'bounded fresh owner')
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);writer=None
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  ae,events,truth=all_sources();ledger=ground_ledger();decl=rp.declaration(events);rows=[]
  for e in events:
   resp=truth.get(e.source_id);p=tuple(core.encode_text(e.prompt));out=tuple(core.encode_text(resp))if resp else()
   req(p and orig.ar.EOS not in p and (not resp or out==(NAME_IDS[NAMES.index(resp)],)),'fixed actual BPE')
   rows.append(dict(key=e.source_id,prompt=e.prompt,prompt_ids=p,response=resp,response_ids=out,split=e.split,word=resp,source_role=e.requested_role,template=e.template))
  req(len({r['prompt_ids']for r in rows})==52,'distinct actual BPE sources')
  mapping={r['key']:r for r in rows};pin=nr.digest(core)
  emit(dict(stage='start',mode=a.mode,seed=SEED,source=orig.ar.RUNTIME,torch=torch.__version__,owner=pin,cases=rows,source_declaration=decl,transport_sha=sha(ct.__file__ if a.mode=='literal' else at.__file__),ground_records=[vars(g)for g in ledger.records]))
  if a.mode=='literal':
   writer=sw.ScopedWriter(core,events);controller=sq.QueryController(core,writer,'stable_role',emit);query=ct.ContextTransport(controller,'off',emit)
  else:
   writer=aw.ScopedWriter(core,events,ledger);controller=ac.QueryController(core,writer,'stable_role',emit);query=at.ContextTransport(controller,'context'if a.mode=='canonical_context'else'off',emit)
  def panel(ls,tag,mode=a.mode,controller=query,max_tokens=2):
   return orig.panel(core,Flat,ls,ids,nr,observe,GenerationCase,score_raw,tag,mode,controller,emit,guard,max_tokens=max_tokens)
  initial=panel([r for r in rows if r['split']=='heldout' and not r['key'].startswith('alias-') or r['key'].startswith('alias-both-')],'stock-initial','stock',None)
  anchor,body=orig.anchor(core,rows,decl,initial,nr,SEED)
  emit(dict(stage='initial_anchor',sha256=anchor,body=body))
  req(nr.digest(core)==pin and not writer.rows and core.chemistry.tick==0,'pristine owner rollback')
  for wave in range(1,4):
   guard();schedule=[mapping[e.source_id]for e in rp.schedule(ae,wave)]
   req(len(schedule)==32 and all(r['split']=='train' for r in schedule),'train schedule')
   emit(dict(stage='wave_begin',wave=wave))
   orig.train_wave(core,Flat,schedule,Pair,wave,a.mode,writer,query,emit,nr,guard)
   req(core.chemistry.tick==320*wave,'native training clock')
  post=panel([r for r in rows if r['split']!='negative' and not r['key'].startswith('alias-')],'post-A')
  if not all(r['exact'] for r in post.values()):
   emit(dict(stage='terminal',status='A_NOT_QUALIFIED',exacts=sum(r['exact']for r in post.values()),mode=a.mode,clock=int(core.chemistry.tick),release_permitted=False));return
  known=panel([r for r in rows if r['key'].startswith('alias-')],'alias')
  negative=panel([r for r in rows if r['split']=='negative'],'negative')
  def authority(r):return [e for e in r['scoped']if e['stage']=='scoped_selected_row' and e['authority']]
  for k,r in known.items():
   e=writer.events[k];rec=writer.receipts[(k,e.selected())];eligible=writer.scope.eligible_rows(writer.ro,writer.rows,rec)
   emit(dict(stage='authority_check',key=k,raw_key=rec.key,canonical_key=ledger.key(rec),eligible=list(eligible),selected=[x['row']for x in authority(r)],apical=[x['row']for x in r['scoped']if x['stage']=='scoped_apical' and x['trace_status']=='unique']))
  req(all(not authority(r) and not any(e['stage']=='context_transport' and e['applied']for e in r['scoped'])for r in negative.values()),'false source/transport authority')
  selected=next(k for k in known if k.startswith('alias-selected-'))
  event=writer.events[selected];rec=writer.receipts[(selected,event.selected())];writer.registry.revoke(rec.occurrence_id)
  revoked=panel([mapping[selected]],'selected-revoked')
  req(not authority(revoked[selected]),'revoked literal source cannot resolve canonical row')
  partner=next(k for k in known if k.startswith('alias-both-'))
  event=writer.events[partner];other=next(o for o in event.occurrences if o!=event.selected());rec=writer.receipts[(partner,other)];writer.registry.revoke(rec.occurrence_id)
  revoked_partner=panel([mapping[partner]],'partner-revoked')
  req(not any(e['stage']=='context_transport' and e['applied']for e in revoked_partner[partner]['scoped']),'revoked partner cannot transport')
  emit(dict(stage='terminal',status='COMPLETE',mode=a.mode,seed=SEED,clock=int(core.chemistry.tick),source_rows=len(writer.rows),keys=len({r.receipt.key for r in writer.rows}),A_exact=sum(r['exact']for r in post.values()),alias_exact=sum(r['exact']for r in known.values()),alias_authority=sum(bool(authority(r))for r in known.values()),final_owner=nr.digest(core),release_permitted=False,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.monotonic()-start))

 finally:
  if writer is not None:writer.close()
  core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=MODES,required=True);a=p.parse_args()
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
