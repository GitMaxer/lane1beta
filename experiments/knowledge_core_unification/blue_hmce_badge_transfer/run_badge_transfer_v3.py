"""Independent hidden component acquisition then source-only native role transfer."""
from __future__ import annotations
import argparse,contextlib,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import run_native as rn
from source_panel import Source
import compact_v7 as cv
import crossed_v7 as cross
import run_v7_native as rel
SEED=3501;EOS=50256

def require(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def native_ids(core,prompt,response):
 ids=tuple(core.encode_text(prompt));out=tuple(core.encode_text(response))if response is not None else()
 require(ids and EOS not in ids and (response is None or len(out)==1 and core.decode_tokens(list(out)).strip()==response),'native exact single BPE hidden label');return ids,out

def direct_rows(core):
 rows=[]
 for ref,response in sorted(cv.BADGES.items()):
  name=cross.NAMES[int(ref[1:])];anchor=f'{name} ref {ref}'
  for split,prompt in [('train',f'Reference {anchor}. Report the badge color.'),('train',f'Record {anchor}. Give the badge color.'),('heldout',f'Identify badge color for {anchor}.'),('heldout',f'For {anchor}, state the badge color.')]:
   require(response not in prompt,'arbitrary hidden badge absent from source');ids,out=native_ids(core,prompt,response);rawsha=sha(prompt.encode())
   rows.append(dict(key='badge-direct-named-'+rawsha[:24],ref=ref,display_anchor=name,prompt=prompt,prompt_ids=ids,response=response,response_ids=out,phase='B',split=split,raw_sha=rawsha,teacher_provenance='arbitrary_supervisor_only'))
 require(len(rows)==32 and len({r['prompt_ids']for r in rows})==32,'exact direct inventory');return rows

def criteria(rows,base,after):
 known={};detail={}
 for ref in sorted({r['ref']for r in rows}):
  rr=[r for r in rows if r['ref']==ref and r['split']=='heldout'];require(len(rr)==2,'two independent direct held sources');z=[after[r['key']]for r in rr];pristine=[base[r['key']]for r in rr]
  passed=all(v['exact']is True and not v['actual']['eventless_decisions']and v['actual']['learned_eos']for v in z)and all(v['exact']is False and v['ranks'][0]['eventful'] for v in pristine)
  receipt=sha(json.dumps([dict(raw_sha=r['raw_sha'],native_receipt=v['actual']['observed_receipt_sha256'],owner=v['owner_after'],actual=v['actual']['decision_ids'])for r,v in zip(rr,z)],sort_keys=True).encode())
  if passed:known[ref]=(rr[0]['response'],receipt)
  detail[ref]=dict(passed=passed,held=[dict(source=r['key'],exact=v['exact'],pristine_exact=b['exact'],eventful=v['ranks'][0]['eventful'],decision_ids=v['actual']['decision_ids'],receipt_sha=v['actual']['observed_receipt_sha256'])for r,v,b in zip(rr,z,pristine)],qualified_component_receipt=receipt if passed else None)
 return known,detail

class SourceScopeOnly:
 """No native bank/read routing authority: source provenance guard only."""
 def __init__(self):self.current=None;self.active=False
 def row_digest(self):return 'NO_GATE_NATIVE_STOCK_BANK'
 @contextlib.contextmanager
 def scope(self):
  require(not self.active and self.current is None,'local source scope');self.active=True
  try:yield self;require(self.current is None,'source closure')
  finally:self.active=False;self.current=None
 def source_event(self,row):
  require(self.active,'source scope active')
  if row['stage']=='hmce_begin':require(self.current is None,'one source');self.current=row['source']
  else:require(self.current==row['source'],'same source closure');self.current=None

def relation_rows(core,qualified,all_labels=False):
 ss=cv.compact_inventory('badge');tr=[s for s in ss if s.split in ('fit','cal')];wr=[Source(s.source_id,s.revision,s.raw,'train'if s in tr else'heldout','B',s.template)for s in ss];m={s.source_id:s for s in ss};d=cv.DirectionV7(enabled=True,seed=SEED);cert=d.enroll(tr);require(cert['qualified'],'independent source geometry qualification')
 rows=[]
 for s in wr:
  orig=m[s.source_id];unknown=orig.category=='unknown_ref_geometry';t=cross.teacher(s.raw,qualified_badges=qualified,unknown_ref=unknown)
  # Only evaluation/training row construction can use arbitrary supervisor labels.
  response=t.response
  if all_labels and not unknown:response=cv.BADGES[t.queried_ref]
  require(response is None or response not in s.prompt,'hidden relation label absent from literal input')
  ids,out=native_ids(core,s.prompt,response);rows.append(dict(key=s.source_id,prompt=s.prompt,prompt_ids=ids,response=response,response_ids=out,category=orig.category,split=s.split,phase='B',source_split=orig.split,template=s.template,raw_sha=s.digest,qualified_prior=t.response is not None,teacher_provenance=t.__dict__))
 return wr,rows,d,cert

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--stage3',action='store_true');a=p.parse_args()
 parent=Path(__file__).resolve().parent.parent;pins=json.loads(Path(__file__).with_name('SOURCE_PINS.json').read_text());require(all(sha((parent/k).read_bytes())==v for k,v in pins.items()),'frozen exact source/native seams')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():require(time.monotonic()-start<5400 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);ds=direct_rows(core);train=[r for r in ds if r['split']=='train'];held=[r for r in ds if r['split']=='heldout'];require(len(train)==len(held)==16,'direct learning exact inventory')
  with a.out.open('x')as file:
   def emit(r):file.write(json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,cases=ds,pins=pins,owner=nr.digest(core),W=nr.data_sha256(core.spiking_language_loop.w_projector),mode_stage3=a.stage3,direct_source_design="named_and_explicit_ref_no_relation_no_badge_value"))
   base=rn.panel(core,held,ids,nr,observe,GenerationCase,score_raw,'direct-pristine','stock',None,[],emit,guard,scope_enabled=False)
   known={};after=None;wave=0
   for block in (1,2,3):
    for _ in range(3):
     wave+=1;schedule=[train[(i*5+wave*3+7*j)%16]for j in range(2)for i in range(16)];obs=rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
     with rn.a2917.observe_training(core,Flat,'stock',schedule,wave,emit,nr,guard):t=rn.ar.train(core,Pair,schedule,wave,obs,emit,guard)
     require(t['physical_ticks']==320,'actual direct native train dose')
    after=rn.panel(core,held,ids,nr,observe,GenerationCase,score_raw,f'direct-block-{block}','stock',None,[],emit,guard,scope_enabled=False);known,detail=criteria(ds,base,after);emit(dict(stage='direct_gate',block=block,lessons=96*block,tick=int(core.chemistry.tick),qualified_refs=sorted(known),detail=detail,owner=nr.digest(core),W=nr.data_sha256(core.spiking_language_loop.w_projector)))
    if len(known)>=4:break
   # Preflight every exact relational BPE inventory before freezing the common acquired owner.
   def field_hashes():return {str(k):nr.data_sha256(v)for k,v in core.export_runtime_state(reuse_tensors=True,versions={}).items()}
   before_owner=nr.digest(core);before_fields=field_hashes();before_W=nr.data_sha256(core.spiking_language_loop.w_projector);before_tick=int(core.chemistry.tick)
   relation_rows(core,known);relation_rows(core,known,True)
   pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);after_fields=field_hashes();require(w==before_W and tick==before_tick,'BPE preflight must not alter actual learned W/clock')
   emit(dict(stage='relation_bpe_preflight',owner_before=before_owner,owner_after=pin,W=w,tick=tick,changed_runtime_fields=[dict(field=k,before=before_fields.get(k),after=after_fields.get(k))for k in sorted(set(before_fields)|set(after_fields))if before_fields.get(k)!=after_fields.get(k)]))
   # Explicit actual held direct replay after inventory preflight. Compare all
   # previous qualified and failed direct physical/score decisions, no new training.
   recheck=rn.panel(core,held,ids,nr,observe,GenerationCase,score_raw,'direct-after-relation-BPE-preflight','stock',None,[],emit,guard,scope_enabled=False)
   for r in held:
    x,y=after[r['key']],recheck[r['key']]
    require(x['actual']==y['actual']and x['ranks']==y['ranks']and x['receipts']==y['receipts']and x['events']==y['events']and x['exact']==y['exact'],'actual direct full output/read/score/physical parity after source preflight')
   verified_known,verified_detail=criteria(ds,base,recheck);require({k:v[0]for k,v in verified_known.items()}=={k:v[0]for k,v in known.items()},'same genuinely acquired direct qualification after preflight');known=verified_known
   emit(dict(stage='direct_gate_reverified_after_preflight',qualified_refs=sorted(known),detail=verified_detail,owner=pin,W=w,tick=tick,actual_direct_parity=len(held)))
   wr,rr,d,cert=relation_rows(core,known);all_wr,all_rr,all_d,all_cert=relation_rows(core,known,True);require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,'all exact relation BPE inventories frozen before comparative reads')
   hr=[r for r in rr if r['split']=='heldout'];emit(dict(stage='zero_relation_inventory',cases=rr,source_gate=cert,qualified_refs=sorted(known),qualified_held=sum(r['qualified_prior']for r in hr),owner=pin,W=w,tick=tick))
   for name,transport in [('stock',None),('geometry','adaptive'),('sham','sham')]:
    log=lambda r:emit(dict(r,arm=name,phase='zero_relation'));out=rel.panel(core,hr,ids,nr,observe,GenerationCase,score_raw,'zero-relation',SourceScopeOnly(),wr,d,transport,log,guard);require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,'exact acquired direct state retained during evaluation');log(dict(stage='arm_terminal',summary=rel.summarise(out),qualified_prior=sum(r['qualified_prior']for r in hr),owner=pin,W=w,tick=tick))
   if a.stage3 and known:
    snap=core.export_runtime_state();tr=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state();wr,rr,d,cert=all_wr,all_rr,all_d,all_cert;rtrain=[r for r in rr if r['split']=='train'];rheld=[r for r in rr if r['split']=='heldout'];emit(dict(stage='relation_train_inventory',cases=rr,qualified_prior_refs=sorted(known),source_gate=cert))
    def restore():
     core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(tr);random.setstate(py);np.random.set_state(npr);require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,'same acquired owner restore')
    for name,transport in [('stock',None),('geometry','adaptive'),('sham','sham')]:
     restore();log=lambda r:emit(dict(r,arm=name,phase='relation_train'));g=SourceScopeOnly()
     for wave2 in (1,2):
      schedule=[rtrain[(i*13+7*wave2)%48]for i in range(48)];obs=rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
      with g.scope(),rel.scope(core,wr,g,d,transport,log,True),rn.a2917.observe_training(core,Flat,'stock',schedule,wave+wave2,log,nr,guard):t=rn.ar.train(core,Pair,schedule,wave+wave2,obs,log,guard)
      require(t['physical_ticks']==480,'actual relation dose')
     out=rel.panel(core,rheld,ids,nr,observe,GenerationCase,score_raw,'relation-post',g,wr,d,transport,log,guard);ret=rn.panel(core,held,ids,nr,observe,GenerationCase,score_raw,'direct-retention','stock',None,[],log,guard,scope_enabled=False);retknown,ret_detail=criteria(ds,base,ret);log(dict(stage='arm_terminal',summary=rel.summarise(out),retained_prior_refs=sorted(set(known)&set(retknown)),prior_ref_detail=ret_detail,owner=nr.digest(core),clock=int(core.chemistry.tick)));restore();log(dict(stage='arm_restored',owner=pin,W=w,tick=tick))
   emit(dict(stage='terminal',status='COMPLETE',qualified_old_refs=sorted(known),stage3_executed=bool(a.stage3 and known),owner=pin,wall=time.monotonic()-start,release_permitted=False))
 finally:core.close()
if __name__=='__main__':main()
