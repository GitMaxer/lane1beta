"""Private source-clone adding read-only fixed window views after sole G13e ordered teacher."""
from __future__ import annotations
import argparse,hashlib,inspect,json,os,resource,sys,time,shutil
from pathlib import Path
from read_window_scope import FixedReadScope,POLICIES
from prior_ordered_reference import Reference
import run_g13e_native_v2 as donor
DONOR_SHA='bc6d493433e8fb51299d9b4f66b3d7e343176139a3bc5b2b8cc9e0f131f5567e'
def req(v,m):
 if not v:raise RuntimeError(m)
def source_clone(reference):
 path=Path(donor.__file__);req(hashlib.sha256(path.read_bytes()).hexdigest()==DONOR_SHA,'exact frozen G13e v2 source')
 s=inspect.getsource(donor.main)
 def replace(old,new):
  nonlocal s
  req(s.count(old)==1,'exact reviewed source seam: '+old[:100]);s=s.replace(old,new)
 # Preserve original source scope/teacher training order; only observed arm
 # restriction in private globals. Append diagnostic at original trained owner.
 replace("def emit(r):file.write(canonical(r)+'\\n');file.flush()","def emit(r):REFERENCE.observe(r);line=canonical(r)+'\\n';require(file.tell()+len(line.encode())<=850*1024**2,'bounded diagnostic raw receipt');file.write(line);file.flush()")
 replace("start=time.monotonic()\n def guard():", "start=time.monotonic();require(rn.ar.available()>=3145728 and shutil.disk_usage(a.out.parent).free>=2*1024**3,'bounded diagnostic owner/disk start')\n def guard():")
 replace("rn.ar.available()>=1572864,'bounded disposable native read owner'", "rn.ar.available()>=1572864 and shutil.disk_usage(a.out.parent).free>=1024**3,'bounded disposable native read owner/disk'")
 replace("def panel(arm,cohort,dedup):","def panel(arm,cohort,dedup,policy=None):\n    recovery=1 if policy is None else policy.recovery")
 old="ranks,receipts=stack.enter_context(observe(core,want,ids,1));gen=core.pure_neural_generate_response(r['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)"
 new="ranks,receipts=stack.enter_context(observe(core,want,ids,recovery));window_scope=stack.enter_context(FixedReadScope(core,policy).scope()) if policy is not None else None;gen=core.pure_neural_generate_response(r['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=recovery,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)"
 replace(old,new)
 replace("max_tokens=2,recovery=1,release=True);actual=score_raw","max_tokens=2,recovery=recovery,release=True);actual=score_raw")
 replace("actual.update(check)\n      require(nr.digest(core)==p0","actual.update(check);inside_read_W=nr.data_sha256(core.spiking_language_loop.w_projector);require(inside_read_W==ww,'actual free in-evaluation W unchanged before rollback');assert_source_authority(core.dendritic_plateau_readout,ledger,mem)\n      require(nr.digest(core)==p0")
 replace("z['qualified_route']=o is not None and z['ledger_route']['qualified']and bool(z['ledger_route'].get('typed_source_evidence'))and z['committed_first_read']is not None;emit(z);out[r['key']]=z","""z['qualified_route']=o is not None and z['ledger_route']['qualified']and bool(z['ledger_route'].get('typed_source_evidence'))and z['committed_first_read']is not None
      if policy is not None:
       require(window_scope is not None and len(window_scope.rows)==len(receipts) and all(t['physical_ticks']==sum(w['actual_ticks']for w in rr['windows']) and t['decoder_frames']==rr['frame_ticks']for t,rr in zip(window_scope.rows,receipts)),'actual fixed window allocator/physical/decoder frame receipt join')
       z['window_policy']=policy.name;z['window_cap']=policy.cap;z['actual_window_policy']=window_scope.rows;z['inside_read_W']=inside_read_W
      emit(z);out[r['key']]=z""")
 # Replace single original endpoint expression with same native trained
 # natural baseline, exact observed historical checkpoint, then read-only
 # current-owner fixed policy panels. Do not reproduce reverse/stock teachers.
 old="require(count==48,'complete prereg native teacher schedule');post=nr.digest(core);postW=nr.data_sha256(core.spiking_language_loop.w_projector);posttick=int(core.chemistry.tick);natural=panel(arm+'_natural',first,'source_qualified');alt=panel(arm+'_reverse_view',base,'order_sham')if arm!='stock'else panel(arm+'_stock_view',first,'stock');require(nr.digest(core)==post and nr.data_sha256(core.spiking_language_loop.w_projector)==postW and core.chemistry.tick==posttick,'exact trained owner read-only evaluation');results[arm]=dict(status='COMPLETE',lessons=count,train_ticks=posttick-tick,owner=post,W=postW,natural_exact=sum(r['exact']for r in natural.values()),alternate_exact=sum(r['exact']for r in alt.values()),natural_expression=expression_summary(baseline,natural),alternate_expression=expression_summary(baseline,alt));emit(dict(stage='arm_terminal',arm=arm,**results[arm]))"
 new="""require(count==48 and arm=='ordered','complete exact sole prereg native ordered teacher schedule')
     post=nr.digest(core);postW=nr.data_sha256(core.spiking_language_loop.w_projector);posttick=int(core.chemistry.tick)
     rng_before=nr.data_sha256(core.export_runtime_state(reuse_tensors=True,versions={})['rng'])
     natural=panel(arm+'_natural',first,'source_qualified')
     require(nr.digest(core)==post and nr.data_sha256(core.spiking_language_loop.w_projector)==postW and core.chemistry.tick==posttick,'exact current trained owner unchanged natural baseline')
     parity=REFERENCE.result(postW,posttick,post);emit(dict(stage='read_window_checkpoint',**parity,actual_owner_rng=rng_before,source_fingerprint=mem,live_current_snapshot_only=True))
     if not parity['all_observed_receipts_exact']:
      results[arm]=dict(status='ABSTAIN_OBSERVED_DONOR_PARITY',lessons=count,owner=post,W=postW,tick=posttick);emit(dict(stage='arm_terminal',arm=arm,**results[arm]));continue
     require(len(natural)==24 and ALL_SOURCES(natural,first),'exact same fixed 24 source evaluation panel')
     window_results={}
     for policy in POLICIES:
      guard();require(nr.digest(core)==post and nr.data_sha256(core.spiking_language_loop.w_projector)==postW and core.chemistry.tick==posttick and nr.data_sha256(core.export_runtime_state(reuse_tensors=True,versions={})['rng'])==rng_before,'exact current trained raw owner/W/clock/RNG before fixed read')
      measured=panel(policy.name,first,'source_qualified',policy)
      require(nr.digest(core)==post and nr.data_sha256(core.spiking_language_loop.w_projector)==postW and core.chemistry.tick==posttick and nr.data_sha256(core.export_runtime_state(reuse_tensors=True,versions={})['rng'])==rng_before and ALL_SOURCES(measured,first),'exact same trained raw owner/W/clock/RNG and full source inventory after fixed read')
      window_results[policy.name]=VIEW_SUMMARY(natural,measured,policy)
      emit(dict(stage='read_window_arm_terminal',policy=policy.name,owner=post,W=postW,tick=posttick,source_fingerprint=mem,rng=rng_before,**window_results[policy.name]))
     results[arm]=dict(status='READ_WINDOW_DIAGNOSTIC_COMPLETE',lessons=count,train_ticks=posttick-tick,owner=post,W=postW,natural_exact=sum(r['exact']for r in natural.values()),window_results=window_results,independent_efficacy=False,release_permitted=False);emit(dict(stage='arm_terminal',arm=arm,**results[arm]))"""
 replace(old,new)
 replace("terminal('COMPLETE_CHRONOLOGICAL_SPIKING_ABLATION',owner=common_owner,W=w,tick=tick,source_fingerprint=mem,summary=results)","terminal('READ_WINDOW_DIAGNOSTIC_COMPLETE' if results.get('ordered',{}).get('status')=='READ_WINDOW_DIAGNOSTIC_COMPLETE' else 'ABSTAIN_READ_WINDOW_PRECONDITION',owner=common_owner,W=w,tick=tick,source_fingerprint=mem,summary=results)")
 ns=dict(vars(donor),TEACHER_ARMS=('ordered',),REFERENCE=reference,FixedReadScope=FixedReadScope,POLICIES=POLICIES,ALL_SOURCES=all_sources,VIEW_SUMMARY=view_summary,shutil=shutil)
 exec(compile(s,str(path),'exec'),ns)
 return ns['main']
def all_sources(measured,first):return set(measured)=={r['source_id']for r in first} and len(measured)==24
def source_prep_signature(r):
 # Do not treat event availability as source proof. Compare actual ordered
 # scoped source row and raw prep inputs/physical prep bytes, not learned target.
 events=[{k:v for k,v in z.items()if k!='caller'}for z in r['events']if z['stage']=='physical'and z['prep']]
 selected=[z for z in r['chronology']if z['stage'] in ('chronology_clause_cleanup','chronology_selected','chronology_canonical','chronology_prepared','chronology_actual_prep_step')];selected += [z for z in r['chronology']if z['stage']=='chronology_decoder'][:1]
 return donor.sha(donor.canonical(dict(events=events,selected=selected,prep_options=r['prep_options'],filter=r['filter'])).encode())
def view_summary(natural,measured,policy):
 req(set(natural)==set(measured),'complete identical source panel')
 by={}
 for k,r in measured.items():
  rr=r['receipts'][0];w=r['actual_window_policy'][0];b=natural[k]
  by[k]=dict(exact=r['exact'],first_eventful=rr['eventful'],first_winner=r['ranks'][0].get('winner'),first_expected=r['expected'][0],natural_eos=r['actual']['learned_eos'],first_immediate_eos=r['actual']['immediate_eos'],physical_ticks=r['actual']['physical_ticks'],first_read_ticks=w['physical_ticks'],first_budget_filled=w['budget_filled'],first_window_count=w['actual_windows'],source_route_proof=r['read_route_proof']['qualified'],prep_source_exact=source_prep_signature(b)==source_prep_signature(r))
 return dict(cap=policy.cap,n=24,exact=sum(z['exact']for z in by.values()),first_eventful=sum(z['first_eventful']for z in by.values()),natural_eos=sum(z['natural_eos']for z in by.values()),first_immediate_eos=sum(z['first_immediate_eos']for z in by.values()),budget_filled=sum(z['first_budget_filled']for z in by.values()),source_route_proof=sum(z['source_route_proof']for z in by.values()),prep_source_exact=sum(z['prep_source_exact']for z in by.values()),case_results=by)
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--prior',required=True,type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
 reference=Reference(a.prior);fn=source_clone(reference)
 if a.check:print('exact donor private source clone compiled, one ordered teacher arm, no native owner created');return
 sys.argv=[sys.argv[0],'--repo',str(a.repo),'--assets',str(a.assets),'--out',str(a.out)]
 req(not a.out.exists(),'fresh exclusive raw output')
 try:fn()
 except BaseException as e:
  # Source/physical/rollback failures are preserved as terminal no-go;
  # never reopen a prior owner or retry.
  seen=False
  if a.out.exists():
   for l in a.out.open():
    try:seen=json.loads(l).get('stage')=='terminal'
    except json.JSONDecodeError:break
  if not seen:
   with a.out.open('a')as f:f.write(json.dumps(dict(stage='terminal',status='FAIL_READ_WINDOW_DIAGNOSTIC',error_type=type(e).__name__,reason=str(e),release_permitted=False,discarded_disposable_owner=True),sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
  raise
if __name__=='__main__':main()
