"""Actual G11 property transport, hidden A↔B, independent pure literal grammar."""
from __future__ import annotations
import argparse,collections,hashlib,inspect,json,random,resource,shutil,time
from pathlib import Path
import numpy as np
import run_g11 as g11
import source_property as sp
import panel_property as pp
DONOR_SHA='29eed5c1659c0572453ef296c9c5a8461aaeef40d037b2e1b0729029f7247bde'
EOS=50256
def req(v,m):
 if not v:raise RuntimeError(m)
def verify_donor():
 req(hashlib.sha256(Path(g11.__file__).read_bytes()).hexdigest()==DONOR_SHA,'exact G11 donor source')
 g11.verify_pins()
def fresh_panel():
 # Reuse actual full-vocab native panel. Add read-only W/RNG checks before
 # rollback, preserve all original source/score/clock receipt fields.
 raw=inspect.getsource(g11.panel)
 old='raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-tick,max_tokens=2,expected_vocab_count=50257);raw.update(check)'
 new=old+";inside_W=nr.data_sha256(core.spiking_language_loop.w_projector);req(inside_W==w,'actual in-evaluation W unchanged')"
 req(raw.count(old)==1,'exact G11 panel seam');raw=raw.replace(old,new)
 old='row=dict(stage="panel",tag=tag,mode=mode,key=x["key"],split=x["split"],expected=want,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,geometry=geo,owner_after=pin,W_after=w,sidecar_after=side)'
 new=old+";row['inside_read_W']=inside_W"
 req(raw.count(old)==1,'exact G11 panel receipt seam');raw=raw.replace(old,new)
 old='side=gate.row_digest()\n with nr.ExternalEvaluationBackupCache()as cache:'
 new="side=gate.row_digest();rng=nr.data_sha256(core.export_runtime_state(reuse_tensors=True,versions={})['rng'])\n with nr.ExternalEvaluationBackupCache()as cache:"
 req(raw.count(old)==1,'exact G11 current RNG checkpoint seam');raw=raw.replace(old,new)
 old='emit(row);out[x["key"]]=row'
 new="req(nr.data_sha256(core.export_runtime_state(reuse_tensors=True,versions={})['rng'])==rng,'exact current RNG rollback');row['rng_after']=rng;emit(row);out[x['key']]=row"
 req(raw.count(old)==1,'exact G11 current RNG receipt seam');raw=raw.replace(old,new)
 ns=dict(vars(g11));exec(compile(raw,str(Path(g11.__file__)),'exec'),ns);return ns['panel']
def frozen_validate(rows):
 req(len(rows)==32 and len({tuple(r['prompt_ids'])for r in rows})==32,'distinct fixed native source BPE')
 for r in rows:
  ids=pp.SYMBOL_IDS if r['dimension']=='A'else pp.VALUE_IDS
  labels=sp.SYMBOLS if r['dimension']=='A'else sp.VALUES
  req(not(set(r['prompt_ids'])&set(ids))and list(r['response_ids'])==[ids[labels.index(r['response'])]],'entire opposite roster absent prompt BPE, exact singleton answer')
def stats(rows,pre,post):
 def prior_wrong(k):
  q=pre[k];return bool(q['ranks']and q['ranks'][0]['eventful']and q['ranks'][0].get('winner')!=q['expected'][0] and not q['exact'])
 def acquired(k):return prior_wrong(k) and post[k]['exact']
 def first_ok(k):return bool(post[k]['ranks']and post[k]['ranks'][0]['eventful']and post[k]['ranks'][0].get('winner')==post[k]['expected'][0])
 def brief(rs):
  ks=[r['key']for r in rs]
  return dict(n=len(ks),pre_exact=sum(pre[k]['exact']for k in ks),prior_eventful_wrong=sum(prior_wrong(k)for k in ks),post_first_correct=sum(first_ok(k)for k in ks),post_eventful=sum(bool(post[k]['ranks']and post[k]['ranks'][0]['eventful'])for k in ks),post_exact=sum(post[k]['exact']for k in ks),post_immediate_eos=sum(bool(post[k]['actual']['immediate_eos'])for k in ks),post_eos_after_correct_content=sum(first_ok(k)and post[k]['actual']['learned_eos']and not post[k]['actual']['immediate_eos']for k in ks),strict_acquired=sum(acquired(k)for k in ks))
 by={};links={};crossed={}
 for direction in ('A_to_B','B_to_A'):
  a=[r for r in rows if r['direction']==direction and r['split']=='train'];b=[r for r in rows if r['direction']==direction and r['split']=='heldout']
  req(len(a)==len(b)==8,'exact arm direction strata')
  by[direction]=dict(train=brief(a),heldout=brief(b),train_all8_acquired=all(acquired(r['key'])for r in a),all16_acquired=all(acquired(r['key'])for r in a+b))
  values=sp.VALUES if direction=='A_to_B'else sp.SYMBOLS
  for v in values:
   rs=[r for r in rows if r['direction']==direction and r['value']==v];req(len(rs)==4 and len({r['response']for r in rs})==2,'same visible property opposite role hidden alternatives')
   crossed[direction+'/'+v]=dict(targets={r['role']:r['response']for r in rs},all_four_exact=all(post[r['key']]['exact']for r in rs),all_four_acquired=all(acquired(r['key'])for r in rs),keys=[r['key']for r in rs])
 for link in sorted({r['link']for r in rows}):
  rs=[r for r in rows if r['link']==link];req(len(rs)==4,'bidirectional link train and crossed held')
  links[link]=dict(keys=[r['key']for r in rs],all_four_exact=all(post[r['key']]['exact']for r in rs),all_four_acquired=all(acquired(r['key'])for r in rs))
 return dict(by_direction=by,links=links,cross_role=crossed,acquired_joint_train=all(x['train_all8_acquired']for x in by.values()),strict_all32_acquired=all(x['all16_acquired']for x in by.values()),qualified_held_acquisition=dict((k,v['heldout']['strict_acquired'] if v['train_all8_acquired']else None)for k,v in by.items()),complete_bidirectional_acquired_links=sum(v['all_four_acquired']for v in links.values()),acquired_cross_role_sets=sum(v['all_four_acquired']for v in crossed.values()))
def dose_compat(candidate,control):
 # A compatibility gate, NOT exactly matched projector path.
 # Same counts/ticks and 5% total + per-ONSET/STOP actual represented norm.
 d={k:dict(candidate=candidate[k],control=control[k],relative_difference=abs(candidate[k]-control[k])/max(candidate[k],control[k])if max(candidate[k],control[k])>0 else None)for k in ('total','ONSET','STOP')}
 same=all(x['relative_difference']is not None and x['relative_difference']<=.05 for x in d.values()) and candidate['scored']==control['scored'] and candidate['ticks']==control['ticks']
 return dict(compatible=same,actual_norm_paths=d,same_actual_scored_count=candidate['scored']==control['scored'],same_actual_teacher_ticks=candidate['ticks']==control['ticks'],exact_path_equal=False,tolerance=.05)
def run(a,emit):
 verify_donor();req(a.seed==pp.SEED,'fixed fresh seed')
 S,rows0=pp.inventory()
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=g11.rn.ar.source(a.repo.resolve(),a.assets.resolve())
 sp.install(g11);panel=fresh_panel()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 start=time.monotonic();req(g11.rn.ar.available()>=5033165 and shutil.disk_usage(a.out.parent).free>=2*1024**3,'G11 bounded owner memory/disk start')
 def guard():req(time.monotonic()-start<3600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and g11.rn.ar.available()>=1572864 and shutil.disk_usage(a.out.parent).free>=1024**3,'G11 native guard')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  rows=g11.rn.ar.freeze(core,rows0);frozen_validate(rows)
  witnesses=[]
  for s,r in zip(S,rows):
   actual,w=sp.source_bpe(core,s);req(tuple(r['prompt_ids'])==actual,'actual source BPE equals frozen teacher input');witnesses.append(dict(source=s.source_id,prompt_ids=actual,source_witness=w))
  owner=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);snap=core.export_runtime_state();sph=nr.data_sha256(snap);tick=int(core.chemistry.tick)
  state=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
  req(len(core.dendritic_plateau_readout.w_ca3_attractors)==0 and tick==0 and getattr(core,'ca3_contrast_memory',None)is None,'fresh native owner')
  def restore():
   core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(state);random.setstate(py);np.random.set_state(npr)
   req(nr.digest(core)==owner and nr.data_sha256(snap)==sph and nr.data_sha256(core.spiking_language_loop.w_projector)==W and core.chemistry.tick==tick,'exact pristine owner/W/RNG/clock')
  emit(dict(stage='start',protocol='G15 hidden property A↔B typed source',seed=a.seed,runtime=g11.rn.ar.RUNTIME,pins={m.__name__:v for m,v in g11.PINS.items()},cases=rows,source_witnesses=witnesses,arms=sp.MODES,owner=owner,W=W,tick=tick,angle=sp.ANGLE,dose_tolerance=.05,scheduled_lessons_per_arm=48,teacher_ticks_per_arm=480))
  allarms={}
  for mode in sp.MODES:
   guard();restore();log=lambda r:emit(dict(r,arm=mode));gate=g11.Gate(core,S,'stock'if mode=='stock'else'keyed',log,capacity=32,key_fn=sp.source_key,parse_fn=sp.literal)
   try:
    bare=panel(core,rows[:2],ids,nr,observe,GenerationCase,score_raw,'stock-bare',mode,gate,S,log,guard,wrapped=False)if mode=='stock'else None
    pre=panel(core,rows,ids,nr,observe,GenerationCase,score_raw,'pre',mode,gate,S,log,guard)
    if bare is not None:
     for k in bare:
      for f in ('actual','ranks','receipts','events'):req(bare[k][f]==pre[k][f],'stock wrapper parity '+f)
     log(dict(stage='stock_wrapper_parity',status='PASS',cases=2))
    doses=[];total=dict(total=0.,ONSET=0.,STOP=0.,scored=0,ticks=0)
    for wave in (1,2,3):
     schedule=pp.schedule(rows,wave);scope=g11.rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
     with gate.scope([r['key']for r in schedule]),g11.source_scope(core,gate,S,mode,log,True),g11.rn.a2917.observe_training(core,Flat,'stock',schedule,wave,log,nr,guard):
      t=g11.rn.ar.train(core,Pair,schedule,wave,scope,log,guard)
     req(t['physical_ticks']==160 and len(scope.rows)==32 and t['expected_positions']==32,'fixed actual native teacher clock and positions')
     wp={p:sum(float(r['w_applied'])for r in scope.rows if r['position']==i)for i,p in enumerate(('ONSET','STOP'))}
     d=dict(total=sum(wp.values()),**wp,scored=t['scored'],ticks=t['physical_ticks'],mesh_vector=sum(float(r['actual_applied_norm'])for r in scope.rows),temporal=sum(float(r['temporal_applied'])for r in scope.rows),mesh=sum(float(r['mesh_applied'])for r in scope.rows))
     req(abs(d['total']-sum(float(r['w_applied'])for r in scope.rows))<1e-8,'complete native W dose partition')
     for k in total:total[k]+=d[k]
     doses.append(d)
    post=panel(core,rows,ids,nr,observe,GenerationCase,score_raw,'post',mode,gate,S,log,guard)
    sm=stats(rows,pre,post);allarms[mode]=dict(summary=sm,dose=total)
    ro=core.dendritic_plateau_readout
    log(dict(stage='arm_terminal',status='COMPLETE',summary=sm,doses=doses,total_dose=total,rows=len(gate.rows),row_keys=[sorted(map(repr,r))for r in gate.rows],row_poles=[g11.rn.cap.tensor(q)for q in ro.w_ca3_attractors],trace_statuses=[ro.episode_trace_status(i)for i in range(len(gate.rows))],owner=nr.digest(core),W=nr.data_sha256(core.spiking_language_loop.w_projector),tick=int(core.chemistry.tick)))
   finally:restore();log(dict(stage='arm_restored',owner=owner,W=W,tick=tick))
  compatibility={m:dose_compat(allarms['typed_cue']['dose'],allarms[m]['dose'])for m in sp.MODES if m!='typed_cue'}
  # Never assert efficacy from event availability; require strict whole
  # train+held acquired result and comparison with all controls.
  qualified=all(x['compatible']for x in compatibility.values()) and allarms['typed_cue']['summary']['strict_all32_acquired'] and all(not allarms[m]['summary']['strict_all32_acquired']for m in compatibility)
  emit(dict(stage='terminal',status='COMPLETE',arms=allarms,actual_dose_compatibility=compatibility,qualified_candidate_on_this_seed=qualified,independent_replication=False,release_permitted=False,same_owner=nr.digest(core)==owner,wall_s=time.monotonic()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 finally:core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=[pp.SEED],required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 verify_donor();req(g11.rn.ar.available()>=5033165,'G11 pre-owner memory floor')
 written=0
 with a.out.open('x')as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n';written+=len(l.encode());req(written<=768*1024**2,'bounded raw receipts');f.write(l);f.flush()
  try:run(a,emit)
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,reason=str(e),release_permitted=False));raise
if __name__=='__main__':main()
