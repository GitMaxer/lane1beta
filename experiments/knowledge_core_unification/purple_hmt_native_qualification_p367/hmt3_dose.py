"""P377: fit-only dose calibration, chronological HMT3 prospective one-plane routing.
Captures the *actual* first native post-temporal language cue and state before
SLL, then four independent fixed-dwell physical arms. Controlled source BPE
contrast plane is not an endogenous role-law/transport action. No W writes.
"""
import argparse,functools,json,random,time
from .cached_probe import run as cached_run
from hashlib import sha256
from pathlib import Path
import numpy as np
from .staged_pa import CHECKPOINTS,file_sha
from .birth import ASSETS,OLD,OLD_HELD,A,B
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core import native_causal_resonance as h
from ziwago.core import adaptive_harmonic_morphogenesis as a
from ziwago.organism import harmonic_native_probe as n
RUNTIME=('abc047160cde5e8359cbe133b9ccefdf2c22734dc95d3bbfc942066aa66366ef',237)

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 from ziwago.cortex.spiking_language import SpikingLanguageLoop
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--seed',type=int,choices=CHECKPOINTS,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);q=p.parse_args()
 assert runtime_package_sha256(q.root)==RUNTIME and Path(ziwago.__file__).resolve().parents[1]==q.root.resolve();assert file_sha(q.checkpoint)==CHECKPOINTS[q.seed]
 for f,d in ASSETS.items():assert file_sha(q.assets/'data/gpt2'/f)==d
 seed=q.seed;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1)
 core=Flat(q.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  obj=torch.load(q.checkpoint,map_location='cpu',weights_only=False);core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);dg=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));assert dg()==obj['pin'];del obj
  core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.learning_enabled=False;core.dialogue_writes_enabled=False
  # Warm only known actual source entity addresses before freezing owner.
  spans=[core.encode_text(s)for s in ('quartz','obsidian')];ids=sorted(set(sum(spans,[])));[core.get_vec64(i)for i in ids]
  table=core.vsa_encoder.compile_harmonic_microzones(ids,dtype=np.float64);geom=a.HarmonicGeometry.fixed();mat=geom.encode(table.bins);by_id=dict(zip(ids,mat));contrast=np.stack([sum(by_id[i]for i in s)/len(s)for s in spans]);delta=contrast[0]-contrast[1]
  base=core.export_runtime_state();basepin=dg();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();owner_id=f'p372:{seed}:{basepin}';W=data_sha256(core.spiking_language_loop.w_projector)
  receiver=n.capture_receiver(core,geom,owner_id=owner_id,module_to_zone=(0,1)*4)
  norms=np.asarray([[np.linalg.norm(receiver.maps[m,j]@delta[m,2*j:2*j+2])for j in range(4)]for m in range(8)]);m,j=np.unravel_index(norms.argmax(),norms.shape);m=int(m);j=int(j);assert norms[m,j]>0
  orig=SpikingLanguageLoop.step;rows=[];physical=0;trials={k:[] for k in ('fit','held','protected')};route=None;last_tick=-1;DOSES=(.0125,.025,.05);fit_trials={d:[] for d in DOSES};fit_responses={d:[] for d in DOSES};selected=None;fit_gate=False;cache_parity=False
  def restore(state,pin,torch_rng,np_rng,py_rng):
   core.load_runtime_state(state,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(torch_rng);np.random.set_state(np_rng);random.setstate(py_rng);assert dg()==pin
  for group,pairs in [('fit',OLD[:2]),('held',A[:2]),('protected',OLD[2:]+OLD_HELD[1:]),('confirmation',B[:1])]:
   for prompt,target in pairs:
    captured={};start=int(core.chemistry.tick)
    @functools.wraps(orig)
    def capture(self,x,*args,**kw):
     if self is core.spiking_language_loop and not captured:
      assert int(getattr(core,'_evaluation_depth',0))==0, 'capture must be quiescent outside an evaluation lease'
      captured.update(cue=x.detach().clone(),state=core.export_runtime_state(),pin=dg(),torch=torch.random.get_rng_state(),numpy=np.random.get_state(),random=random.getstate(),tick=int(core.chemistry.tick))
      result=orig(self,x,*args,**kw);captured['native_score_sha']=data_sha256(result[0]);return result
     return orig(self,x,*args,**kw)
    SpikingLanguageLoop.step=capture
    try:
     with torch.no_grad():
      stock=core.pure_neural_generate_response(prompt,max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks=int(core.chemistry.tick)-start
    finally:SpikingLanguageLoop.step=orig
    assert data_sha256(core.spiking_language_loop.w_projector)==W;physical+=ticks
    post=core.export_runtime_state();postpin=dg();post_rng=torch.random.get_rng_state();post_np=np.random.get_state();post_py=random.getstate()
    assert captured and captured['cue'].shape==(64,)
    restore(captured['state'],captured['pin'],captured['torch'],captured['numpy'],captured['random']);cue=captured['cue'];del captured['state'];assert data_sha256(core.spiking_language_loop.w_projector)==W
    if group!='fit' and selected is None:
     passed=[d for d in DOSES if len(fit_responses[d])==2 and all(r.status=='qualified' for r in fit_responses[d])]
     fit_gate=bool(passed);selected=max(passed,key=lambda d:(min(r.margins[2]-r.margins[0]for r in fit_responses[d]),-d)) if passed else .025
     trials['fit']=fit_trials[selected];print('fit-only dose selection',selected,fit_gate,flush=True)
    doses=DOSES if group=='fit' else (selected,)
    for dose in doses:
     pair=delta[m,2*j:2*j+2].copy();nd=receiver.maps[m,j]@pair;scale=min(1.,dose/np.linalg.norm(nd));pair*=scale;nd*=scale
     source=sha256(prompt.encode()).hexdigest();action=h.PlaneAction(receiver.identity,receiver.owner,source,int(core.chemistry.tick),m,j,receiver.zones[m],pair,nd,float(scale));assert action.source_tick>last_tick
     tid=core.encode_text(target);assert len(tid)==1
     if group=='confirmation':
      route=h.route_credit(receiver,action,trials['fit'],trials['held'],trials['protected'],target=tid[0]);assert route.origin=='native';print('prospective route',route.status,flush=True)
     start_ns=time.perf_counter_ns();extra_ticks=0;ref_ns=None
     if not cache_parity:
      ref=n.run_probe(core,receiver,action,cue,disposable=True,language_onset=True);ref_ns=time.perf_counter_ns()-start_ns;extra_ticks=sum(len(x.frames)for x in (ref.base,ref.sham,ref.plus,ref.minus));start_ns=time.perf_counter_ns()
     probe,stats=cached_run(core,receiver,action,cue,disposable=True,language_onset=True);probe_ns=time.perf_counter_ns()-start_ns
     if not cache_parity:
      assert ref.anchor_sha==probe.anchor_sha and tuple(x.identity for x in (ref.base,ref.sham,ref.plus,ref.minus))==tuple(x.identity for x in (probe.base,probe.sham,probe.plus,probe.minus));cache_parity=True;del ref
     response=h.assess_probe(receiver,action,probe,target=tid[0]);frames=tuple(len(x.frames)for x in (probe.base,probe.sham,probe.plus,probe.minus));physical+=sum(frames)+extra_ticks
     if group=='fit':fit_trials[dose].append(h.Trial(action,probe,tid[0]));fit_responses[dose].append(response)
     elif group!='confirmation':trials[group].append(h.Trial(action,probe,tid[0]))
     assert dg()==captured['pin'] and data_sha256(core.spiking_language_loop.w_projector)==W
     score_hash=lambda s:sha256(np.ascontiguousarray(s).tobytes()).hexdigest()
     r=dict(group=group,source=source,tick=action.source_tick,stock_ids=stock.get('selected_surface_token_ids'),stock_ticks=ticks if dose==doses[0] else 0,stock_native_score_sha=captured['native_score_sha'],cue_sha=data_sha256(cue),score_hashes=[score_hash(x.scores)for x in (probe.base,probe.sham,probe.plus,probe.minus)],hmt_base_sham_equal=probe.base.identity==probe.sham.identity,frames=list(frames),full_vocabulary=len(probe.base.vocabulary),status=response.status,local_ticks=list(response.local_ticks),margins=response.margins,odd=response.odd,curvature=response.curvature,protected=response.protected_ok,anchor=probe.anchor_sha,delta_norm=float(np.linalg.norm(nd)),scale=float(scale),dose=dose,cache_stats=stats,probe_ns=probe_ns,ref_ns=ref_ns,parity_extra_ticks=extra_ticks)
     rows.append(r);print(seed,group,source[:8],dose,response.status,frames,flush=True)
    last_tick=action.source_tick
    restore(post,postpin,post_rng,post_np,post_py);del post
  route_doc=dict(status=route.status,min_observed_gain=route.min_observed_gain,routing=route.routing.tolist(),native_delta_norm=float(np.linalg.norm(route.native_delta)),target=route.target) if route else None
  q.out.write_text(json.dumps(dict(scope='fit-only dose calibration; chronological actual source BPE plane, not endogenous HMT2 role transport',route=route_doc,fit_gate=fit_gate,selected_dose=selected,seed=seed,runtime=RUNTIME,assets=ASSETS,checkpoint_sha=CHECKPOINTS[seed],source_plane=[m,j],source_token_ids=spans,basepin=basepin,W=W,physical_ticks=physical,rows=rows),sort_keys=True,indent=2,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
