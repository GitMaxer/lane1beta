"""Y549 fresh actual support-only whole-facet geometry causal comparison.
Original Y533 dual native transaction authority remains unchanged.
"""
import argparse,json
from pathlib import Path
from dataclasses import asdict
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME,FACETS
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import frame,learned
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import pair
from experiments.knowledge_core_unification.yellow.y485.online import make_plan
from experiments.knowledge_core_unification.yellow.y459.capture import fixture,make_core,route
from experiments.knowledge_core_unification.yellow.y465.run import candidate
from experiments.knowledge_core_unification.yellow.y450.run import read,arr as read_arr,set_projector
from experiments.knowledge_core_unification.yellow.y533.run import CarrierPolicy,trial,compare
from experiments.knowledge_core_unification.yellow.y548.grouped import fit_live,make_grouped,check_live
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(28311,28313,28317);MODES=('preview_stock','preview_active','preview_reverse')
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();seed=a.seed;assert seed in SEEDS;guard='dual'
 policy=CarrierPolicy();policies={'fixed':policy};modes=MODES
 w,m,sources,fits,_unused=fixture(seed);core,lex,chart=make_core(seed,a.assets,w,m);loop=core.spiking_language_loop;out=a.directory/f'{seed}.json';d=dict(seed=seed,trained=True,guard=guard,physical_ticks=0,status='running',attempts=[],training=[],teaching_frames=[],fit={},solves=[],preview_ticks=0,carrier_committed=0,policy_pins={k:v.identity for k,v in policies.items()},scope='Y549 prospective whole-facet vs common and width-only, frozen FIT D-rest',chart_sha=chart.map_sha)
 def save():out.write_text(json.dumps(d,allow_nan=False,separators=(',',':')))
 def teach(i):
  src=sources[i];start=clocks(core);tick=core.life.tick;frames=[]
  def hook(*a,**kw):
   o=tick(*a,**kw);ff=[frame(f) for f in o.zone_event_frames];assert len(ff)==1;frames.extend(ff);return o
  with scoped(core.life,'tick',hook):
   pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(s),core.encode_text(src['answer'])) for s in src['fit']];core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'))
  end=clocks(core);assert end[0]-start[0]==end[1]-start[1]==len(frames);d['physical_ticks']+=len(frames);d['teaching_frames']+=frames;d['training'].append(dict(phase=src['phase'],ticks=len(frames),start=start,end=end));save();return loop.w_projector.detach().clone()
 def fr(name,cases):
  r=read(core,cases,fit=True);d['fit'][name]=r;d['physical_ticks']+=r['report']['physical_ticks'];save();return r
 try:
  loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False);routes=[]
  with route(core,lex,chart,m,'source_chart',routes):
   A=teach(0);B=teach(1);set_projector(core,A);prior=fr('prior',fits);oldids={x['id'] for x in fits[:2]};old=[r for r in prior['report']['rows'] if r['case_id'] in oldids]
   if len(old)!=2 or not all(r['completed_correct'] for r in old):d.update(status='old_fit_refused',routes=len(routes));save();return
   X=np.stack([read_arr(r['x']) for r in prior['rows'] if r['id'] in oldids and r['event'] and r['native_eventful']]);new=[]
   for c in fits[2:]:
    z=next((r for r in prior['rows'] if r['id']==c['id'] and r['position']==0 and r['event'] and r['native_eventful']),None)
    if z is None:d.update(status='new_event_refused',routes=len(routes));save();return
    new.append(dict(id=c['id'],x=z['x'],target=core.encode_text(c['answer'])[0],earned_eos=False))
   D,info=candidate(A,B,X,new);d['solves']=[info];save()
   if D is None:d.update(status='FIT_solver_refused',routes=len(routes));save();return
   set_projector(core,D);fitD=fr('candidate',fits)
   if not all(r['completed_correct'] for r in fitD['report']['rows']):
    earned=[]
    for z in new:
     rr=[r for r in fitD['rows'] if r['id']==z['id']];r0=next((r for r in rr if r['position']==0 and r['event'] and r['native_eventful']),None);r1=next((r for r in rr if r['position']==1 and r['event'] and r['native_eventful']),None)
     if r0 is None or r0['selected']!=z['target'] or r0['x']['sha']!=z['x']['sha'] or r1 is None:break
     earned.append(dict(id=z['id'],x=r1['x'],target=core.eos_token_id,earned_eos=True))
    if len(earned)==2:
     v,info=candidate(A,B,X,new+earned);d['solves'].append(info)
     if v is not None:D=v;set_projector(core,D);fitD=fr('joint_candidate',fits)
   if not all(r['completed_correct'] for r in fitD['report']['rows']):d.update(status='FIT_native_refused',routes=len(routes));save();return
  # Exact protected rest before each independent physical carrier.
  d['routes']=len(routes);pin=state_hash(core);rp=rng_pin();wt=learned(core);rest=clocks(core);d.update(D_rest_sha=pin,D_rng_sha=rp,D_clock=rest,frozen_weight_sha=wt,D_projector_sha=data_sha256(D));frames=d['teaching_frames'][-8:];d['warmup']=frames;d['rest_history']=opportunities(frames)[:,:,0].tolist()
  trees=[c.dendrite for c in core.moe_cortex.columns];positions=[tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)) for z in range(2)]
  try:cs=pair(trees,positions)
  except ValueError as ex:d.update(status='physical_map_refused',reason=str(ex));save();return
  d['codecs']=[asdict(c) for c in cs];d['trees']=[dict(w_syn=packed(t.w_syn),mask=packed(t.mask),cascade=packed(t.w_branch_cascade),d=t.d,k=t.k,enable_deep_7level=bool(t.enable_deep_7level),tree_sha=c.tree_sha) for t,c in zip(trees,cs)]
  for i,src in enumerate(sources):
   q=QualifiedPacket.issue(m,(*HOME,'sense','agent',src['id'],'patient'));packet=q.validate(m);h=packet.h().reshape(2,128);assert np.all((h>=0)&(h<=1));support=tuple(int(x) for x in (h>0).sum(axis=1))
   opt,zones=fit_live(trees,positions,h)
   rec=dict(source=i,source_name=src['id'],field_sha=packet.h_sha,source_pin=packet.source_pin,support=support,geometry=[z.report() for z in zones],representations={});d['attempts'].append(rec)
   for name,cset in [('common',cs),('width_only',opt),('whole',opt)]:
    kwargs=dict(packet_pin=packet.source_pin,policy_pin=policy.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5)
    bp=make_grouped(h,cset,zones,**kwargs) if name=='whole' else make_plan(h,cset,**kwargs)
    rep=dict(codecs=[asdict(c) for c in cset],plan=asdict(bp),arms={});rec['representations'][name]=rep
    for mode in modes:
     counter={'preview':0,'committed':0}
     def checkpoint(raw=None):
      if raw is not None:
       with (a.directory/f'{seed}.{i}.{name}.{mode}.journal.jsonl').open('a') as f:f.write(json.dumps(raw,allow_nan=False,separators=(',',':'))+'\n')
      d['active_attempt']=dict(source=i,representation=name,mode=mode,counts=counter);(a.directory/f'{seed}.progress.json').write_text(json.dumps(d['active_attempt']))
     if name=='whole':assert check_live(trees,positions,q.validate(m).h().reshape(2,128),cset,zones,bp,**kwargs)
     with core.evaluation_context():r=trial(core,q,m,cset,policy,bp,mode,frames,counter,checkpoint,guard)
     assert state_hash(core)==pin and rng_pin()==rp and clocks(core)==rest and learned(core)==wt and q.validate(m).payload==packet.payload
     d['physical_ticks']+=r['physical_ticks'];d['carrier_committed']+=r['physical_ticks'];d['preview_ticks']+=r['preview_ticks'];assert counter==dict(preview=r['preview_ticks'],committed=r['physical_ticks']);d.pop('active_attempt');rep['arms'][mode]=r;save();print(seed,i,name,mode,r['status'],r['field']['status'],r['route_ticks'],r['preview_ticks'],flush=True)
    rep['strict_reverse']=compare(rep['arms']['preview_active'],rep['arms']['preview_reverse']);save()
  d['status']='complete';save()
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':main()
