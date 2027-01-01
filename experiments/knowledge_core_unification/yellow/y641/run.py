"""Fresh neutral-trained four-zone single-source route, causal adaptive prefix."""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np,torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y448.run import learned
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze
from experiments.knowledge_core_unification.yellow.y558.run import chemistry,safety,PROMPT
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y563.run import advance
from experiments.knowledge_core_unification.yellow.y563.audit import audit_segment
from experiments.knowledge_core_unification.yellow.y620.carrier import tree_rows
from experiments.knowledge_core_unification.yellow.y593.run import scope_state
from experiments.knowledge_core_unification.yellow.y427.native_adapter import packed
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y590.frontier import need
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from experiments.knowledge_core_unification.yellow.y641.prefix import advance_until
from experiments.knowledge_core_unification.yellow.y641.continuation import continue_route,PHASES
SEEDS=(28781,28783,28787);ORDERS={28781:('stock','adaptive'),28783:('adaptive','stock'),28787:('stock','adaptive')}
def eq(a,b):return digest(a)==digest(b)
def counts():return dict(committed=0,preview=0)
def compare(stock,ad):
 c0=stock['status']=='qualified_complete_field';c1=ad['status']=='qualified_complete_field';t0=stock['route_ticks'];t1=ad['route_ticks'];b0=F(*stock['final_ledger']['spent']);b1=F(*ad['final_ledger']['spent']);u=ad['tonic_units'];strict=bool(c1 and not c0 or (c0 and c1 and t1<t0 and b1<=b0 and u==0));return dict(stock_complete=c0,adaptive_complete=c1,stock_route_ticks=t0,adaptive_route_ticks=t1,stock_branch=stock['final_ledger']['spent'],adaptive_branch=ad['final_ledger']['spent'],adaptive_tonic_units=u,strict_benefit=strict,completion_regression=bool(c0 and not c1),had_actual_trigger=ad.get('trigger') is not None,physical_authority=False,energy_authority=False)
def verify_common(stock,ad):
 need(eq(stock['initial_scope'],ad['initial_scope']),'same actual full initial native owner independent fixed arms');a=stock['segment']['records'];b=ad['prefix']['records'];need(eq(a[:len(b)],b),'identical actual stock common prefix rows');tr=ad['trigger']
 if tr is None:need(len(a)==len(b) and eq(stock['final_ledger'],ad['final_ledger']),'actual no-op adaptive independently exact stock baseline');return dict(common_exact_actual=len(b),trigger=False,physical_authority=False)
 need(len(a)>len(b),'actual stock control includes trigger group');r=a[len(b)];need(r['selected'] is None and r['pre_sha']==tr['current']['owner_sha'] and r['snapshot_sha']==tr['current']['root_sha'] and r['pre_rng']==tr['current']['rng'] and eq(r['shadow'],tr['shadow']) and eq(r['candidates'],tr['candidates']) and eq(r['lazy'],tr['lazy']) and eq(r['group_verified'],tr['group_verified']),'actual common full current native root and original exact refusal before alternative');return dict(common_exact_actual=len(b),trigger=True,actual_trigger_tick=r['receipt']['frame']['tick'],same_original_refusal_and_root=True,physical_authority=False)
def run(seed,assets,directory):
 need(seed in SEEDS,'predeclared fresh fixed owner');out=directory/f'{seed}.json';need(not out.exists(),'one fixed owner attempt');d=dict(seed=seed,status='running',scope='actual neutral-trained one source fixed stock vs causal last literal facet remap, no speech',training_ticks=0,warmup_ticks=0,physical_ticks=0,preview_ticks=0,arms={});core=None
 def save():
  p=d['training_ticks']+d['warmup_ticks'];s=0
  for k,a in d['arms'].items():
   if k=='stock':p+=a['counts']['committed'];s+=a['counts']['preview']
   else:p+=a['prefix_counts']['committed']+a['counts']['committed'];s+=a['prefix_counts']['preview']+sum(a['counts'][k] for k in PHASES[:-1])
  d['physical_ticks']=p;d['preview_ticks']=s;tmp=out.with_suffix('.partial');tmp.write_text(json.dumps(d,separators=(',',':'),allow_nan=False));tmp.replace(out)
 def checkpoint(mode,kind,r):
  with (directory/f'{seed}.journal.jsonl').open('a') as f:f.write(json.dumps(dict(mode=mode,scope=kind,row=r),separators=(',',':'),allow_nan=False)+'\n')
  save()
 save()
 try:
  torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
  for n,pin in ASSETS.items():need(sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin,'actual GPT2 assets')
  core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,128),speech_representation='coincidence',collect_telemetry=False);need(core.moe_cortex.n_columns==4 and core.moe_cortex.top_k_active==2,'actual native top2')
  t=clocks(core);pairs=[TokenizedDialogPair('neutral-warmup-prereg',core.encode_text(s),core.encode_text('reference')) for s in ('Record the laboratory reference.','Store the laboratory reference.')]
  try:core.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','hippocampus','dendritic'))
  finally:d['training_ticks']=clocks(core)[0]-t[0];save()
  need(d['training_ticks']==20,'fixed neutral teaching');freeze(core);t=clocks(core)
  try:d['warmup']=warm(core,PROMPT)
  finally:d['warmup_ticks']=clocks(core)[0]-t[0];save()
  need(d['warmup_ticks']==8,'fixed actual warmup');trees=tuple(c.dendrite for c in core.moe_cortex.columns);tr=tree_rows(core);w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));h0=q.validate(m).payload;wt=learned(core);rest=scope_state(core,q,m);ch=chemistry(core);g=choose(q.packet.h()>0,tuple(len(valid(v)) for v in trees),safety(ch),active_cap=2);cc0,p0=build(q,m,g,trees,budget_multiple=1.);need(p0.nominal==p0.budget,'exact one original nominal branch budget');d.update(source=name,source_pin=q.packet.source_pin,h_sha=q.packet.h_sha,weight=wt,trees=tr,initial_chemistry=ch,geometry=asdict(g),plan=asdict(p0),prepared_scope=rest,arm_order=ORDERS[seed]);save();
  for mode in ORDERS[seed]:
   a=dict(status='pending',counts=counts() if mode=='stock' else {k:0 for k in PHASES});d['arms'][mode]=a
   if mode=='adaptive':a.update(prefix_counts=counts(),records=[],tonic_units=0)
   save()
   with core.evaluation_context():
    a['initial_scope']=scope_state(core,q,m);l0=begin(q,m,clocks(core)[0],p0.budget,p0.scale);s0=start(p0,l0.start_tick);a['initial_ledger']=asdict(l0);a['status']='running';save()
    if mode=='stock':
     s,seg=advance(core,q,m,cc0,p0,s0,'correct',a['counts'],lambda z:checkpoint(mode,'stock',z),64);seg=json.loads(json.dumps(seg));a['segment']=seg;_,au=audit_segment(dict(trees=tr,weight=wt),cc0,p0,'correct',seg,s0);a['audit']=au;l=append_epoch(q,m,l0,g,p0,[r['receipt'] for r in seg['records']]) if seg['records'] else l0;v,seen=validate(q,m,l);ok=bool(np.array_equal(seen,q.packet.h()>0) and np.max(abs(v-q.packet.h()))<=1e-4);a.update(status='qualified_complete_field' if ok else 'stock_refusal',final_ledger=asdict(l),observed=int(seen.sum()),required=int((q.packet.h()>0).sum()),max_error=float(np.max(abs(v-q.packet.h()))),route_ticks=len(seg['records']));save()
    else:
     s,seg,trigger,x=advance_until(core,q,m,cc0,p0,s0,g,l0,'correct',a['prefix_counts'],lambda z:checkpoint(mode,'adaptive_prefix',z),64);seg=json.loads(json.dumps(seg));a['prefix']=seg;a['trigger']=trigger;a['stimulus']=packed(x);_,au=audit_segment(dict(trees=tr,weight=wt),cc0,p0,'correct',seg,s0);a['prefix_audit']=au;l=append_epoch(q,m,l0,g,p0,[r['receipt'] for r in seg['records']]) if seg['records'] else l0;a['prefix_ledger']=asdict(l);save()
     if trigger is None:
      v,seen=validate(q,m,l);ok=bool(np.array_equal(seen,q.packet.h()>0) and np.max(abs(v-q.packet.h()))<=1e-4);a.update(status='qualified_complete_field' if ok else 'stock_no_trigger_refusal',final_ledger=asdict(l),observed=int(seen.sum()),required=int((q.packet.h()>0).sum()),max_error=float(np.max(abs(v-q.packet.h()))),route_ticks=len(seg['records']),old_prefix_bitwise=True);save()
     else:
      need(eq(scope_state(core,q,m),trigger['current']) and eq(asdict(l),trigger['prior_ledger']),'same independently live actual causal trigger current root and prior measured ledger');continue_route(core,q,m,trees,tr,p0,s,cc0,dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset),l,x,trigger,wt,h0,a,save,lambda z:checkpoint(mode,'adaptive_current',z));a['route_ticks']=len(seg['records'])+a['counts']['committed'];save()
   need(eq(scope_state(core,q,m),rest) and q.validate(m).payload==h0 and learned(core)==wt,'ordinary whole source arm rollback exact');a['owner_rollback_exact']=True;save()
  d['common']=verify_common(d['arms']['stock'],d['arms']['adaptive']);d['comparison']=compare(d['arms']['stock'],d['arms']['adaptive']);d['status']='complete_paired_attempt';save()
 except BaseException as ex:d.update(status='engineering_failure',error=type(ex).__name__+': '+str(ex));save();raise
 finally:
  if core is not None:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();a.directory.mkdir(parents=True,exist_ok=True);run(a.seed,a.assets,a.directory)
