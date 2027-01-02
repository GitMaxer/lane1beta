import argparse,json,subprocess,time
from pathlib import Path
import torch
from probe import core,clock,thash,PIN,ASSETS,data
from occurrence import analyze,digest
from typed import typed_view
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.cognition.language.parts.banks import ReadoutBanks
# Disjoint held-out source sentences, same explicit registered lexical type dictionary.
SOURCES=('doctor greets pilot','pilot greets doctor','doctor greets nurse','doctor greets doctor','archive 猫 observes 狗','archive 狗 observes 猫','archive café observes café','archive café observes café','archive red valve follows blue valve','archive blue valve follows red valve','archive dancer greets baker','archive baker greets dancer')
@torch.no_grad()
def case(a,seed,i,order,arm,mode):
 c=core(a,seed,order);b=c.role_filler_binder;ro=c.dendritic_plateau_readout
 # Actual local native imprint of each unique schema observation; no response ID
 # as a feature, constant placeholder needed by the local imprint API.
 schemas={}
 for text in SOURCES:
  ids=c.encode_text(text);r=analyze(b,text,ids,c._id_to_token_raw);v=typed_view(r);sc=v['schema']
  if sc not in schemas:
   si=c.encode_text(sc);f=c.clause_content_ids(si) or si
   schemas[sc]=ReadoutBanks._imprint_ca3_pole(ro,c.compute_stimulus_vec64(f),si,[4077],1.5)
 text=SOURCES[i];ids=c.encode_text(text);r=analyze(b,text,ids,c._id_to_token_raw);view=typed_view(r)
 fixed_bank=thash(ro.w_ca3_attractors);original_select=c.compute_clause_attractor_poles;original_tick=c.life.tick;frames=[];sel=[]
 def select(prompt,*args,**kwargs):
  if arm=='typed':
   assert prompt==text;prompt=view['schema'];kwargs['role_filler_bindings']={}
  p=original_select(prompt,*args,**kwargs)
  sel.append(dict(prompt=prompt,indices=c.last_selected_ca3_pole_indices,hashes=[thash(v) for v in p]));return p
 def tick(owner,x,*args,**kwargs):
  before=clock(owner);o=original_tick(owner,x,*args,**kwargs);assert clock(owner)==before+1 and torch.equal(c.life.action_context,x)
  f=o.zone_event_frames[0];assert int(f.tick_id)==clock(owner)
  h=c.life._last_hippo.hippo;ctx=c.life.hippo.episodic._context_ema
  frames.append(dict(tick=clock(owner),sha={k:thash(v) for k,v in dict(input=x,router=f.router_input,ec=h.ec,dg=h.dg,ca3=h.ca3,context=ctx,mesh=f.mesh_activity,spikes=f.spikes_by_zone).items()},vectors={k:data(v) for k,v in dict(ec=h.ec,dg=h.dg,ca3=h.ca3,context=ctx).items()}))
  return o
 c.compute_clause_attractor_poles=select;c.life.tick=tick
 mapping=b.extract_slot_bindings(text) if arm=='stock' else r['bindings']
 p=c._prepare_language_query(text,c.compute_stimulus_vec64(ids),fast=True,hippocampal_learning_override=False,role_filler_bindings=mapping,query_preparation_mode=mode)
 assert len(p[1])==1 and len(frames)==2 and len(sel)==1 and clock(c)==2
 assert thash(p[0])==frames[0]['sha']['input'] and thash(ro.w_ca3_attractors)==fixed_bank and not c.life.hippo.episodic.episodes and int(c.spiking_language_loop.total_updates)==0
 return dict(seed=seed,source=i,text=text,order=order,arm=arm,mode=mode,receipt=r,view=view,schemas=schemas,expected_schema_row=schemas[view['schema']],bank=fixed_bank,selection=sel[0],query=data(p[0]),query_sha=thash(p[0]),frames=frames)
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];t0=time.monotonic()
 for seed in (95,96):
  for i in range(len(SOURCES)):
   for order in ('forward','reverse'):
    for arm in ('stock','guard','typed'):
     for mode in ('native','consistent'):rows.append(case(a,seed,i,order,arm,mode))
   print(seed,i,len(rows),round(time.monotonic()-t0,2),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,sources=SOURCES,rows=rows,physical_ticks=2*len(rows)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),2*len(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
