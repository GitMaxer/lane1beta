"""Capture real connector/column calls, never edit native parameters."""
from contextlib import contextmanager, ExitStack
from fractions import Fraction as F
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped,packed
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks
from experiments.knowledge_core_unification.yellow.y485.online import unpack,pair
from experiments.knowledge_core_unification.yellow.y558.run import chemistry
from experiments.knowledge_core_unification.yellow.y569.run import wt_pin
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y574.edge import current_raw

@contextmanager
def edge_scope(core,action):
 moe=core.moe_cortex;rows=[];cols={};prev={};meta={};weights=wt_pin(moe)
 orig_prev=moe._previous_tick_col_spikes;orig_moe=moe.step
 def capture_prev(*a,**kw):
  assert not prev;o=orig_prev(*a,**kw);prev.update({int(k):packed(v) for k,v in o.items()});return o
 def capture_moe(*a,**kw):
  assert not meta;b=kw.get('broadcast',a[6] if len(a)>6 else None);meta['broadcast']=packed(b) if b is not None else None;return orig_moe(*a,**kw)
 def conn_call(key,orig,x_pre):
  assert key not in [tuple(r['edge']) for r in rows] and key[0] in prev and np.array_equal(unpack(prev[key[0]]),x_pre.detach().cpu().numpy())
  o=orig(x_pre);assert o.dtype==torch.float32 and bool(torch.isfinite(o).all());ch=chemistry(core)
  r=dict(edge=key,tick=clocks(core),input=packed(x_pre),raw=packed(o),delivered=packed(o),gain=1.,chemistry=ch,mode=moe.inter_column_32x32[key].last_execution_mode,weight_sha=data_sha256(moe.inter_column_32x32[key].block_weights));y=o
  if action is not None and tuple(action['edge'])==tuple(key):
   expected=current_raw(r,action);y=o*1.5;assert np.array_equal(expected,y.detach().cpu().numpy());r.update(delivered=packed(y),gain=1.5)
  rows.append(r);return y
 def col_call(z,orig,*a,**kw):
  assert z not in cols;fb=kw.get('x_fb',a[1] if len(a)>1 else None);ff=kw.get('x_ff',a[0] if a else None);assert fb is not None and ff is not None
  edges=[r for r in rows if r['edge'][1]==z];expected=torch.zeros_like(fb)
  for r in edges:expected=expected+fb.new_tensor(unpack(r['delivered']).copy())
  if meta['broadcast'] is not None:expected=expected+fb.new_tensor(unpack(meta['broadcast']).copy()).unsqueeze(0)
  assert torch.equal(expected,fb),'ordered directed accumulation'
  cols[z]=dict(x_fb=packed(fb),x_ff=packed(ff),f_mod=float(kw['f_mod']),vip_mod=float(kw['vip_mod']),learn=bool(kw['learn']),chemistry=chemistry(core),edges=[r['edge'] for r in edges])
  out=orig(*a,**kw);cols[z]['spikes']=packed(out.s);return out
 result=dict(previous=prev,edges=rows,columns=cols,weights=weights)
 with ExitStack() as st:
  st.enter_context(scoped(moe,'_previous_tick_col_spikes',capture_prev));st.enter_context(scoped(moe,'step',capture_moe))
  for k,c in moe.inter_column_32x32.items():
   orig=c.forward
   def hook(x_pre,_k=k,_o=orig):return conn_call(_k,_o,x_pre)
   st.enter_context(scoped(c,'forward',hook))
  for z,c in enumerate(moe.columns):
   orig=c.step
   def hook(*a,_z=z,_o=orig,**kw):return col_call(_z,_o,*a,**kw)
   st.enter_context(scoped(c,'step',hook))
  yield result
 assert wt_pin(moe)==weights and len(prev)==4 and sum(r['gain']!=1. for r in rows)==int(action is not None)
 result['broadcast']=meta['broadcast'];result['cost']=action['cost'] if action else pair(F(0))
