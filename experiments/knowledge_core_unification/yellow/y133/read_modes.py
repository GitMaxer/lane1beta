"""Experimental native same-owner read isolation, source-bound sparse context."""
import contextlib,hashlib,importlib.util,inspect,sys
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256
from fresh_source_alias_capture import tensor
import role_native_pilot as orig
import trace_bank as tb
P=Path(__file__).resolve().parents[2]/"confidence_preserving_apical"/"transport.py"
if hashlib.sha256(P.read_bytes()).hexdigest()!="403df7c62b6e23780226f81fd88b3935051bba69d058e28ce4f1e0bf8997611c":raise RuntimeError("exact qualified Wave8 confidence transport")
S=importlib.util.spec_from_file_location("yellow_y133_confidence_transport",P);M=importlib.util.module_from_spec(S);sys.modules[S.name]=M;S.loader.exec_module(M)
transport=M.transport
MODES=("fallback_all","source_only","bounded_source","bounded_sham","bounded_opposite","full_swr_ablation","stock_repeat")
BOUNDED=("bounded_source","bounded_sham","bounded_opposite")
def req(v,m):
 if not v:raise RuntimeError(m)
def chunks(matrix):
 n=max(1,4096//matrix.shape[1])
 return [tensor(matrix[j:j+n])for j in range(0,matrix.shape[0],n)]
def compare(core,writer,ctrl,nr,chem,held,ids,Flat,observe,GenerationCase,score_raw,emit,limit,post,bank,native_callbacks):
 replayed={r["row"]:r["source"]for r in native_callbacks if r["apical_updates"]>0}
 req(len(replayed)==4 and set(replayed)==set(bank.rows),"actual source callback sparse delta inventory")
 ro=writer.ro;before=nr.digest(core);clock=chem.tick;w_sha=bank.verify(ro.w_swr_dend_out)
 emit(dict(stage="sparse_read_anchor",replayed=replayed,owner=before,clock=clock,weight_sha=w_sha,trace_digest=tb.trace_digest(ro),source_delta_bytes=bank.bytes(),hypothetical_dense_source_bytes=len(replayed)*bank.base.numel()*8,source_rows={str(k):bank.rows[k].tolist()for k in replayed},execution_permitted=False))
 old_apical=ro.apical_logits;old_components=core._language_token_components;old_code=ro.apical_episode_code;old_score=core._language_score_context
 stamp=[None];pending=[None];read_modes={"post":post}
 def gate(mode):
  def gated(*args,**kw):
   sel=ctrl.selected;row=sel.receipt.row if sel is not None and sel.authority else None
   sid=ctrl.event.source_id if ctrl.event else None;permit=ctrl.fact_permit;eligible=False
   if row is not None and row in replayed and sid is not None and permit is not None:
    train=replayed[row];eligible=writer.row_current(row)and writer.leaf_current(train)and writer.leaf_current(sid)and writer.leaves[train][0].key==writer.leaves[sid][0].key and writer.current_fact(sid,permit)
   allowed=eligible and mode in ("source_only",*BOUNDED);score=None;code_record=None;gain=None;intersection=None
   if allowed:
    bound=inspect.signature(old_apical).bind_partial(*args,**kw);bound.apply_defaults();code=bound.arguments["d_apical"];gain=float(bound.arguments["gate"]);cols=bound.arguments.get("candidate_cols")
    req(code is not None and cols is None and gain>0 and tuple(ro.col_to_tok)==bank.vocab,"actual complete active apical score context")
    score,rows,intersection=bank.score(row,code,gain)
    code_record=dict(rows=tensor(rows),drives=tensor(code.index_select(0,rows)),shape=list(code.shape),code_sha=data_sha256(code))
    if mode in BOUNDED:
     req(stamp[0]is not None and pending[0]is None and stamp[0]["source"]==sid and stamp[0]["code_sha"]==data_sha256(code),"actual one-shot matching apical cue and code")
     pending[0]=(mode,sid,row,stamp[0]["cue"],score.detach().clone())
   stamp[0]=None
   emit(dict(stage="sparse_read_gate",mode=mode,source=sid,row=row,eligible=bool(eligible),learned_context_allowed=bool(allowed),actual_result_nonempty=score is not None,code=code_record,score=tensor(score)if score is not None else None,intersection=intersection,gain=gain,tick=chem.tick,target_input=False,execution_permitted=False))
   return score
  return gated
 def observed_code(cue,*args,**kw):
  req(pending[0]is None,"unconsumed native bounded replay score")
  actual=old_code(cue,*args,**kw);stamp[0]=dict(source=ctrl.event.source_id if ctrl.event else None,cue=cue.detach().clone(),code_sha=data_sha256(actual));return actual
 def observed_score(token_ids,scores,like,*args,**kw):
  v=old_score(token_ids,scores,like,*args,**kw)
  if pending[0]is None:return v
  mode,sid,row,cue,expected=pending[0];pending[0]=None
  req(ctrl.event is not None and ctrl.event.source_id==sid and ctrl.selected is not None and ctrl.selected.receipt.row==row and torch.is_tensor(scores)and data_sha256(scores)==data_sha256(expected)and list(token_ids)==list(ro.col_to_tok),"exact actual bounded score consumption")
  unit=torch.nn.functional.normalize(cue.detach().to(v),p=2,dim=0)
  if float(v.norm())==0.:
   out=v;status="native_flat_fallback";conf=angle=nominal=0.
  else:
   t=transport(unit.cpu().numpy(),v.detach().cpu().numpy(),expected.cpu().numpy(),mode={"bounded_source":"source_residual","bounded_sham":"sham","bounded_opposite":"opposite"}[mode])
   out=torch.from_numpy(t.vector.copy()).to(v);status=t.status;conf=t.confidence;angle=t.actual_angle;nominal=t.nominal_angle
  emit(dict(stage="sparse_bounded_transport",mode=mode,source=sid,row=row,tick=chem.tick,source_cue=tensor(cue),unit_cue=tensor(unit),native_replay_context=tensor(v),actual_score=tensor(expected),actual_output=tensor(out),confidence=conf,nominal_angle=nominal,actual_angle=angle,status=status,target_input=False,execution_permitted=False))
  return out
 for mode in MODES:
  with contextlib.ExitStack()as stack:
   if mode in ("fallback_all","source_only",*BOUNDED):stack.enter_context(orig.ar.hook(ro,"apical_logits",gate(mode)))
   if mode in BOUNDED:
    stack.enter_context(orig.ar.hook(ro,"apical_episode_code",observed_code));stack.enter_context(orig.ar.hook(core,"_language_score_context",observed_score))
   if mode=="full_swr_ablation":
    def ablated(*args,**kw):
     bound=inspect.signature(old_components).bind_partial(*args,**kw);d=dict(bound.arguments.get("ablation")or {});d["readout_swr"]=True;bound.arguments["ablation"]=d
     return old_components(*bound.args,**bound.kwargs)
    stack.enter_context(orig.ar.hook(core,"_language_token_components",ablated))
   read_modes[mode]=orig.panel(core,Flat,held,ids,nr,observe,GenerationCase,score_raw,mode,"fact",ctrl,emit,limit,max_tokens=2)
  req(pending[0]is None and chem.tick==clock and nr.digest(core)==before and data_sha256(ro.w_swr_dend_out)==w_sha,"exact restored actual owner after each read-only mode")
 fields=("actual","ranks","events","receipts","scoped","owner_after","sidecar_after")
 req(all(all(post[k][f]==read_modes["stock_repeat"][k][f]for f in fields)for k in post),"exact repeated stock native read")
 summary={}
 for mode,v in read_modes.items():
  summary[mode]=dict(exact=sum(bool(r["exact"])for r in v.values()),replayed_exact=sum(bool(r["exact"])for k,r in v.items()if any(e["stage"]=="relation_selected"and e["authority"]and e["row"]in replayed for e in r["scoped"])),eventful=sum(bool(r["ranks"]and r["ranks"][0]["eventful"])for r in v.values()),eval_ticks=sum(r["actual"]["physical_ticks"]for r in v.values()))
 emit(dict(stage="sparse_read_result",modes=summary,stock_repeat_exact=True,owner=nr.digest(core),clock=chem.tick,execution_permitted=False))
