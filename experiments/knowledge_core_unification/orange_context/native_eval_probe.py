"""Integration of existing shared/native versioned rollback cache, with
explicit parity against the previous manual full snapshot read. No new
native restore implementation. Current owner and source provenance verified.
"""
from unittest.mock import patch
import time,torch
from native_flat_scope import require,pin,t_sha,trace_pin
from bridge_checkpoint import side_digest
from fast_state_digest import fast_pin,parity as digest_parity
from pilot_scope import capture_bank
from ziwago.organism.flat import ExternalEvaluationBackupCache
EOS=50256

def evaluate_cached(ex,sids,*,features_for=(),max_tokens=4):
 c=ex.core;br=ex.bridge;root=fast_pin(c);side=side_digest(br);bank=capture_bank(br.ro).digest();trace=trace_pin(br.ro);tick=c.chemistry.tick;results={}
 with ExternalEvaluationBackupCache()as cache:
  for sid in sids:
   require(c.chemistry.tick==tick and side_digest(br)==side,'cached evaluation current owner/side mismatch')
   q=ex.panel[sid];target=ex.teacher[sid]['response'];expected=list(c.encode_text(target))+[EOS];rows=[]
   with c.evaluation_context(external_backup_cache=cache):
    loop=c.spiking_language_loop;original=c._language_token_components
    def observe(*args,**kw):
     prefix=tuple(args[1]if len(args)>1 else kw['prefix']);pos=int(args[2]if len(args)>2 else kw['pos']);heads,frame,_,tokens=rep=original(*args,**kw);scores=heads.get('mesh_decoder',heads.get('spiking'));x=loop.decoder_input(loop.last_features).detach().cpu().contiguous().clone()
     require(isinstance(scores,torch.Tensor)and scores.numel()==len(tokens)==50257 and tuple(tokens)==tuple(loop.token_ids),'full native score order');s=scores.detach().cpu().reshape(-1);winner=int(tokens[int(s.argmax())]);row=dict(prefix=list(prefix),position=pos,winner=winner,feature_sha=t_sha(x),scores_sha=t_sha(s),frame_ticks=[f.tick_id for f in frame.zone_event_frames],eventful=bool(loop.last_spike_nonzero))
     if pos<len(expected)and list(prefix)==expected[:pos]:
      y=expected[pos];idx=loop.token_to_col[y];eos=loop.token_to_col[EOS];other=s.clone();other[idx]=-torch.inf;row.update(target=y,target_margin=float(s[idx]-other.max()),target_minus_eos=float(s[idx]-s[eos])if y!=EOS else None)
      if sid in features_for:row['feature']=x.tolist()
     rows.append(row);return rep
    with patch.object(c,'_language_token_components',observe):
     with br.scope(sid,route='source_fallback',source_policy='source_only')as call:g=c.pure_neural_generate_response(q.prompt,max_tokens=max_tokens,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True)
    ticks=c.chemistry.tick-tick;output=g.get('pure_weight_generated_response','').strip();finish=g.get('generation_finish_reason');correct=bool(output==target and finish=='learned_eos'and all(m['eventful']for m in call.mesh)and len(rows)==len(expected)and all(r.get('target')==r['winner'] for r in rows))
    from shared_stable_bridge import render
    results[sid]=dict(expected=target,expected_ids=expected,output=output,finish=finish,correct=correct,ticks=ticks,rows=rows,**render(call))
   require(c.chemistry.tick==tick and side_digest(br)==side and capture_bank(br.ro).digest()==bank and trace_pin(br.ro)==trace,'cached evaluation did not restore clock/source bank')
  stats=dict(hits=cache.hits,misses=cache.misses,bytes_written=cache.bytes_written,owner_sha=root,sidecar_sha=side)
 require(fast_pin(c)==root and side_digest(br)==side,'cached evaluation entire owner differs')
 return results,stats

def parity(ex,sids,*,max_tokens=1):
 root=pin(ex.core);side=side_digest(ex.bridge)
 try:digest=digest_parity(ex.core)
 except (ValueError,RuntimeError,TypeError)as e:
  require(pin(ex.core)==root and side_digest(ex.bridge)==side,'failed borrowed digest changed owner');digest=dict(exact=False,error=type(e).__name__+': '+str(e))
 a=time.monotonic();manual=ex.evaluate(sids,features_for=sids,max_tokens=max_tokens);t1=time.monotonic()-a
 if not digest['exact']:return dict(exact=False,per_source={},manual_seconds=t1,cached_seconds=0.,digest_parity=digest,cache_error='full/reference digest mismatch'),manual,None
 a=time.monotonic()
 try:cached,stats=evaluate_cached(ex,sids,features_for=sids,max_tokens=max_tokens);t2=time.monotonic()-a
 except (ValueError,RuntimeError)as e:
  require(pin(ex.core)==root and side_digest(ex.bridge)==side,'failed cache parity did not restore original owner')
  return dict(exact=False,per_source={},manual_seconds=t1,cached_seconds=time.monotonic()-a,digest_parity=digest,cache_error=type(e).__name__+': '+str(e)),manual,None
 fields=('output','finish','correct','ticks','rows','preparation','reads','mesh','transport')
 equal={sid:all(manual[sid][k]==cached[sid][k]for k in fields)for sid in sids}
 return dict(exact=all(equal.values()),per_source=equal,manual_seconds=t1,cached_seconds=t2,digest_parity=digest,cache=stats),manual,cached
