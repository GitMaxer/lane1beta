"""Verified previous physical trajectory experiment, with role-frame candidate scope.
Native raw sensory preparation stays untouched. Optional frame similarity is explicitly
experimental current-position evidence, not native retrieval reconstruction.
"""
import inspect,textwrap
from trajectory_live import trajectory_query
from position import score_position as native_score

def build_position():
    f=native_score;s=textwrap.dedent(inspect.getsource(f));a='query_match=float(torch.nn.functional.cosine_similarity(q,ref,dim=0))';assert s.count(a)==1
    s=s.replace('raw_diag,allow_lease=False):','raw_diag,allow_lease=False,frame_match=None):').replace(a,a+'\n    raw_query_match=query_match\n    if frame_match is not None:\n        if not isinstance(frame_match,(float,int)) or not math.isfinite(float(frame_match)) or not 0<float(frame_match)<=1.00001:return fail("invalid_frame_reference")\n        query_match=min(1.,float(frame_match))')
    s=s.replace('query_match=query_match,','query_match=query_match,raw_query_match=raw_query_match,frame_reference_used=frame_match is not None,')
    ns=dict(f.__globals__);exec(compile(s,'<wave19-frame-position>','exec'),ns);return ns['score_position']
frame_score=build_position()

def build():
    f=trajectory_query;s=textwrap.dedent(inspect.getsource(f));from witness import seal
    ns=dict(f.__globals__,frame_score=frame_score,seal=seal)
    def rep(a,b):
        nonlocal s
        assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
    rep('position_rows=None,extra_windows=0):','position_rows=None,extra_windows=0,frame_reference=False):')
    rep('cue=[];source=ref_code(c,hf,src)','cue=[];source=idx.source_code(c,hf,src) if hasattr(idx,"source_code") else ref_code(c,hf,src);proof_rows=[];prep_stats=[]')
    rep("proposed=idx.rank(source,hc,k=top);owner,reason=","actual_source=idx.source_code_for_history(c,hf,src,obs,phase['onset']) if hasattr(idx,'source_code_for_history') else source;proposed=idx.rank(actual_source,hc,k=top);owner,reason=")
    rep("else:obs.append(observe(c,hf,text))","else:obs.append(seal(observe(c,hf,text)))")
    rep("phase.update(name='source',onset=clock(c)+1);r=orig_p(*a,**kw);phase['name']='decoder';return r", "phase.update(name='source',onset=clock(c)+1);r=orig_p(*a,**kw);phase['name']='decoder';prep_stats.append(dict(query=sha(r[0]),poles=list(c.last_selected_ca3_pole_indices),tick=clock(c)));return r")
    rep("votes,head,meta=score_position(h,phase['lease'],position_rows or {},list(prefix),q,getattr(out,'predicted_next',None),raw[2],allow_lease=arm in ('position_lease','position_mix'))", "proof=idx.frame_proof(src,phase['lease']['eid'],obs,phase['onset']) if frame_reference and phase['lease'] is not None and hasattr(idx,'frame_proof') else None\n                proof_rows.append(dict(tick=clock(c),prefix=list(prefix),proof=proof))\n                votes,head,meta=frame_score(h,phase['lease'],position_rows or {},list(prefix),q,getattr(out,'predicted_next',None),raw[2],allow_lease=arm in ('position_lease','position_mix'),frame_match=proof['similarity'] if proof is not None else None)")
    rep("decoder=r.get('selected_decoder_decision_token_ids',[]))", "decoder=r.get('selected_decoder_decision_token_ids',[]),frame_reference=frame_reference,proof_rows=proof_rows,prep_stats=prep_stats,epistemic={k:r.get(k) for k in ('selected_surface_token_ids','selected_decoder_decision_token_ids','generation_finish_reason','token_evidence_trace','active_inference_clarification_triggered','generation_verification')})")
    rep('assert ids==list(loop.token_ids) and torch.equal(pred,lg)', 'assert ids==list(loop.token_ids) and torch.equal(pred,lg), (len(ids),len(loop.token_ids),list(pred.shape),list(lg.shape),float((pred-lg).abs().max()) if pred.shape==lg.shape and lg.numel() else None)')
    rep("assert len(trans)==n0+1 and sha(out.presented_input)==trans[-1]['post_sha']", "actual_trans=trans[n0:];presented_sha=sha(out.presented_input);matches=[i for i,z in enumerate(actual_trans) if z['post_sha']==presented_sha]\n        # Multi-source native query paths may use more than one transmission.\n        # Bind the actual presented motor vector to the observed final transmission; retain every observed call.\n        assert actual_trans and matches and matches[-1]==len(actual_trans)-1, (len(actual_trans),presented_sha,[z['post_sha'] for z in actual_trans])")
    rep("transmit=trans[-1],contexts=", "transmit=actual_trans[-1],transmissions=actual_trans,presented_match_count=len(matches),contexts=")
    import linecache
    linecache.cache['<wave19-real-role-scope>']=(len(s),None,s.splitlines(True),'<wave19-real-role-scope>')
    exec(compile(s,'<wave19-real-role-scope>','exec'),ns);return ns['trajectory_query']
role_query=build()
