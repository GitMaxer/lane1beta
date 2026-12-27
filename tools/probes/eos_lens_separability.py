"""Wave39: offline fixed-readout onset/stop decomposition and EOS lens bounds.

No native calls, training, slot edits, token bans or release. Inputs are
caller-attested exact post-axis observations and independently adjudicated
continuation/stop semantics. Mathematical FP64 score geometry, not raw native
argmax equivalence or free-prefix causal evidence.
"""
from __future__ import annotations

import math
import numpy as np


def _simplex(v):
    u=np.sort(v)[::-1]
    theta=(np.cumsum(u)-1)/np.arange(1,len(v)+1)
    j=np.flatnonzero(u>theta)[-1]
    p=np.maximum(v-theta[j],0.)
    return p/p.sum()


def _lens_support(g,w0,cap,radius):
    """Primal support point and independently valid split-support upper.

    For ANY q, g·w <= cap||g-q||+q·w0+radius||q|| on both balls.
    The both-active lens point supplies a useful q via approximate KKT normals;
    validity of the upper does not rely on exact normal decomposition.
    """
    ng=float(np.linalg.norm(g));a=float(np.linalg.norm(w0))
    if ng==0 or radius==0:
        point=w0.copy()
        q=g.copy() if radius==0 else np.zeros_like(g)
    else:
        u=g/ng
        pcap=cap*u;ptrust=w0+radius*u
        if np.linalg.norm(pcap-w0)<=radius:
            point=pcap;q=np.zeros_like(g)
        elif np.linalg.norm(ptrust)<=cap:
            point=ptrust;q=g.copy()
        elif a>0 and len(g)>1:
            axis=w0/a
            along=(cap*cap+a*a-radius*radius)/(2*a)
            h2=cap*cap-along*along
            perp=g-(g@axis)*axis;pn=float(np.linalg.norm(perp))
            if h2>=0 and pn>1e-14*ng:
                point=along*axis+math.sqrt(h2)*(perp/pn)
                normals=np.column_stack((point,point-w0))
                coeff=np.linalg.lstsq(normals,g,rcond=1e-12)[0]
                q=max(0.,float(coeff[1]))*(point-w0)
            else:
                point=w0.copy();q=np.zeros_like(g)
        else:
            point=w0.copy();q=np.zeros_like(g)
    # A numerical support point is only a primal witness if independently
    # inside BOTH balls. Back off toward an explicit feasible interior point.
    if radius>0:
        center=w0*(max(0.,a-radius/2)/a) if a else w0.copy()
        for k in range(14):
            if np.linalg.norm(point)<=cap and np.linalg.norm(point-w0)<=radius:
                break
            eps=min(1.,10.**(-12+k))
            point=(1-eps)*point+eps*center
        if np.linalg.norm(point)>cap or np.linalg.norm(point-w0)>radius:
            point=w0.copy()
    # With near-tangent/ill-conditioned normals, fall back to either single
    # ball. Any q remains safe in real arithmetic; avoid huge cancellation.
    candidates=[np.zeros_like(g),g]
    if np.isfinite(q).all() and np.linalg.norm(q)<=max(ng,1e-15)*1e6:
        candidates.append(q)
    def split(q):
        return cap*float(np.linalg.norm(g-q))+float(q@w0)+radius*float(np.linalg.norm(q))
    q=min(candidates,key=split)
    return point,float(split(q)),q,min(split(candidates[0]),split(candidates[1]))


def _bounds(A,b,w0,cap,radius,iterations):
    """Maximin residual bounds; every lambda upper and feasible w lower."""
    m,d=A.shape
    scale=max(1.,float(np.max(np.abs(b))),float(np.max(np.linalg.norm(A,axis=1)))*(cap+radius))
    guard=np.finfo(float).eps*128*(m+d+16)*scale*math.sqrt(d)
    lam=np.full(m,1./m)
    best_upper=None;best_single=None;best_lam=None;best_q=None
    best_point=w0.copy();best_lower=float(np.min(A@best_point-b))
    mean=w0.copy()
    for i in range(iterations+1):
        g=A.T@lam
        point,upper,q,single=_lens_support(g,w0,cap,radius)
        dual=upper-float(lam@b)
        single_dual=single-float(lam@b)
        # Independent split witness arithmetic scale, including cancellations.
        local_guard=guard+np.finfo(float).eps*128*(m+d+16)*(
            cap*np.linalg.norm(g-q)+abs(float(q@w0))+radius*np.linalg.norm(q))
        if best_upper is None or dual+local_guard<best_upper:
            best_upper=dual+local_guard;best_lam=lam.copy();best_q=q.copy()
        best_single=single_dual+guard if best_single is None else min(best_single,single_dual+guard)
        mean=mean+(point-mean)/(i+2.)
        for w in (point,mean):
            if np.linalg.norm(w)<=cap and np.linalg.norm(w-w0)<=radius:
                value=float(np.min(A@w-b))
                if value>best_lower:best_lower=value;best_point=w.copy()
        # Convex dual search is heuristic; exactness comes from the independently
        # materialized primal and split-support upper for each feasible lambda.
        lam=_simplex(lam-(A@point-b)/(scale*math.sqrt(i+1.)))
    lower=best_lower-guard
    if not math.isfinite(best_upper) or not math.isfinite(lower) or lower>best_upper:
        raise ValueError("inconsistent numerical EOS lens witness")
    return dict(lower=lower,upper=best_upper,separate_ball_upper=best_single,
                candidate_column=best_point.tolist(),candidate_norm=float(np.linalg.norm(best_point)),
                candidate_delta_norm=float(np.linalg.norm(best_point-w0)),
                dual_lambda=best_lam.tolist(),dual_split_q=best_q.tolist(),
                gap=best_upper-lower,numerical_guard_base=guard,
                interval_certificate=False)


def eos_lens_separability(features,projector,*,eos_column,labels,acceptable_content,
                          eventful,phase,position_ids,family_ids,protected,
                          anchor_sha256,capture_sha256,protocol_sha256,
                          column_norm_cap=1.,update_radius=.1,required_margin=.05,
                          max_protected_margin_drop=0.,iterations=128,chunk=2048,
                          independent_labels_declared=False):
    """Separate fixed-content failure from one-column EOS margin feasibility.

    STOP: x·w_e - max(other columns) >= required.
    CONTINUE: max(acceptable content) - x·w_e >= required, AND
              acceptable-vs-other-content margin independently >= required.
    UNKNOWN, no-event, or unproven protected rows cannot qualify a gate.
    """
    if independent_labels_declared is not True:
        raise ValueError("independent complete legal prefix semantics required")
    for sha in (anchor_sha256,capture_sha256,protocol_sha256):
        if not isinstance(sha,str) or len(sha)!=64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("explicit native anchor/capture/protocol identities required")
    x=np.asarray(features,dtype=np.float64);w=np.asarray(projector)
    if (x.ndim!=2 or w.ndim!=2 or x.shape[1]!=w.shape[0] or
            not 1<=len(x)<=4096 or not 1<=x.shape[1]<=1024 or
            not 2<=w.shape[1]<=100000 or w.size>60_000_000 or w.dtype.kind!='f'
            or not np.isfinite(x).all() or np.any(np.abs(x)>1e8)
            or type(eos_column) is not int or not 0<=eos_column<w.shape[1]):
        raise ValueError("bounded finite fixed-native decoder geometry required")
    if (type(chunk) is not int or not 1<=chunk<=8192 or type(iterations) is not int or not 0<=iterations<=1024
            or any(type(v) not in (int,float) or not math.isfinite(v) for v in
                   (column_norm_cap,update_radius,required_margin,max_protected_margin_drop))
            or not 1e-8<=column_norm_cap<=1e4 or not 0<=update_radius<=1e4
            or not 1e-8<=required_margin<=1e8 or not 0<=max_protected_margin_drop<=1e8):
        raise ValueError("explicit bounded column/trust/margin controls required")
    w0=np.asarray(w[:,eos_column],dtype=np.float64)
    if not np.isfinite(w0).all() or np.linalg.norm(w0)>column_norm_cap:
        raise ValueError("source EOS outside declared ideal column ball")
    lab=list(labels);ph=list(phase);ids=list(position_ids);fam=list(family_ids)
    ev=np.asarray(eventful);prot=np.asarray(protected)
    legal=list(acceptable_content);N=len(x)
    if (any(len(v)!=N for v in (lab,ph,ids,fam,legal)) or ev.shape!=(N,) or prot.shape!=(N,)
            or ev.dtype!=np.bool_ or prot.dtype!=np.bool_ or len(set(ids))!=N
            or any(not isinstance(v,str) or not v for v in ids+fam)
            or any(v not in ('STOP','CONTINUE','UNKNOWN') for v in lab)
            or any(v not in ('onset','continuation','stop') for v in ph)):
        raise ValueError("unique fixed-prefix identities and explicit semantic/event labels required")
    for l,a in zip(lab,legal):
        if (not isinstance(a,(list,tuple)) or len(a)>128 or len(set(a))!=len(a)
                or any(type(c) is not int or c==eos_column or not 0<=c<w.shape[1] for c in a)
                or (l=='CONTINUE')!=bool(a)):
            raise ValueError("complete accepted non-EOS columns required only for definite continuation")
    lab=np.asarray(lab);ph=np.asarray(ph);known=(lab!='UNKNOWN')&ev
    steps=min(chunk,max(1,2_000_000//N))
    best_non=np.full(N,-np.inf);best_good=best_non.copy();best_bad=best_non.copy()
    max_weight_abs=0.
    accepted_by_block={}
    for i,a in enumerate(legal):
        for c in a:accepted_by_block.setdefault(c//steps,[]).append((i,c))
    # Every actual vocabulary column gets a block; no sampled competitors.
    for block,start in enumerate(range(0,w.shape[1],steps)):
        end=min(start+steps,w.shape[1]);part=np.asarray(w[:,start:end],dtype=np.float64)
        if not np.isfinite(part).all() or np.any(np.abs(part)>1e8):
            raise ValueError("nonfinite or unbounded vocabulary column")
        max_weight_abs=max(max_weight_abs,float(np.abs(part).max()))
        z=x@part
        if start<=eos_column<end:z[:,eos_column-start]=-np.inf
        best_non=np.maximum(best_non,z.max(1))
        accepted=accepted_by_block.get(block)
        if accepted:
            rows,cols=np.asarray(accepted,dtype=np.intp).T;cols=cols-start
            np.maximum.at(best_good,rows,z[rows,cols]);z[rows,cols]=-np.inf
        best_bad=np.maximum(best_bad,z.max(1))
    eos=x@w0
    cont=(lab=='CONTINUE')&ev;stop=(lab=='STOP')&ev
    margin=np.zeros(N);margin[cont]=best_good[cont]-eos[cont];margin[stop]=eos[stop]-best_non[stop]
    content=np.full(N,np.inf);content[cont]=best_good[cont]-best_bad[cont]
    baseline=margin.copy();baseline[cont]=np.minimum(margin[cont],content[cont])
    # Coarse scale-aware numerical uncertainty guard for FP64 ideal geometry.
    # This is not interval arithmetic nor a native score parity guarantee.
    score_guard=np.finfo(float).eps*128*(x.shape[1]+16)*np.maximum(
        1.,np.linalg.norm(x,axis=1)*max_weight_abs*math.sqrt(x.shape[1]))
    unproven=prot&(~known|(baseline<=score_guard))
    req=np.full(N,required_margin)
    proved=prot&~unproven;req[proved]=np.maximum(req[proved],baseline[proved]-max_protected_margin_drop)
    blockers=cont&(content+score_guard<req)
    uncertain=cont&~blockers&(content-score_guard<req)
    def names(mask):return [ids[i] for i in np.flatnonzero(mask)]
    rows=[]
    for i in range(N):
        rows.append(dict(position_id=ids[i],family_id=fam[i],label=lab[i],phase=ph[i],
            eventful=bool(ev[i]),protected=bool(prot[i]),
            eos_margin=float(margin[i]) if known[i] else None,
            content_margin=float(content[i]) if cont[i] and math.isfinite(content[i]) else None,
            no_nonacceptable_content_competitor=bool(cont[i] and np.isposinf(content[i])),
            content_only_blocker=bool(blockers[i]),content_margin_uncertain=bool(uncertain[i]),
            score_numerical_guard=float(score_guard[i]),required_margin=float(req[i]) if known[i] else None))
    result=dict(status=None,anchor_sha256=anchor_sha256,capture_sha256=capture_sha256,
        protocol_sha256=protocol_sha256,positions=N,observed_stop=int(stop.sum()),
        observed_continue=int(cont.sum()),observed_onset=int((cont&(ph=='onset')).sum()),
        eventless_positions=int((~ev).sum()),unknown_positions=int((lab=='UNKNOWN').sum()),
        content_only_blockers=names(blockers),content_margin_uncertain=names(uncertain),
        unproven_protected_baselines=names(unproven),
        rows=rows,lens=None,native_score_parity_verified=False,
        fixed_feature_mathematical_geometry=True,live_retention_verified=False,
        native_transfer_claimed=False,release_permitted=False)
    if unproven.any():
        result['status']='PROTECTED_BASELINE_UNPROVEN'
        return result
    if not stop.any() or not cont.any():
        result['status']='INSUFFICIENT_OBSERVED_STOP_OR_CONTINUE'
        return result
    A=x[known].copy();A[cont[known]]*=-1
    threshold=np.where(lab=='STOP',best_non,-best_good)
    b=(threshold+req)[known]
    # The computed fixed-column thresholds also carry numerical uncertainty.
    # Expand reported bounds independently of the optimizer's selected lambda.
    lens=_bounds(A,b,w0,column_norm_cap,update_radius,iterations)
    threshold_guard=float(score_guard[known].max())
    lens['fixed_threshold_numerical_guard']=threshold_guard
    lens['lower']-=threshold_guard;lens['upper']+=threshold_guard
    lens['separate_ball_upper']+=threshold_guard;lens['gap']=lens['upper']-lens['lower']
    result['lens']=lens
    result['lens']['constraint_position_ids']=names(known)
    if blockers.any():result['status']='FIXED_CONTENT_MARGIN_BLOCKED'
    elif result['lens']['upper']<0:result['status']='EOS_ONLY_LENS_INFEASIBLE_NUMERICALLY'
    elif result['lens']['lower']>=0 and not uncertain.any():result['status']='EOS_ONLY_RELAXED_MARGIN_WITNESS'
    else:result['status']='INCONCLUSIVE_NUMERICAL_GAP'
    return result


def diagnose_native_eos_lens(core,batch,cases,receipt,*,anchor_path,anchor_receipt,
                             protected_case_ids=(),**kwargs):
    """Read-only bridge from existing exact native capture; no new native ticks.

    Canonical teacher-prefix observations only. Alternative annotations label
    allowed NEXT columns at that observed prefix, never synthesize later
    alternative trajectories. Structural destination support is required.
    """
    import torch
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.organism.native_replay_capture import NativeReplayCase
    from ziwago.organism.native_legal_sequence import _PROTOCOL
    from ziwago.organism.trace_anchor import preflight_trace_anchor,_assert_current
    from ziwago.cortex.trace_frozen_replay import _payload,_prepare
    cases=tuple(cases);protected_case_ids=tuple(protected_case_ids)
    if (not cases or any(type(c) is not NativeReplayCase for c in cases)
            or any(not isinstance(v,str) or not v.strip() for c in cases for v in (c.case_id,c.family_id,c.prompt,c.response))
            or len({c.case_id for c in cases})!=len(cases)
            or len(set(protected_case_ids))!=len(protected_case_ids)
            or not set(protected_case_ids)<={c.case_id for c in cases}
            or not isinstance(receipt,dict) or receipt.get('status')!='CAPTURED_NOT_ACCEPTED'
            or receipt.get('anchor')!=anchor_receipt.get('anchor')
            or receipt.get('source_restored') is not True or receipt.get('no_live_learning') is not True
            or receipt.get('capture_protocol')!=_PROTOCOL
            or receipt.get('structural_destination_support_checked') is not True
            or receipt.get('cases_sha256')!=data_sha256([vars(c) for c in cases])
            or receipt.get('batch_sha256')!=data_sha256(_payload(batch))
            or receipt.get('case_count')!=len(cases) or receipt.get('positions')!=len(batch.case_ids)):
        raise ValueError("Exact captured prefix evidence and explicit protected case IDs required")
    proof=preflight_trace_anchor(core,anchor_path,anchor_receipt)
    if proof.get('status')!='EXACT_ANCHOR_VERIFIED' or proof.get('anchor')!=receipt['anchor']:
        raise ValueError("Exact native EOS diagnostic recipient required")
    try:
        with core.evaluation_context():
            encoded=[]
            for c in cases:
                ans=tuple(core.encode_text(c.response))
                if c.acceptable_responses is None:alts=None
                else:
                    if (not isinstance(c.acceptable_responses,tuple) or
                            any(not isinstance(a,str) or not a.strip() for a in c.acceptable_responses)):
                        raise ValueError("Independently accepted complete sequences required")
                    alts=tuple(tuple(core.encode_text(a)) for a in c.acceptable_responses)
                encoded.append((ans,alts))
    finally:
        _assert_current(core,anchor_receipt)
    try:
        loop=core.spiking_language_loop;mapping=loop.token_to_col;eos=core.eos_token_id
        if eos not in mapping:raise ValueError("Registered native EOS required")
        with torch.no_grad(),torch.autocast(device_type=loop.w_projector.device.type,enabled=False):
            _read,y,event,_,_=_prepare(batch,loop,loop.w_projector.device)
            read=loop.decoder_input(batch.captured_post_role.detach().to(loop.w_projector.device)).detach().to(loop.w_projector)
        targets=y.cpu().tolist();events=event.cpu().tolist()
        labels=[];legal=[];phase=[];protected=[];offset=0
        cr=receipt.get('case_receipts')
        if not isinstance(cr,list) or len(cr)!=len(cases):
            raise ValueError("Complete measured native case receipts required")
        base_tick=proof['anchor']['physical_tick'];total_ticks=0
        def valid(seq):
            return bool(seq) and eos not in seq and all(type(t) is int and t in mapping for t in seq)
        for c,(ans,alts),case_r in zip(cases,encoded,cr):
            if (not valid(ans) or (alts is not None and
                    (ans not in alts or any(not valid(a) for a in alts)))):
                raise ValueError("Complete registered acceptable sequences required")
            if (not isinstance(case_r,dict) or case_r.get('case_id')!=c.case_id
                    or case_r.get('response_positions')!=len(ans)+1
                    or type(case_r.get('physical_ticks')) is not int or case_r['physical_ticks']<=0
                    or not isinstance(case_r.get('content'),list) or len(case_r['content'])!=len(ans)
                    or not isinstance(case_r.get('termination'),dict)):
                raise ValueError("Invalid measured native case receipt")
            all_ticks=[];event_count=0
            for i,tok in enumerate(ans+(eos,)):
                if (offset>=len(batch.case_ids) or batch.case_ids[offset]!=f'{c.case_id}:{i}'
                        or batch.family_ids[offset]!=c.family_id or targets[offset]!=mapping[tok]):
                    raise ValueError("Native EOS position/target/family mismatch")
                score=case_r['content'][i] if i<len(ans) else case_r['termination']
                key='gold_token_id' if i<len(ans) else 'target_token'
                ticks=batch.tick_ids[offset][batch.tick_ids[offset]>=0].tolist()
                if (not isinstance(score,dict) or score.get(key)!=tok
                        or score.get('mesh_event_available',score.get('decision_available')) is not events[offset]
                        or tuple(score.get('physical_tick_ids',()))!=tuple(ticks)):
                    raise ValueError("Native EOS measured position receipt mismatch")
                all_ticks.extend(ticks);event_count+=int(events[offset])
                prefix=ans[:i]
                possible=set() if alts is None else {a[i] if len(a)>i else eos for a in alts
                        if len(a)>=i and a[:i]==prefix}
                label='STOP' if possible=={eos} else 'CONTINUE' if possible and eos not in possible else 'UNKNOWN'
                labels.append(label);legal.append(sorted(mapping[t] for t in possible) if label=='CONTINUE' else [])
                phase.append('stop' if i==len(ans) else 'onset' if i==0 else 'continuation')
                protected.append(c.case_id in protected_case_ids);offset+=1
            if (not all_ticks or all_ticks[0]<=base_tick or all_ticks[-1]!=base_tick+case_r['physical_ticks']
                    or all_ticks!=list(range(all_ticks[0],all_ticks[-1]+1)) or event_count!=case_r.get('eventful')):
                raise ValueError("Native EOS trajectory clock or event denominator mismatch")
            total_ticks+=case_r['physical_ticks']
        if (offset!=len(batch.case_ids) or sum(events)!=receipt.get('eventful_positions')
                or total_ticks!=receipt.get('physical_ticks_including_prefill')):
            raise ValueError("Native EOS unexpected or incomplete positions")
        # FP64 mathematical score geometry on actual captured/native-dtype
        # input; no claim bitwise equality to native FP32 GEMM or rollout.
        result=eos_lens_separability(read.double().cpu().numpy(),loop.w_projector.detach().double().cpu().numpy(),
            eos_column=mapping[eos],labels=labels,acceptable_content=legal,eventful=events,
            phase=phase,position_ids=batch.case_ids,family_ids=batch.family_ids,protected=protected,
            anchor_sha256=proof['anchor']['runtime_sha256'],capture_sha256=receipt['batch_sha256'],
            protocol_sha256=data_sha256(_PROTOCOL),independent_labels_declared=True,**kwargs)
        result.update(native_read_source='captured_post_role_native_decoder_input',
                      actual_native_ticks=0,source_restored=True,teacher_prefix_only=True)
        return result
    finally:
        _assert_current(core,anchor_receipt)
