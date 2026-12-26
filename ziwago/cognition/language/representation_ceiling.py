"""Read-only diagnostic of a native linear decoder on disjoint target pairs.

For columns with norm <= R and two input features a,b, the smaller of the
two opposing target margins is <= R*||a-b||. This is a necessary bound, not
a guarantee of learnability (nor a bound for unrestricted future features).
"""
from __future__ import annotations

import math
import torch


def _safe_row_norm(value):
    """FP64 row norm without a square-underflow/overflow false collision."""
    scale=value.abs().amax(dim=-1,keepdim=True)
    if not bool(torch.isfinite(scale).all()):
        raise ValueError('Unrepresentable decoder geometry difference')
    # Preserve the established ordinary FP64 reduction (including its bits).
    # Scale only rows in the extreme domain or where the ordinary norm lost
    # a finite nonzero value.
    norm=value.norm(dim=-1)
    s=scale.squeeze(-1)
    extreme=(s>0)&((s<1e-150)|(s>1e150)|~torch.isfinite(norm)|(norm==0))
    if bool(extreme.any()):
        scaled=value[extreme]/scale[extreme]
        norm[extreme]=scaled.norm(dim=-1)*s[extreme]
    if not bool(torch.isfinite(norm).all()):
        raise ValueError('Unrepresentable decoder geometry norm')
    return norm


@torch.no_grad()
def paired_margin_ceiling(a,b,w,ya,yb,*,required_margin=.1,column_norm_cap=1.):
    if (a.ndim!=2 or a.shape!=b.shape or not len(a) or not a.shape[1] or w.ndim!=2 or w.shape[0]!=a.shape[1]
            or any(t.device!=a.device for t in (b,w,ya,yb))
            or not all(t.is_floating_point() and bool(torch.isfinite(t).all()) for t in (a,b,w))
            or any(t.dtype!=torch.long or t.shape!=(len(a),) or bool(((t<0)|(t>=w.shape[1])).any()) for t in (ya,yb))
            or bool((ya==yb).any())
            or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in (required_margin,column_norm_cap))):
        raise ValueError('Explicit finite disjoint-target decoder feature pairs required')
    a,b=a.double(),b.double()
    # W can be 516 x 50,257. Select the needed columns before FP64
    # conversion: the calculation is identical, without a full FP64 copy.
    wa,wb=w.T[ya].double(),w.T[yb].double()
    exact=(a==b).all(dim=-1)
    distance=_safe_row_norm(a-b)
    margin_a=(a*(wa-wb)).sum(-1);margin_b=(b*(wb-wa)).sum(-1)
    actual_norm=torch.maximum(_safe_row_norm(wa),_safe_row_norm(wb))
    if (not bool(torch.isfinite(margin_a).all() and torch.isfinite(margin_b).all())
            or bool(((distance==0)&~exact).any())):
        raise ValueError('Unrepresentable decoder geometry margin or difference')
    # Report the *requested* cap even when source columns are smaller; the
    # cap is a hypothesis about future constrained optimization.
    if bool((actual_norm>column_norm_cap+1e-5).any()):
        raise ValueError('Source columns violate declared cap')
    ceiling=distance*column_norm_cap
    if not bool(torch.isfinite(ceiling).all()) or bool(((ceiling==0)&~exact).any()):
        raise ValueError('Unrepresentable decoder geometry margin bound')
    return {'pairs':len(a),'required_margin':required_margin,'column_norm_cap':column_norm_cap,
            'exact_feature_collisions':int(exact.sum()),
            'below_required_margin_bound':int((ceiling<required_margin).sum()),
            'rows':[{'distance':float(d),'margin_a':float(ma),'margin_b':float(mb),
                     'margin_upper_bound':float(c),'necessary_condition_met':bool(c>=required_margin)}
                    for d,ma,mb,c in zip(distance,margin_a,margin_b,ceiling)],
            'diagnosis_only':True,'sufficiency_claimed':False}


@torch.no_grad()
def diagnose_native_replay_pairs(core,batch,cases,capture_receipt,pairs,*,anchor_path,anchor_receipt,
                                 required_margin=.1,column_norm_cap=1.):
    """Use actual native F0 captures; contrast pairs are independently specified.

    Each pair names two position IDs from different prompts in the same scene
    family. Require a single independently acceptable next token on each
    canonical prefix, distinct non-EOS labels; unknown/ambiguous targets fail.
    Caller-attested paired semantics are not automatically certified here.
    """
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.organism.native_replay_capture import NativeReplayCase
    from ziwago.organism.trace_anchor import preflight_trace_anchor, _assert_current
    from ziwago.cortex.trace_frozen_replay import _payload,_prepare
    cases=tuple(cases);pairs=tuple(pairs)
    if (not cases or any(type(c) is not NativeReplayCase for c in cases)
        or capture_receipt.get('status')!='CAPTURED_NOT_ACCEPTED'
        or capture_receipt.get('cases_sha256')!=data_sha256([vars(c) for c in cases])
        or capture_receipt.get('batch_sha256')!=data_sha256(_payload(batch))
        or capture_receipt.get('anchor')!=anchor_receipt.get('anchor')):
        raise ValueError('Native replay identity mismatch')
    anchor=preflight_trace_anchor(core,anchor_path,anchor_receipt)
    if anchor.get('status')!='EXACT_ANCHOR_VERIFIED' or anchor.get('anchor')!=capture_receipt['anchor']:
        raise ValueError('Exact native replay recipient required')
    # Flat.encode_text can warm the shared BPE cache, which is protected
    # native runtime state. Prepare only token IDs under the transaction and
    # verify the exact anchor even when preparation raises.
    try:
        with core.evaluation_context():
            prepared=[]
            for c in cases:
                canonical=tuple(core.encode_text(c.response))
                if not canonical or core.eos_token_id in canonical:
                    raise ValueError('Native pair requires complete canonical content without EOS')
                alternatives=None
                if c.acceptable_responses is not None:
                    if (not isinstance(c.acceptable_responses,tuple) or
                            any(not isinstance(t,str) or not t.strip() for t in c.acceptable_responses)):
                        raise ValueError('Native pair requires explicit complete accepted responses')
                    alternatives=tuple(tuple(core.encode_text(t)) for t in c.acceptable_responses)
                    if canonical not in alternatives or any(not t or core.eos_token_id in t for t in alternatives):
                        raise ValueError('Native pair canonical content must belong to complete alternatives without EOS')
                prepared.append((c,canonical,alternatives))
    finally:
        _assert_current(core,anchor_receipt)

    try:
        # Reacquire the restored loop, rather than use a possibly stale reference.
        loop=core.spiking_language_loop;device=loop.w_projector.device
        reconstructed,targets,event,_,_=_prepare(batch,loop,device)
        # _prepare verifies the captured / reconstructed parity tolerance for the
        # F0 training contract, but its output is reconstructed. For an empirical
        # identity/distance claim use the separately captured native post-role
        # vector itself, projected through the original decoder axis exactly once
        # and cast as the actual native dot-product input.
        observed=loop.decoder_input(batch.captured_post_role.detach().to(device)).detach().to(loop.w_projector)
        reconstruction_delta=(observed.double()-reconstructed.to(loop.w_projector).double()).abs().amax()
        if not bool(torch.isfinite(reconstruction_delta)):
            raise ValueError('Unrepresentable observed/reconstructed decoder input difference')
        read=observed
        lookup={};positions={p:i for i,p in enumerate(batch.case_ids)};eos=core.eos_token_id
        for c,canonical,alternatives in prepared:
            for pos,target in enumerate(canonical):
                pid=f'{c.case_id}:{pos}'
                if pid not in positions:raise ValueError('Native pair target position missing')
                idx=positions[pid]
                if batch.family_ids[idx]!=c.family_id or int(batch.targets[idx])!=target:
                    raise ValueError('Native pair supervision mismatch')
                if alternatives is None:continue
                compatible=[a for a in alternatives if a[:pos]==canonical[:pos] and len(a)>=pos]
                next_ids={a[pos] if len(a)>pos else eos for a in compatible}
                if next_ids=={target} and target!=eos:
                    lookup[pid]=(idx,c)
        if (not pairs or any(not isinstance(p,tuple) or len(p)!=2 or any(not isinstance(x,str) or x not in lookup for x in p) for p in pairs)
                or len(set(tuple(sorted(p)) for p in pairs))!=len(pairs)):
            raise ValueError('Unique unambiguous non-EOS native pair positions required')
        selected=[];missing=[]
        for p,q in pairs:
            i,a=lookup[p];j,b=lookup[q]
            if a.case_id==b.case_id or a.prompt==b.prompt or a.family_id!=b.family_id or int(targets[i])==int(targets[j]):
                raise ValueError('Need distinct labels/prompts of a declared shared counterfactual family')
            if not bool(event[i] and event[j]):missing.append([p,q])
            else:selected.append((p,q,i,j))
        report={'status':'DIAGNOSTIC_NOT_ACCEPTED','requested_pairs':len(pairs),'eventless_pairs':missing,
                'batch_sha256':capture_receipt['batch_sha256'],'native_anchor':capture_receipt['anchor'],
                'pair_semantics':'caller-declared counterfactuals, complete independent alternatives checked',
                'geometry':None,'release_permitted':False,
                'source_restored_after_token_preparation':True,'actual_native_ticks':0,
                'geometry_feature_source':'captured_post_role_native_decoder_input',
                'max_abs_reconstructed_input_difference':float(reconstruction_delta),
                'source_restored':True}
        if selected:
            left=torch.tensor([p[2] for p in selected],dtype=torch.long,device=device)
            right=torch.tensor([p[3] for p in selected],dtype=torch.long,device=device)
            report['geometry']=paired_margin_ceiling(read[left],read[right],loop.w_projector,targets[left],targets[right],
                                                  required_margin=required_margin,column_norm_cap=column_norm_cap)
            for row,p in zip(report['geometry']['rows'],selected):
                row['position_ids']=list(p[:2])
        return report
    finally:
        _assert_current(core,anchor_receipt)
