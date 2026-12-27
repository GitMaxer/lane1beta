"""Read-only adapters to exact current CA3 and SLL owners.

The caller supplies snapshot identity and captures; this module never changes
runtime attributes, advances ticks, writes weights or selects a surface token.
"""
from __future__ import annotations
from collections.abc import Mapping
import hashlib
import numpy as np
import torch
from .memory import constrained_ca3_delta
from .frontier import candidate_frontier


def _identity(value,name):
    if not isinstance(value,str) or not value:
        raise ValueError(f'{name} must identify the caller capture')
    return value


@torch.no_grad()
def preview_ca3_native(hippocampus,cue,target,protected,*,snapshot_id,**options):
    """Use exactly the owner's current bipolar population encoding."""
    _identity(snapshot_id,'snapshot_id')
    if not isinstance(protected,(list,tuple)): raise ValueError('explicit protected samples required')
    encoded=[]
    for item in (cue,target,*protected):
        if not hippocampus._has_informative_ca3_pattern(item):
            raise ValueError('uninformative native CA3 population')
        hippocampus._check_ca3_write_population(item)
        if item.device!=hippocampus.w_ca3_assoc.device: raise ValueError('CA3 device mismatch')
        encoded.append(hippocampus._binarize(item).detach().cpu().double().numpy())
    W=hippocampus.w_ca3_assoc.detach().cpu().double().numpy().copy()
    a=np.stack(encoded[2:]) if protected else np.empty((0,W.shape[1]))
    report=constrained_ca3_delta(W,*encoded[:2],a,**options)
    report.update({'snapshot_id':snapshot_id,'owner':'Hippocampus.w_ca3_assoc',
                   'release_permitted':False,'native_write_performed':False,
                   'claim':'linear association proposal only, not recurrent CA3 recall'})
    return report


def observed_ancestry(context):
    """Do not infer independence from missing data or pole numeric IDs."""
    if not isinstance(context,Mapping): raise ValueError('context must be mapping')
    raw=context.get('episodic_mesh_provenance',{})
    ids=raw.get('mesh_source_episode_ids',()) if isinstance(raw,Mapping) else ()
    accepted=tuple(sorted({x for x in ids if type(x) in (str,int) and str(x)},
                          key=lambda x:(type(x).__name__,str(x))))
    sources={name:{'status':'unobserved','episode_ids':()} for name in ('readout','tdr','ca3','episodic')}
    if accepted:
        sources['episodic']={'status':'observed_direct_episode_ids','episode_ids':accepted}
    measured=context.get('research_source_ancestry')
    report={'sources':sources,'complete':False,'gate_applied':False,
            'execution_permitted':False,'reason':'full cross-source ancestry not attested'}
    if isinstance(measured,Mapping) and measured.get('status')=='partial_observed':
        sources['episodic']={'status':'observed_retained_vote_owners',
                             'episode_ids':tuple(measured['episodic_owner_ids'])}
        sources['tdr']={'status':'observed_partial_pool_c_rank_support',
                        'episode_ids':tuple(measured['tdr_pool_c_owner_ids'])}
        report['shared_owner_ids']=tuple(measured['shared_owner_ids'])
        report['pre_intervention']=bool(measured['pre_intervention'])
    return report


@torch.no_grad()
def shadow_sll_frontier(loop,token_ids,scored_logits,*,snapshot_id,bits=8):
    """Compare reference frontier against the real score vector, never replace it."""
    _identity(snapshot_id,'snapshot_id')
    if not bool(getattr(loop,'last_spike_nonzero',False)):
        return {'status':'no_mesh_event','snapshot_id':snapshot_id,'execution_permitted':False}
    ids=list(token_ids)
    if ids!=list(loop.token_ids) or not ids or not isinstance(scored_logits,torch.Tensor) or scored_logits.shape!=(len(ids),):
        raise ValueError('full ordered scored vocabulary is required')
    w=loop.w_projector.detach()
    features=loop.last_features.detach()
    if not bool(torch.isfinite(scored_logits).all()): raise ValueError('nonfinite native score')
    read=loop.decoder_input(features).to(w)
    expected=(read@w).to(features)
    if not torch.equal(expected,scored_logits):
        return {'status':'native_score_contract_mismatch','snapshot_id':snapshot_id,
                'execution_permitted':False}
    result=candidate_frontier(w.T.cpu().double().numpy(),read.cpu().double().numpy(),bits=bits)
    native=int(scored_logits.argmax().item())
    return {'status':'shadow_measured','snapshot_id':snapshot_id,
            'architecture_id':str(loop.architecture_id),'source_dtype':str(w.dtype),'source_device':str(w.device),
            'bits':bits,'full_vocab':len(ids),'candidate_count':result['candidate_count'],
            'reference_winner_matches_native':result['winner_index']==native,
            'native_winner_inside_frontier':bool(native in result['candidates']),
            'reference_oracle_match':result['oracle_match'],
            'weight_sha256_fp64':result['weight_sha256'],
            'source_token_order_sha256':hashlib.sha256(repr(ids).encode()).hexdigest(),
            'native_winner_index':native,'no_runtime_shortcut':True,'release_permitted':False,
            'execution_permitted':False}


def validate_cue_control(control):
    """Fixed label-free experimental arms; arbitrary answer vectors forbidden."""
    if (not isinstance(control,tuple) or len(control)!=2
            or any(not isinstance(value,str) for value in control)
            or control[0] not in ('readout','episodic','tdr','ca3')
            or control[1] not in ('sham','duplicate','rotate')):
        raise ValueError('invalid fixed research cue control')
    return control


def controlled_cue(cue, arm):
    """Return original contribution(s), or equal-norm coordinate rotation.

    No gold target, source substitution, role label or output token is read.
    An invariant rotation or zero cue is explicitly marked noninformative.
    """
    if arm not in ('sham','duplicate','rotate'):
        raise ValueError('unknown control arm')
    if not isinstance(cue,torch.Tensor) or cue.ndim!=1 or not cue.is_floating_point() or not bool(torch.isfinite(cue).all()):
        raise ValueError('invalid cue')
    norm=float(cue.norm())
    if not norm:
        return (cue,),{'status':'source_unavailable','applied':False,'original_norm':norm,'controlled_norm':norm}
    if arm=='rotate':
        shifted=torch.roll(cue,1)
        if torch.equal(shifted,cue):
            return (cue,),{'status':'rotation_invariant','applied':False,'original_norm':norm,'controlled_norm':norm}
        return (shifted,),{'status':'controlled','applied':True,'original_norm':norm,'controlled_norm':float(shifted.norm())}
    return ((cue,cue) if arm=='duplicate' else (cue,)),{
        'status':'controlled','applied':True,'original_norm':norm,
        'controlled_norm':norm,'duplicate_count':2 if arm=='duplicate' else 1}


@torch.no_grad()
def preview_dg_geometry(hippocampus,ec_input,*,snapshot_id):
    """Observe actual EC->DG->CA3 feedforward geometry; no usage debit.

    This measures address separation, not semantic identity, recurrent recall
    or a new biological write. Only caller captured EC inputs are consumed.
    """
    _identity(snapshot_id,'snapshot_id')
    native=hippocampus._prepare_waking_ec(ec_input)
    ec=hippocampus.encode_ec(native)
    dg=hippocampus.dg_code(ec,track_usage=False)
    feed=torch.relu(hippocampus.dg_to_ca3_sparse(dg))
    code=torch.stack([hippocampus._binarize(row) for row in feed])
    informative=[hippocampus._has_informative_ca3_pattern(row) for row in feed]
    def cosine(rows):
        a=rows.detach().cpu().double()
        norms=a.norm(dim=1); observed=norms>0
        if not bool(observed.all()): return None
        a=a/norms[:,None]
        return (a@a.T).numpy()
    dg_unique=len({tuple(row.tolist()) for row in dg.detach().cpu()})
    ca3_unique=len({tuple(row.tolist()) for row,valid in zip(code.detach().cpu(),informative) if valid})
    return {'snapshot_id':snapshot_id,'observations':len(ec),'dg_unique':dg_unique,
            'informative_ca3_unique':ca3_unique,'uninformative_ca3':informative.count(False),
            'ec_cosine':cosine(ec),'dg_cosine':cosine(dg),'ca3_cosine':cosine(code) if all(informative) else None,
            'execution_permitted':False,'release_permitted':False}


def measured_pool_c_ancestry(meta,tdr_report,episodic_trace,tdr_trace,*,operated_source=None):
    """Trace max-vote owners through actual retained pool-C ranks and cues.

    This establishes *partial common origin*, not independence, reliability,
    complete ancestry or a causal effect on native speech. Rotation/duplicate
    controls retain pre-intervention provenance; report that explicitly.
    """
    diag=meta.get('retrieval_diagnostics',{}) if isinstance(meta,Mapping) else {}
    owners=diag.get('vote_owner_episode_ids',{}) if isinstance(diag,Mapping) else {}
    tdr_report=tdr_report if isinstance(tdr_report,Mapping) else {}
    c_support=tdr_report.get('pool_c_rank_contributions',{})
    known=diag.get('vote_owner_episode_ids') is not None
    def from_tokens(tokens):
        return sorted({eid for token in tokens for eid in owners.get(token,())
                       if type(eid) is int and eid>=0})
    ep_tokens=episodic_trace.get('used_token_ids',[]) if episodic_trace.get('context_nonzero') else []
    tdr_tokens=tdr_trace.get('used_token_ids',[]) if tdr_trace.get('context_nonzero') else []
    retained_c=[token for token in tdr_tokens if c_support.get(token,0)>0]
    ep_origins=from_tokens(ep_tokens)
    tdr_origins=from_tokens(retained_c)
    from .shared_cues import shared_rank_mass
    mass=shared_rank_mass(owners,c_support,tdr_report.get('context_scores',{}),episodic_trace,tdr_trace)
    return {'status':'partial_observed' if known else 'unobserved_vote_owners',
            'shared_rank_mass':mass,
            'episodic_owner_ids':ep_origins,'tdr_pool_c_owner_ids':tdr_origins,
            'shared_owner_ids':sorted(set(ep_origins)&set(tdr_origins)),
            'episodic_used_token_count':len(ep_tokens),'tdr_used_token_count':len(tdr_tokens),
            'tdr_pool_c_used_token_count':len(retained_c),
            'readout_ancestry':'unobserved','ca3_ancestry':'unobserved',
            'pre_intervention':operated_source is not None,'complete':False,
            'gate_applied':False,'execution_permitted':False}
