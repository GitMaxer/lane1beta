"""Read-only native query transport and source-chain observer (no target path).

The raw lexical observation and actual retrieved pole are both native. A
bounded tangent residual preserves sensory distinctions suppressed by hard
attractor cleanup, without inserting token scores or external labels.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

_SCOPE=ContextVar('cam_context_transport',default=None)


@dataclass(frozen=True)
class ContextTransport:
    mode:str='native'
    gain:float=0.
    def __post_init__(self):
        if self.mode not in ('native','residual','raw','mesh_residual','angle_control') or type(self.gain) not in (int,float) or not math.isfinite(self.gain) or not 0<=self.gain<=1 or (self.mode not in ('residual','mesh_residual','angle_control') and self.gain!=0):
            raise ValueError('Bounded explicit target-blind context transport required')


def _detach(x):
    if not isinstance(x,torch.Tensor) or not x.is_floating_point() or not bool(torch.isfinite(x).all()):raise ValueError('Context trace requires real finite native tensors')
    return x.detach().cpu().clone()


def tangent_transport(native,raw,policy):
    if (type(policy) is not ContextTransport or not isinstance(native,torch.Tensor) or not isinstance(raw,torch.Tensor)
            or native.ndim!=1 or raw.shape!=native.shape or raw.dtype!=native.dtype or raw.device!=native.device
            or not native.is_floating_point() or not bool(torch.isfinite(native).all() and torch.isfinite(raw).all())):
        raise ValueError('Invalid native/raw cue geometry')
    if policy.mode=='native' or (policy.mode in ('residual','mesh_residual','angle_control') and policy.gain==0):return native
    if float(native.norm())<=1e-8 or float(raw.norm())<=1e-8:return native
    n=F.normalize(native,dim=0);u=F.normalize(raw,dim=0)
    if policy.mode=='raw':return u
    tangent=u-torch.dot(n,u)*n
    if policy.mode=='angle_control':
        radius=float(tangent.norm())
        if radius<=1e-8:return n
        # Same angle/radius, deterministic rolled tangent rather than true
        # sensory direction. No fitted or target-dependent rotation.
        for shift in range(1,len(n)):
            direction=tangent.roll(shift);direction=direction-torch.dot(direction,n)*n
            length=float(direction.norm())
            if length>1e-8:
                tangent=direction*(radius/length);break
        else:return native
    return F.normalize(n+policy.gain*tangent,dim=0)


def _active(core):
    s=_SCOPE.get()
    if s is None or s['core'] is not core:return None
    if int(getattr(core,'_evaluation_depth',0))<=0 or core.learning_enabled:
        raise RuntimeError('Context transport requires exact read-only native receiver')
    return s


@contextmanager
def context_transport_trial(core,policy):
    if type(policy) is not ContextTransport or _SCOPE.get() is not None:raise ValueError('One immutable context transport trial required')
    s={'core':core,'policy':policy,'queries':[],'rows':[],'current':None,'pending':None,'ca3_calls':[],'capture_phase':'idle'}
    token=_SCOPE.set(s)
    try:
        yield s
        if s['pending'] is not None:raise RuntimeError('Incomplete native context distribution trace')
    finally:_SCOPE.reset(token)


def begin_query(core,q_raw,mode):
    s=_active(core)
    if s is None:return
    if len(s['queries'])>=256 or s['pending'] is not None:raise RuntimeError('Context trace exceeds bounded query ledger')
    row=dict(query_index=len(s['queries']),raw=_detach(q_raw),native_mode=mode,ca3_calls=[])
    s['queries'].append(row);s['current']=row;s['capture_phase']='query'


def capture_ca3(readout,q_raw,q_sdr,result):
    s=_SCOPE.get()
    if s is None or s['core'].dendritic_plateau_readout is not readout:return
    _active(s['core']);pole,info=result
    r=dict(input=_detach(q_raw),sdr=None if q_sdr is None else _detach(q_sdr),pole=_detach(pole),
           pole_index=int(getattr(readout,'last_top_pole_idx',-1)),resonance=float(getattr(readout,'last_top_pole_resonance',0.)),
           top_resonances=[float(x[0]) for x in info],phase=s['capture_phase'])
    if s['capture_phase']=='query' and s['current'] is not None:s['current']['ca3_calls'].append(r)
    else:
        if len(s['ca3_calls'])>=4096:raise RuntimeError('Bounded CA3 trace exceeded')
        s['ca3_calls'].append(r)


def transport_poles(core,q_raw,poles,mode,use_ngrams):
    s=_active(core)
    if s is None:return poles
    r=s['current']
    if r is None or s['capture_phase']!='query' or not poles:raise RuntimeError('Missing actual retrieval query')
    r['native_poles']=[_detach(p) for p in poles];r['selected_indices']=list(getattr(core,'last_selected_ca3_pole_indices',[]))
    r['selected_resonance']=float(getattr(core,'last_ca3_top1_resonance',0.))
    policy=s['policy'];reason='native'
    result=poles
    if policy.mode=='mesh_residual':reason='native_query_late_mesh_transport'
    elif policy.mode!='native':
        if len(poles)!=1 or mode!='native' or use_ngrams:reason='unsupported_multi_pole_or_mode'
        else:
            result=[tangent_transport(poles[0],q_raw.to(poles[0]),policy)]
            reason='transport' if not torch.equal(result[0],poles[0]) else 'unchanged_or_degenerate'
    r['transport_status']=reason;r['transported_poles']=[_detach(p) for p in result]
    return result


def capture_preparation(core,prep,chosen):
    """Observe the actual input of the preparation call, not just its answer pole."""
    s=_active(core)
    if s is None:return
    r=s['current']
    if r is None or 'actual_prep_input' in r or s['capture_phase']!='query':
        raise RuntimeError('Missing actual context preparation')
    r.update(actual_prep_input=_detach(prep),chosen_answer_query=_detach(chosen),
             prep_tick_before=int(core.chemistry.tick))


def finish_query(core,q,poles):
    s=_active(core)
    if s is None:return
    if s['current'] is None:raise RuntimeError('Missing query trace')
    s['current']['prepared_query']=_detach(q);s['current']['prepared_poles']=[_detach(p) for p in poles];s['capture_phase']='token'


def transport_mesh(core,mesh_state,cortical_learning,include_auxiliary_heads):
    s=_active(core)
    if s is None or s['policy'].mode!='mesh_residual':return mesh_state
    if cortical_learning is not False or include_auxiliary_heads is not False or s['current'] is None:
        raise RuntimeError('Late context transport requires actual observed prompt and read-only Mesh')
    raw=s['current']['raw'].to(mesh_state)
    return tangent_transport(mesh_state,raw,s['policy'])


def capture_mesh_input(core,pos,prefix,*,query,syntax_query,previous,readout,episodic,tdr,ca3,native_mesh_state,mesh_state,token_input,cortical_learning,include_auxiliary_heads):
    s=_active(core)
    if s is None:return
    if cortical_learning is not False or include_auxiliary_heads is not False or s['pending'] is not None or len(s['rows'])>=4096:
        raise RuntimeError('Context trace only admits actual read-only decoder distributions')
    row=dict(query_index=-1 if s['current'] is None else s['current']['query_index'],position=int(pos),prefix=list(prefix),
             vectors={k:_detach(v) for k,v in dict(query=query,syntax_query=syntax_query,previous=previous,
                      readout=readout,episodic=episodic,tdr=tdr,ca3=ca3,native_mesh_state=native_mesh_state,mesh_state=mesh_state,token_input=token_input).items()})
    s['pending']=row


def finish_distribution(core,pos,prefix,tokens,logits,out):
    s=_active(core)
    if s is None:return
    row=s['pending'];loop=core.spiking_language_loop
    if row is None or row['position']!=pos or row['prefix']!=list(prefix) or list(tokens)!=list(loop.token_ids) or logits.shape!=(len(tokens),):
        raise ValueError('Trace does not match actual native full distribution')
    ticks=[f.tick_id for f in out.zone_event_frames]
    if not ticks or ticks!=list(range(ticks[0],int(core.chemistry.tick)+1)):raise ValueError('Missing actual physical context trace')
    frames=tuple(out.zone_event_frames)
    # Keep individual physical source and destination frames separate from the
    # decoder's pooled/gated representation. Optional native afferents remain
    # absent if physical capture did not expose them.
    raw_source=torch.stack([f.spikes_by_zone.detach().float() for f in frames]);raw_mesh=torch.stack([f.mesh_activity.detach().float() for f in frames])
    fresh=torch.stack([(f.mesh_final_source>=0).detach().float() for f in frames])
    row['vectors'].update(source_spike_frames=_detach(raw_source),raw_mesh_frames=_detach(raw_mesh),fresh_source_mask=_detach(fresh))
    if all(isinstance(getattr(f,'zone_afferents',None),torch.Tensor) for f in frames):
        row['vectors']['zone_afferents']=_detach(torch.stack([f.zone_afferents.detach().float() for f in frames]))
    row['vectors'].update(features=_detach(loop.last_features),mesh_population_ticks=_detach(loop.last_mesh_population_ticks),
                          mesh_vector_bins=_detach(loop.last_mesh_vector_bins),logits=_detach(logits))
    row.update(physical_tick_ids=ticks,eventful=bool(loop.last_spike_nonzero),winner_token_id=int(tokens[int(logits.argmax())]) if loop.last_spike_nonzero else None)
    s['rows'].append(row);s['pending']=None


def compare_vectors(a,b):
    """No fabricated cosine for missing/zero or unequal-shaped observations."""
    from ziwago.organism.trainer_handoff import data_sha256
    if a is None or b is None:return {'available':False,'reason':'missing'}
    if a.shape!=b.shape:return {'available':False,'reason':'different_geometry','shape_a':list(a.shape),'shape_b':list(b.shape)}
    x=a.double().reshape(-1);y=b.double().reshape(-1);nx=float(x.norm());ny=float(y.norm());delta=float((x-y).norm())
    return dict(available=True,identical=data_sha256(a)==data_sha256(b),sha_a=data_sha256(a),sha_b=data_sha256(b),norm_a=nx,norm_b=ny,
                l2=delta,cosine=float((x@y)/(nx*ny)) if nx>1e-12 and ny>1e-12 else None,
                normalized_l2=float((x/nx-y/ny).norm()) if nx>1e-12 and ny>1e-12 else None)


def compare_rows(a,b):
    return {k:compare_vectors(a['vectors'].get(k),b['vectors'].get(k)) for k in sorted(set(a['vectors'])|set(b['vectors']))}


def compare_query_rows(a,b):
    out={'raw':compare_vectors(a['raw'],b['raw']),'native_first_pole':compare_vectors(a['native_poles'][0],b['native_poles'][0]),
         'prepared_query':compare_vectors(a['prepared_query'],b['prepared_query']),
         'transport_status':[a['transport_status'],b['transport_status']], 'selected_pole_indices':[a['selected_indices'],b['selected_indices']],
         'selected_resonances':[a['selected_resonance'],b['selected_resonance']], 'ca3_calls':[len(a['ca3_calls']),len(b['ca3_calls'])]}
    if a['ca3_calls'] and b['ca3_calls']:
        x,y=a['ca3_calls'][0],b['ca3_calls'][0]
        out.update(ca3_input=compare_vectors(x['input'],y['input']),ca3_sdr=compare_vectors(x['sdr'],y['sdr']),ca3_output=compare_vectors(x['pole'],y['pole']),
                   ca3_selected_indices=[x['pole_index'],y['pole_index']],ca3_resonances=[x['resonance'],y['resonance']])
    return out
