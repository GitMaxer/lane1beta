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

from .cam_evaluation_lease import open_evaluation_lease

_SCOPE=ContextVar('cam_context_transport',default=None)


@dataclass(frozen=True)
class ContextTransport:
    mode:str='native'
    gain:float=0.
    def __post_init__(self):
        if self.mode not in ('native','residual','raw','mesh_residual','angle_control') or type(self.gain) not in (int,float) or not math.isfinite(self.gain) or not 0<=self.gain<=1 or (self.mode not in ('residual','mesh_residual','angle_control') and self.gain!=0):
            raise ValueError('Bounded explicit target-blind context transport required')


@dataclass(frozen=True)
class CaptureLimits:
    """Conservative retained tensor payload + per-operation temporary bounds.

    The accounting covers explicit trace tensor allocations, not the native
    owner's resident state, caller-retained reports, or backend allocator RSS.
    It rejects before allocating capture tensors instead of silently dropping
    evidence. No automatic compression, truncation or changed scores.
    """
    retained_cells: int = 16_777_216
    retained_bytes: int = 64 * 1024**2
    temporary_bytes: int = 32 * 1024**2
    ca3_calls: int = 4096
    ca3_calls_per_query: int = 128
    queries: int = 256
    rows: int = 4096
    frames_per_row: int = 512
    metadata_items: int = 1_000_000

    def __post_init__(self):
        maxima = dict(retained_cells=67_108_864, retained_bytes=256*1024**2,
                      temporary_bytes=64*1024**2, ca3_calls=4096,
                      ca3_calls_per_query=128, queries=256, rows=4096,
                      frames_per_row=512, metadata_items=1_000_000)
        for key, maximum in maxima.items():
            value = getattr(self,key)
            if type(value) is not int or not 1<=value<=maximum:
                raise ValueError(f'Invalid context capture limit: {key}')


class _CaptureBudget:
    def __init__(self, limits):
        self.limits=limits
        self.cells=0; self.bytes=0; self.metadata=0; self.ca3=0; self.temporary=0

    def reserve(self, specs=(), *, metadata=0, ca3=False, query_ca3=0):
        cells=sum(n for n,b in specs);size=sum(b for n,b in specs)
        # One explicit finite-mask/conversion/copy at a time; charge a
        # conservative bound on its extra materialized tensor payload before
        # retaining anything. No assertion about hidden backend workspace.
        temp=max((2*b+4*n for n,b in specs),default=0)
        if (self.cells+cells>self.limits.retained_cells
                or self.bytes+size>self.limits.retained_bytes
                or temp>self.limits.temporary_bytes
                or self.metadata+metadata>self.limits.metadata_items
                or (ca3 and (self.ca3>=self.limits.ca3_calls
                    or query_ca3>=self.limits.ca3_calls_per_query))):
            raise RuntimeError('Context capture budget exceeded before allocation')
        self.cells+=cells;self.bytes+=size;self.metadata+=metadata
        self.ca3+=int(ca3);self.temporary=max(self.temporary,temp)

    def report(self):
        return dict(retained_tensor_cells=self.cells,retained_tensor_bytes=self.bytes,
                    metadata_items=self.metadata,ca3_calls=self.ca3,
                    largest_temporary_payload_bound_bytes=self.temporary,
                    includes_native_owner_or_allocator_rss=False)


def _spec(x, *, converted=False):
    if (not isinstance(x,torch.Tensor) or x.layout!=torch.strided or x.is_complex()
            or x.is_quantized or (not converted and not x.is_floating_point())):
        raise ValueError('Context trace requires real strided native tensors')
    n=x.numel()
    return n,n*(4 if converted else x.element_size())


def _copy(x):
    # copy=True ensures CPU input is independently owned too. Finite checks are
    # now after the explicit budget admission and do not allocate on the GPU.
    y=x.detach().to(device='cpu',copy=True)
    if not bool(torch.isfinite(y).all()):
        raise ValueError('Context trace requires finite native tensors')
    return y


def _reserve(s, values=(), *, metadata=0, ca3=False, query_ca3=0, extra_specs=()):
    specs=tuple(_spec(x) for x in values)+tuple(extra_specs)
    s['budget'].reserve(specs,metadata=metadata,ca3=ca3,query_ca3=query_ca3)


def _detach(s,x):
    _reserve(s,(x,))
    return _copy(x)


def _frame_fields(frames, field):
    values=tuple(getattr(frame,field,None) for frame in frames)
    specs=tuple(_spec(v,converted=True) for v in values)
    if any(v.shape!=values[0].shape for v in values):
        raise ValueError('Context physical frame geometry mismatch')
    return values,(sum(n for n,b in specs),sum(b for n,b in specs))


def _stack_cpu(values, *, mask=False):
    # Admission for the full destination tensor has already occurred. Avoid
    # allocating all frame casts + stack on GPU before checking the limit.
    result=torch.empty((len(values),*values[0].shape),dtype=torch.float32,device='cpu')
    for i,value in enumerate(values):
        view=value.detach()
        result[i].copy_(view>=0 if mask else view)
    if not bool(torch.isfinite(result).all()):
        raise ValueError('Context trace requires finite physical tensors')
    return result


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


def _scope_state():
    holder=_SCOPE.get()
    if holder is None or not holder['lease'].active:return None
    return holder['state']


def _active(core):
    s=_scope_state()
    if s is None or s['core'] is not core:return None
    tx=s['lease'].transaction(core)
    if tx is None:return None
    if s['transaction'] is not tx:
        if s['pending'] is not None or s['ca3_pending'] is not None or s['capture_phase']=='query':
            raise RuntimeError('Incomplete context capture crossed a native evaluation transaction')
        # A top-level trial may gather several sequential independent cases,
        # but their distributions must never inherit an old query ledger.
        s['transaction']=tx;s['current']=None;s['capture_phase']='idle'
    return s


@contextmanager
def context_transport_trial(core,policy,*,limits=CaptureLimits()):
    prior=_SCOPE.get()
    if (type(policy) is not ContextTransport or type(limits) is not CaptureLimits
            or (prior is not None and prior['lease'].active)):
        raise ValueError('One immutable bounded context transport trial required')
    lease=open_evaluation_lease(core,'context_transport')
    s={'core':core,'policy':policy,'queries':[],'rows':[],'current':None,'pending':None,'ca3_calls':[],
       'capture_phase':'idle','lease':lease,'transaction':None,'ca3_pending':None,'budget':_CaptureBudget(limits)}
    # Context copies see a shared indirection. Revoke and clear its state on
    # every exit; the intentionally returned trace remains inspectable, but
    # retaining a stale Context no longer pins the trace or the receiver.
    holder={'lease':lease,'state':s}
    token=_SCOPE.set(holder)
    try:
        yield s
        if s['pending'] is not None or s['ca3_pending'] is not None or s['capture_phase']=='query':
            raise RuntimeError('Incomplete native context distribution/query trace')
    finally:
        lease.revoke()
        s['capture_usage']=s['budget'].report()
        holder['state']=None
        _SCOPE.reset(token)


def begin_query(core,q_raw,mode):
    s=_active(core)
    if s is None:return
    if (len(s['queries'])>=s['budget'].limits.queries or s['pending'] is not None
            or s['capture_phase']=='query'):raise RuntimeError('Context trace exceeds bounded query ledger')
    row=dict(query_index=len(s['queries']),raw=_detach(s,q_raw),native_mode=mode,ca3_calls=[])
    s['queries'].append(row);s['current']=row;s['capture_phase']='query'


def begin_ca3(readout):
    """Charge the actual native CA3 call before its computation, not only its
    later observation. No policy or capture is entered for the ordinary path.
    """
    s=_scope_state()
    if s is None or s['core'].dendritic_plateau_readout is not readout:return None
    s=_active(s['core'])
    if s is None:return None
    if s['ca3_pending'] is not None:raise RuntimeError('Incomplete prior native CA3 capture')
    query=s['current'] if s['capture_phase']=='query' else None
    count=len(query['ca3_calls']) if query is not None else 0
    s['budget'].reserve(ca3=True,query_ca3=count)
    handle=object();s['ca3_pending']=handle
    return handle


def capture_ca3(readout,q_raw,q_sdr,result,handle):
    if handle is None:return
    s=_scope_state()
    if s is None or s['core'].dendritic_plateau_readout is not readout:
        raise RuntimeError('Missing actual native CA3 capture owner')
    s=_active(s['core'])
    if s is None or s['ca3_pending'] is not handle:
        raise RuntimeError('Native CA3 capture does not match admitted call')
    pole,info=result
    if not isinstance(info,(tuple,list)) or len(info)>128:
        raise ValueError('Invalid bounded CA3 resonance ledger')
    query=s['current'] if s['capture_phase']=='query' else None
    values=(q_raw,pole) if q_sdr is None else (q_raw,q_sdr,pole)
    _reserve(s,values,metadata=len(info)+4)
    r=dict(input=_copy(q_raw),sdr=None if q_sdr is None else _copy(q_sdr),pole=_copy(pole),
           pole_index=int(getattr(readout,'last_top_pole_idx',-1)),resonance=float(getattr(readout,'last_top_pole_resonance',0.)),
           top_resonances=[float(x[0]) for x in info],phase=s['capture_phase'])
    if query is not None:query['ca3_calls'].append(r)
    else:s['ca3_calls'].append(r)
    s['ca3_pending']=None


def transport_poles(core,q_raw,poles,mode,use_ngrams):
    s=_active(core)
    if s is None:return poles
    r=s['current']
    if r is None or s['capture_phase']!='query' or not 1<=len(poles)<=16:raise RuntimeError('Missing actual retrieval query')
    indices=getattr(core,'last_selected_ca3_pole_indices',[])
    if len(indices)>16:raise ValueError('Invalid bounded selected pole inventory')
    _reserve(s,(*poles,*poles),metadata=len(indices))
    r['native_poles']=[_copy(p) for p in poles];r['selected_indices']=list(indices)
    r['selected_resonance']=float(getattr(core,'last_ca3_top1_resonance',0.))
    policy=s['policy'];reason='native'
    result=poles
    if policy.mode=='mesh_residual':reason='native_query_late_mesh_transport'
    elif policy.mode!='native':
        if len(poles)!=1 or mode!='native' or use_ngrams:reason='unsupported_multi_pole_or_mode'
        else:
            result=[tangent_transport(poles[0],q_raw.to(poles[0]),policy)]
            reason='transport' if not torch.equal(result[0],poles[0]) else 'unchanged_or_degenerate'
    r['transport_status']=reason;r['transported_poles']=[_copy(p) for p in result]
    return result


def capture_preparation(core,prep,chosen):
    """Observe the actual input of the preparation call, not just its answer pole."""
    s=_active(core)
    if s is None:return
    r=s['current']
    if r is None or 'actual_prep_input' in r or s['capture_phase']!='query':
        raise RuntimeError('Missing actual context preparation')
    _reserve(s,(prep,chosen))
    r.update(actual_prep_input=_copy(prep),chosen_answer_query=_copy(chosen),
             prep_tick_before=int(core.chemistry.tick))


def finish_query(core,q,poles):
    s=_active(core)
    if s is None:return
    if s['current'] is None or s['capture_phase']!='query' or not 1<=len(poles)<=16:
        raise RuntimeError('Missing query trace')
    _reserve(s,(q,*poles))
    s['current']['prepared_query']=_copy(q);s['current']['prepared_poles']=[_copy(p) for p in poles];s['capture_phase']='token'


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
    if cortical_learning is not False or include_auxiliary_heads is not False or s['pending'] is not None or len(s['rows'])>=s['budget'].limits.rows:
        raise RuntimeError('Context trace only admits actual read-only decoder distributions')
    vectors=dict(query=query,syntax_query=syntax_query,previous=previous,
                 readout=readout,episodic=episodic,tdr=tdr,ca3=ca3,
                 native_mesh_state=native_mesh_state,mesh_state=mesh_state,token_input=token_input)
    _reserve(s,tuple(vectors.values()),metadata=len(prefix))
    row=dict(query_index=-1 if s['current'] is None else s['current']['query_index'],position=int(pos),prefix=list(prefix),
             vectors={k:_copy(v) for k,v in vectors.items()})
    s['pending']=row


def finish_distribution(core,pos,prefix,tokens,logits,out):
    s=_active(core)
    if s is None:return
    row=s['pending'];loop=core.spiking_language_loop
    if len(tokens)>min(s['budget'].limits.retained_cells,65536) or len(prefix)>s['budget'].limits.metadata_items:
        raise RuntimeError('Context capture vocabulary/prefix exceeds budget')
    if row is None or row['position']!=pos or row['prefix']!=list(prefix) or list(tokens)!=list(loop.token_ids) or logits.shape!=(len(tokens),):
        raise ValueError('Trace does not match actual native full distribution')
    frames=out.zone_event_frames
    if not 1<=len(frames)<=s['budget'].limits.frames_per_row:
        raise RuntimeError('Context capture physical frame count exceeds budget')
    frames=tuple(frames);ticks=[f.tick_id for f in frames]
    if (ticks[-1]!=int(core.chemistry.tick) or type(ticks[0]) is not int
            or any(type(t) is not int or t!=ticks[0]+i for i,t in enumerate(ticks))):
        raise ValueError('Missing actual physical context trace')
    # Preflight shape and cell/byte limits over all outputs before any frame
    # cast, copy, stack, mask or finite check. A zero-input frame may have
    # recurrent activity; retain authentic final-source masks separately.
    fields=('spikes_by_zone','mesh_activity','mesh_final_source')
    if all(isinstance(getattr(f,'zone_afferents',None),torch.Tensor) for f in frames):
        fields+=('zone_afferents',)
    frame_values={};specs=[]
    for field in fields:
        values,spec=_frame_fields(frames,field)
        frame_values[field]=values;specs.append(spec)
    decoder=dict(features=loop.last_features,mesh_population_ticks=loop.last_mesh_population_ticks,
                 mesh_vector_bins=loop.last_mesh_vector_bins,logits=logits)
    _reserve(s,tuple(decoder.values()),metadata=len(ticks),extra_specs=specs)
    names={'spikes_by_zone':'source_spike_frames','mesh_activity':'raw_mesh_frames',
           'mesh_final_source':'fresh_source_mask','zone_afferents':'zone_afferents'}
    row['vectors'].update({names[field]:_stack_cpu(values,mask=field=='mesh_final_source')
                           for field,values in frame_values.items()})
    row['vectors'].update({key:_copy(value) for key,value in decoder.items()})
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
