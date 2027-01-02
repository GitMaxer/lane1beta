"""Bounded registered-weight diagnostic vs existing canonical runtime export.

No snapshot restore, tensor mutation, training, activation, or native tick.
Exact canonical export equality is defined by the existing stock export
coverage, not all process state or an independently authenticated clock cut.
The compact inventory is exactly trainer_handoff's registered owner weights;
it is NOT all native weights/state, or an approximation to the full digest.
"""
from dataclasses import dataclass,field
import random
import torch
from ziwago.organism.trainer_handoff import (_quiescent,_tick,_require_disjoint_owner_storage,data_sha256,HandoffError)
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint


@dataclass(frozen=True)
class WeightSlot:
    path:str
    shape:tuple
    dtype:str
    logical_bytes:int


@dataclass(frozen=True)
class RegisteredWeightPin:
    status:str
    slots:tuple
    logical_bytes:int
    byte_budget:int
    weight_sha:str|None
    coverage:str='registered_trainer_owner_weights_only'
    full_weight_equivalence:bool=field(default=False,init=False)
    runtime_equivalence:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class RuntimeExportPin:
    status:str
    export_version:int|None
    runtime_sha:str|None
    tick_label:int|None
    coverage:str='stock_canonical_export_only_with_declared_exclusions'
    physical_clock_authenticated:bool=field(default=False,init=False)
    full_process_equivalence:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


def _inventory(owner):
    """Same actual tensor owners as stock _require_native_owner_storage.

    Deliberately avoids `_module`, which constructs cloned constraint masks
    for training. No tensors copied or scanned by this metadata step.
    """
    cortex=owner.moe_cortex;columns=cortex.columns
    if not 1<=len(columns)<=256 or cortex.n_columns!=len(columns):raise ValueError('bounded actual registered cortical inventory')
    items={f'cortex/{i}/{name}':getattr(col,name).w_slow for i,col in enumerate(columns)for name in ('w_ff','w_fb','w_rec')}
    mesh=cortex.synaptic_mesh
    items.update({f'mesh/{name}':getattr(mesh,name)for name in ('zone_connection_weights','recurrent_connection_weights')})
    items['decoder_sll/w_projector']=owner.spiking_language_loop.w_projector
    if any(not isinstance(v,torch.Tensor)or v.layout!=torch.strided or v.is_quantized for v in items.values()):raise ValueError('actual dense registered owner tensors required')
    _require_disjoint_owner_storage(items)
    return items


def registered_weight_pin(owner,*,max_bytes=16<<20):
    """Hash exact selected data with bounded host chunks and hard total scan cap.

    Caller owns exclusive quiescent state, including RNG/cache. Metadata and
    tensor version counters guard obvious changes; they are not a mutation
    ledger and cannot authenticate arbitrary ABA/concurrent writes.
    """
    if type(max_bytes)is not int or not 0<=max_bytes<=256<<20:raise ValueError('bounded registered weight scan budget')
    try:
        _quiescent(owner);tick=_tick(owner);items=_inventory(owner)
    except (AttributeError,TypeError,ValueError,RuntimeError) as err:
        return RegisteredWeightPin('unavailable_registered_inventory:'+str(err),(),0,max_bytes,None)
    slots=tuple(WeightSlot(k,tuple(v.shape),str(v.dtype),v.numel()*v.element_size())for k,v in sorted(items.items()))
    total=sum(x.logical_bytes for x in slots)
    if total>max_bytes:return RegisteredWeightPin('registered_weight_byte_budget_refused',slots,total,max_bytes,None)
    try:
        versions={k:v._version for k,v in items.items()}
        # Hash exact per-slot bytes with stock framing (dtype/shape and ordered
        # tensor bytes), and the complete named registered slot inventory.
        value=data_sha256(items);now=_inventory(owner);_quiescent(owner)
        if _tick(owner)!=tick or now.keys()!=items.keys() or any(now[k]is not v or v._version!=versions[k]for k,v in items.items()):
            raise HandoffError('registered weight inventory changed during scan')
    except (AttributeError,TypeError,ValueError,RuntimeError) as err:
        return RegisteredWeightPin('registered_weight_scan_refused:'+str(err),slots,total,max_bytes,None)
    return RegisteredWeightPin('exact_registered_inventory_only',slots,total,max_bytes,value)


def runtime_export_pin(owner,*,requested):
    if type(requested)is not bool:raise ValueError('explicit full runtime export policy')
    if not requested:return RuntimeExportPin('full_export_not_requested',None,None,None)
    # The stock exporter calls _ensure_local_python_rng and queries all
    # available CUDA RNG states. On a never-prepared fresh owner/environment
    # these have lazy initialization side effects. An observer must not make
    # them happen; caller may prepare the normal stock boundary separately.
    rng=getattr(owner,'_python_rng',None)
    if not isinstance(rng,random.Random):return RuntimeExportPin('canonical_runtime_export_requires_preinitialized_local_RNG',None,None,None)
    if torch.cuda.is_available()and not torch.cuda.is_initialized():return RuntimeExportPin('canonical_runtime_export_requires_preinitialized_CUDA_RNG',None,None,None)
    try:ck=capture_native_checkpoint(owner)
    except (AttributeError,TypeError,ValueError,RuntimeError)as err:
        return RuntimeExportPin('canonical_runtime_export_refused:'+str(err),None,None,None)
    if getattr(owner,'_python_rng',None)is not rng:return RuntimeExportPin('canonical_runtime_export_local_RNG_changed',None,None,None)
    state=ck.state
    if type(state)is not dict or state.get('format')!='native-runtime-fingerprint-v1' or type(state.get('runtime_version'))is not int or type(state.get('runtime_sha256'))is not str or len(state['runtime_sha256'])!=64:
        return RuntimeExportPin('unrecognized_canonical_runtime_export',None,None,None)
    return RuntimeExportPin('exact_canonical_export_digest',state['runtime_version'],state['runtime_sha256'],ck.tick)
