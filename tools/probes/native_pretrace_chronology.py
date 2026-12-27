"""Offline synaptic chronology witness on actual native physical MoE events.

Observe the pre-trace on its exposure tick, then compare the existing
historical supervised apical path on two identical column clones. In the
isolated control only FF z_pre is replaced by the observed exposure value
during the teaching call and restored immediately afterward. This is not a
new live learning law or a reconstruction of omitted native frames.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import hashlib
import subprocess
from pathlib import Path
from dataclasses import dataclass
from contextlib import contextmanager
import weakref
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE,export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256


BASE='a1666d01d7dfccb0d9ec6ebb15177b300e8a4844'
REFERENCE='8809b9ea66d9601f4aa24e4d4ddb4cce029929a5'

def digest(owner):return data_sha256(export_runtime_tree(owner))

def source_identity():
    head=None;dirty=None
    try:
        def git(*args):
            return subprocess.check_output(['git','-C',str(ROOT),*args],text=True,timeout=5).strip()
        if Path(git('rev-parse','--show-toplevel')).resolve()==ROOT:
            head=git('rev-parse','HEAD')
            dirty=bool(git('status','--porcelain','--untracked-files=no'))
    except (OSError,subprocess.SubprocessError):pass
    return dict(reference_main=BASE,nightlab_reference=REFERENCE,actual_checkout=head,
                actual_checkout_tracked_dirty=dirty,
                runtime_source_sha256=runtime_source_sha256(),probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

def rng_snapshot():return torch.get_rng_state().clone(),random.getstate(),np.random.get_state()

def rng_digest():
    torch_state,python_state,numpy_state=rng_snapshot()
    name,vector,index,has_gauss,gauss=numpy_state
    return data_sha256((torch_state,python_state,(name,vector.dtype.str,tuple(vector.shape),
                       vector.tobytes(),index,has_gauss,gauss)))

@contextmanager
def exact_read_guard(owner):
    before=digest(owner);rng=rng_digest()
    try:yield before
    finally:
        if digest(owner)!=before or rng_digest()!=rng:
            raise RuntimeError('Diagnostic changed source owner or process RNG')

@contextmanager
def preserved_process_rng():
    before=rng_snapshot()
    try:yield
    finally:
        torch.set_rng_state(before[0]);random.setstate(before[1]);np.random.set_state(before[2])

@dataclass(frozen=True)
class Exposure:
    """Process-local observed evidence, not transferable/authenticated state.

    The private pin binds cloned values and the original source objects. It
    rejects in-place alteration and self-rehashed public payload metadata.
    It cannot reconstruct missing pretrace or grant native write authority.
    """
    owner:object
    column:object
    synapse:object
    payload:dict
    pin:str

    def __getitem__(self,key):return self.payload[key]



def _slot(column,tick):
    if type(tick) is not int or tick<0:raise ValueError('Invalid historical receipt tick')
    ids=column._trace_ring_tick_id
    matched=[i for i,t in enumerate(ids) if type(t) is int and t==tick]
    if len(matched)!=1:
        raise ValueError('Historical native receipt missing, duplicated or overwritten')
    trace=column._trace_ring[matched[0]]
    if not isinstance(trace,tuple) or len(trace)!=9:
        raise ValueError('Missing complete physical source/post/transmission receipt')
    return trace


def capture_pretrace(cortex,out,zone):
    """Read only a current actual exposed zone's physical owner trace."""
    if len(out.zone_event_frames)!=1:
        raise ValueError('Need one unaggregated physical frame')
    f=out.zone_event_frames[0]
    tick=f.tick_id
    if (type(tick) is not int or tick!=cortex.global_clock_tick
            or type(zone) is not int or zone not in f.active_zone_ids):
        raise ValueError('Stale or unexposed physical trace request')
    if not 0<=zone<len(cortex.columns):raise ValueError('Invalid exposed zone')
    c=cortex.columns[zone]
    if c._mod_ctx.get('clock_tick')!=tick:
        raise ValueError('Physical column/mesh clocks disagree')
    r=_slot(c,tick)
    if (not torch.equal(r[3],f.spikes_by_zone[zone])
            or c.w_ff.z_pre.device.type!='cpu'
            or r[0].shape!=(1,c.w_ff.n_pre) or r[3].shape!=(1,c.w_ff.n_post)
            or c.w_ff.z_pre.ndim!=1 or c.w_ff.z_pre.shape!=(c.w_ff.n_pre,)
            or not all(torch.isfinite(t).all() for t in (r[0],r[3],c.w_ff.z_pre))):
        raise ValueError('Unsupported or invalid physical trace receipt')
    gate=(None if r[4] is None else tuple(x.detach().clone() for x in r[4]))
    payload=dict(zone=zone,tick=tick,spike_count=int(r[3].sum()),
                mesh_final_zonal_count=int((f.mesh_final_source==zone).sum()),
                frame_sha=data_sha256(f.spikes_by_zone),source_sha=data_sha256(r[0]),
                receipt_sha=data_sha256((r[0],r[3],r[4])),full_ring_sha=data_sha256(r),
                x=r[0].detach().clone(),post=r[3].detach().clone(),gate=gate,
                exposure_z_pre=c.w_ff.z_pre.detach().clone(),
                exposure_pretrace_sha=data_sha256(c.w_ff.z_pre))
    return Exposure(weakref.ref(cortex),weakref.ref(c),weakref.ref(c.w_ff),payload,data_sha256(payload))


def _oracle(syn,x,post,gate,err,pretrace,ach):
    """Independent B=1 outer product of the existing immediate credit law."""
    e=err[0]*torch.where(post[0]>syn.theta_m,1.,.5)
    v=.6*x[0]+.4*pretrace
    if gate is not None:
        p,q=gate
        e=e*q.reshape(-1).to(e)
        v=v*p.reshape(-1).to(v)
    return torch.outer(e,v)*syn.mask*(.5+.5*ach)


def compare_historical(cortex,observation):
    """Fail closed on mismatched/tampered observation; no source writes."""
    with exact_read_guard(cortex):
        return _compare_historical(cortex,observation)


def _compare_historical(cortex,observation):
    """Teach actual column clones; source owner and historical receipt unchanged."""
    if not isinstance(observation,Exposure) or observation.owner() is not cortex:
        raise ValueError('Foreign physical receipt owner')
    if data_sha256(observation.payload)!=observation.pin:
        raise ValueError('Observed receipt pin mismatch')
    zone,tick=observation['zone'],observation['tick']
    if type(zone) is not int or not 0<=zone<len(cortex.columns):raise ValueError('Invalid receipt zone')
    c=cortex.columns[zone]
    if observation.column() is not c or observation.synapse() is not c.w_ff:
        raise ValueError('Foreign physical receipt column/synapse owner')
    source_before=digest(cortex)
    r=_slot(c,tick)
    if (data_sha256(r)!=observation['full_ring_sha']
            or data_sha256((r[0],r[3],r[4]))!=observation['receipt_sha']
            or data_sha256((observation['x'],observation['post'],observation['gate']))!=observation['receipt_sha']
            or data_sha256(observation['exposure_z_pre'])!=observation['exposure_pretrace_sha']):
        raise ValueError('Current ring differs from observed historical receipt')
    if (c._mod_ctx.get('clock_tick')!=cortex.global_clock_tick
            or not c._mod_ctx.get('learning_enabled',False)
            or float(c._mod_ctx.get('da_phasic',float('nan')))!=0.):
        raise ValueError('Isolated control requires current local teaching open and zero phasic DA')
    if (observation['exposure_z_pre'].shape!=c.w_ff.z_pre.shape
            or observation['exposure_z_pre'].dtype!=c.w_ff.z_pre.dtype
            or observation['exposure_z_pre'].device!=c.w_ff.z_pre.device
            or not torch.isfinite(c.w_ff.z_pre).all()
            or cortex.global_clock_tick<tick):
        raise ValueError('Exposure pretrace geometry or chronology changed')
    if cortex.global_clock_tick==tick and data_sha256(c.w_ff.z_pre)!=observation['exposure_pretrace_sha']:
        raise ValueError('Same physical tick pretrace drift')
    if getattr(c,'freeze_internal_warmup',False):
        raise ValueError('Isolated control requires unfrozen internal teaching')
    rng_before=torch.get_rng_state().clone()
    a,b=copy.deepcopy(c),copy.deepcopy(c)
    clone_sha=digest(a)
    if clone_sha!=digest(b) or clone_sha!=digest(c):
        raise RuntimeError('Matched clone raw owner identity not equal initially')
    live=c.w_ff.z_pre.detach().clone()
    historic=observation['exposure_z_pre']
    prior=c.w_ff.eligibility.detach().clone()
    wa=c.w_ff.w.detach().clone()
    e1=a.inject_apical_error(torch.full((c.pyr.n,),.5),tick_id=tick)
    b.w_ff.z_pre.copy_(historic)
    try:e2=b.inject_apical_error(torch.full((c.pyr.n,),.5),tick_id=tick)
    finally:b.w_ff.z_pre.copy_(live)
    if not torch.equal(e1,e2) or not bool(e1.abs().any()):
        raise RuntimeError('Matched local error did not agree')
    da=a.w_ff.eligibility-prior
    db=b.w_ff.eligibility-prior
    ach=float(c._mod_ctx.get('ach',.5))
    expected_a=_oracle(c.w_ff,observation['x'],observation['post'],observation['gate'],e1,live,ach)
    expected_b=_oracle(c.w_ff,observation['x'],observation['post'],observation['gate'],e2,historic,ach)
    err_a=float((da-expected_a).abs().max())
    err_b=float((db-expected_b).abs().max())
    if not torch.allclose(da,expected_a,rtol=2e-6,atol=2e-7) or not torch.allclose(db,expected_b,rtol=2e-6,atol=2e-7):
        raise RuntimeError('Eligibility change disagrees with independent outer-product oracle')
    after=digest(cortex)
    if source_before!=after or not torch.equal(rng_before,torch.get_rng_state()):
        raise RuntimeError('Offline diagnostic changed source owner or process RNG')
    return dict(tick=tick,teacher_clock=cortex.global_clock_tick,zone=zone,
                exposure_spikes=observation['spike_count'],
                mesh_final_zonal_count=observation['mesh_final_zonal_count'],
                frame_sha=observation['frame_sha'],historical_receipt_sha=observation['receipt_sha'],
                full_ring_sha=observation['full_ring_sha'],capture_pin=observation.pin,
                delivery_phasic_da=0.,delivery_ach=ach,
                historical_pretrace_sha=observation['exposure_pretrace_sha'],
                historical_x=observation['x'][0].tolist(),
                historical_pretrace=historic.tolist(),current_pretrace=live.tolist(),
                historical_pre_gate=(None if observation['gate'] is None else
                                     observation['gate'][0][0].tolist()),
                future_only_feature_ids=((historic==0)&(live!=0)&(observation['x'][0]==0)).nonzero().flatten().tolist(),
                matched_clone_sha=clone_sha,source_before_sha=source_before,source_after_sha=after,
                same_error=True,process_rng_preserved=True,post_clone_state_equal=digest(a)==digest(b),
                actual_eligibility_l1_by_feature=da.abs().sum(0).tolist(),
                exposure_control_eligibility_l1_by_feature=db.abs().sum(0).tolist(),
                actual_weight_delta_l1_by_feature=(a.w_ff.w-wa).abs().sum(0).tolist(),
                exposure_control_weight_delta_l1_by_feature=(b.w_ff.w-wa).abs().sum(0).tolist(),
                independent_oracle_max_error=[err_a,err_b],
                limits=['counterfactual isolated FF pretrace substitution',
                        'other current synaptic state intentionally shared',
                        'not a replacement historical learning rule'])


def _context(t,zones):
    return dict(tick=t,zone_atp=torch.ones(zones),zone_ado=torch.zeros(zones),
                p_release=1.,da_phasic=0.,is_sleep_tick=False,learning_enabled=True)


def native_witness(sparse=True,case='repeat',seed=123):
    with preserved_process_rng():
        return _native_witness(sparse,case,seed)


def _native_witness(sparse=True,case='repeat',seed=123):
    if case not in ('repeat','repeat_high','novel','same_tick'):
        raise ValueError('unsupported witness')
    torch.manual_seed(seed)
    m=SparselyGatedCorticalMoE(2,32,8,seed=seed)
    for c in m.columns:
        c.pyr.cfg.stochastic=False
        c.pyr.v_s.fill_(30.);c.pyr.refr.zero_()
        # Controlled, supported FF anatomy; the actual PDSR dispatch and
        # physical membrane/mesh forward are not replaced.
        c.w_ff.enable_block_sparse=sparse
        c.w_ff.mask.fill_(True);c.w_ff.eligibility.zero_()
    x=torch.zeros(8);x[0]=1.
    first=m.step(x,route_lock_ids=[0,1],learn=False,organism_context=_context(1,2),capture_mesh_eligibility=True)
    observed=capture_pretrace(m,first,0)
    if case!='same_tick':
        y=torch.zeros(8)
        y[1 if case=='novel' else 0]=3. if case=='repeat_high' else 1.
        second=m.step(y,route_lock_ids=[0,1],learn=False,
                      organism_context=_context(2,2),capture_mesh_eligibility=True)
        previous=capture_pretrace(m,second,0)
        second_info=dict(x=y.tolist(),spikes=previous['spike_count'],frame_sha=previous['frame_sha'])
    else:second_info=None
    return dict(sparse=sparse,case=case,seed=seed,future=second_info,
                result=compare_historical(m,observed))


def ordinary_observer_schedule(seed,zones,width,capture):
    """No teaching substitution: check ordinary actual Integrated observation."""
    with preserved_process_rng():
        return _ordinary_observer_schedule(seed,zones,width,capture)


def _ordinary_observer_schedule(seed,zones,width,capture):
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    from ziwago.organism.physiology import OrganismPhysiology
    from ziwago.cortex.son_reflection import SONReflectiveColumn
    from ziwago.cortex.spiking_language import SpikingLanguageLoop
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    c=Flat.__new__(Flat);c.seed=seed
    c.moe_cortex=SparselyGatedCorticalMoE(n_columns=zones,neurons_per_column=width,n_in=64,seed=seed)
    c.chemistry=OrganismPhysiology(zones)
    c.son_column=SONReflectiveColumn(width,zones,64,seed=seed+1400)
    c.spiking_language_loop=SpikingLanguageLoop(c.moe_cortex,seed=seed+19)
    c.learning_enabled=True;c._evaluation_depth=0
    c.enable_integrated_organism()
    c.learning_enabled=True;c.life.training_active=False
    g=torch.Generator().manual_seed(seed+500)
    rows=[]
    for i in range(12):
        if i==4:c.life.training_active=True
        if i==8:c.chemistry.request_sleep()
        out=c.life.tick(c,torch.rand(64,generator=g),
                        route_lock_ids=[i%zones,(i+1)%zones])
        if capture:
            for z in out.active_expert_ids:capture_pretrace(c.moe_cortex,out,z)
        rows.append(dict(tick=c.chemistry.tick,state=data_sha256(c.export_runtime_state()),
                         raw=digest(out)))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parity',action='store_true')
    parser.add_argument('--quick',action='store_true',help='bounded one-seed witness and 12-tick native parity')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    source=source_identity();rng=rng_digest()
    witnesses=([native_witness(sparse,case,123) for sparse,case in
                [(True,'repeat'),(True,'repeat_high'),(True,'novel'),(False,'novel'),(True,'same_tick')]]
               if args.quick else
               [native_witness(sparse,case,seed) for seed in (123,314)
                for sparse in (True,False) for case in ('repeat','repeat_high','novel','same_tick')])
    result=dict(source=source,device='cpu',threads=torch.get_num_threads(),torch=torch.__version__,witnesses=witnesses)
    if args.parity:
        checks=[]
        for zones,width in ([(3,64)] if args.quick else [(2,32),(3,64),(4,32),(5,64),(8,32)]):
            for seed in ((11,) if args.quick else (11,314)):
                plain=ordinary_observer_schedule(seed,zones,width,False)
                observed=ordinary_observer_schedule(seed,zones,width,True)
                if plain!=observed:raise RuntimeError('Native observer changed ordinary state or output')
                checks.append(dict(zones=zones,width=width,seed=seed,exact=True,plain_ticks=plain,observed_ticks=observed))
        result['ordinary_observer_parity']=checks
    if source_identity()!=source:raise RuntimeError('Source identity changed during diagnostic')
    if rng_digest()!=rng:raise RuntimeError('Probe changed process RNG')
    result['source_identity_unchanged']=True
    result['process_rng_preserved']=True
    result['release_permitted']=False
    with args.output.open('x') as out:json.dump(result,out,indent=2,allow_nan=False);out.write('\n')
    print(json.dumps(dict(status='complete',witnesses=len(witnesses),ordinary_parity=len(result.get('ordinary_observer_parity',[])))))


if __name__=='__main__':main()
