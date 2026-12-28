"""Host C99 ordered-tile qualification against the real native Mesh source.
Run from pinned repo root with PYTHONPATH=$PWD and --library shared object.
No runtime hooks or persistent cache; small fresh Cortex fixtures only.
"""
from __future__ import annotations

import argparse
import ctypes as C
import copy
from unittest.mock import patch
from dataclasses import dataclass
import hashlib
import json
import platform
import statistics
import time
import weakref

import numpy as np
import torch
from ziwago.cortex import moe_cortex as mc
from ziwago.organism.trainer_handoff import data_sha256

SOURCE_PIN = "30bda21e216b1053e730d6742d43dbf687bda868"
MAX_SOURCE,MAX_K,MAX_DEST,MAX_INCOMING = 1024,4,64,2048
OK,GEOMETRY,ADDRESS,TOPOLOGY,NONFINITE,WEIGHT,OVERFLOW = range(7)
STOCK=mc._project_zonal_events
P16=C.POINTER(C.c_uint16)
PF=C.POINTER(C.c_float)
ARGS=[C.c_uint16,C.c_uint16,C.c_uint16,C.c_uint16,
      PF,C.c_size_t,P16,C.c_size_t,P16,C.c_size_t,
      PF,C.c_size_t,PF,C.c_size_t]

def raw_sha(a):
    if isinstance(a,torch.Tensor): a=a.detach().contiguous().numpy()
    return hashlib.sha256(a.tobytes()).hexdigest()

def bits(a,b):
    if isinstance(a,torch.Tensor): a=a.detach().contiguous().numpy()
    if isinstance(b,torch.Tensor): b=b.detach().contiguous().numpy()
    return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()

def valid_tensor(t,dtype,shape=None):
    if (type(t) is not torch.Tensor or t.device.type!="cpu" or t.dtype!=dtype
        or t.layout!=torch.strided or not t.is_contiguous() or t.requires_grad
        or t.is_neg() or t.is_conj() or (shape is not None and tuple(t.shape)!=shape)):
        raise ValueError("outside ordinary contiguous detached CPU scope")

def version(t):
    try:return int(t._version)
    except RuntimeError as err: raise ValueError("no tensor version") from err

@dataclass(frozen=True)
class Tile:
    zone:int
    start:int
    count:int
    offset_bytes:bytes
    ordinal_bytes:bytes
    @property
    def offsets(self):return np.frombuffer(self.offset_bytes,dtype=np.uint16)
    @property
    def ordinals(self):return np.frombuffer(self.ordinal_bytes,dtype=np.uint16)

@dataclass(frozen=True)
class Plan:
    shape:tuple
    target_ref:object
    version:int
    digest:str
    tiles:tuple
    def check(self,targets):
        valid_tensor(targets,torch.long,self.shape)
        if targets is not self.target_ref():raise ValueError("target owner/replacement; reprepare")
        if version(targets)!=self.version:raise ValueError("topology version stale; reprepare")
        if raw_sha(targets)!=self.digest:raise ValueError("topology bytes stale; reprepare")

def prepare(targets,tile_size=64):
    valid_tensor(targets,torch.long)
    if targets.ndim!=3:raise ValueError("target rank")
    z,p,k=targets.shape
    if not (1<=z<=64 and 1<=p<=MAX_SOURCE and 1<=k<=min(p,MAX_K)
            and type(tile_size) is int and 1<=tile_size<=MAX_DEST):
        raise ValueError("geometry")
    t=targets.numpy()
    if (t<0).any() or (t>=p).any():raise ValueError("target address out of range")
    ts=[]
    for zi in range(z):
        d=t[zi].reshape(-1)
        order=np.argsort(d,kind="stable")
        count=np.bincount(d,minlength=p)
        offsets=np.r_[0,np.cumsum(count)]
        seen=[]
        for start in range(0,p,tile_size):
            n=min(tile_size,p-start)
            base,end=offsets[start],offsets[start+n]
            if end-base>MAX_INCOMING:raise ValueError("incoming capacity; no truncation")
            o=order[base:end].astype(np.uint16)
            off=(offsets[start:start+n+1]-base).astype(np.uint16)
            # Verify actual source map of EACH segment and original order.
            for j in range(n):
                slots=o[off[j]:off[j+1]].astype(np.int32)
                if (d[slots]!=start+j).any() or (np.diff(slots)<=0).any():
                    raise AssertionError("incorrect topology mapping/order")
            seen.extend(map(int,o))
            ts.append(Tile(zi,start,n,off.tobytes(),o.tobytes()))
        if sorted(seen)!=list(range(p*k)):raise AssertionError("coverage/duplicate original slot")
    return Plan(tuple(targets.shape),weakref.ref(targets),version(targets),raw_sha(targets),tuple(ts))

class HostC:
    def __init__(self,path):
        self.lib=C.CDLL(path)
        self.call=self.lib.lane_project_tile;self.call.argtypes=ARGS;self.call.restype=C.c_int
        self.env=self.lib.lane_host_fp32_environment;self.env.argtypes=[];self.env.restype=C.c_int
        self.bench=self.lib.lane_bench_tile;self.bench.argtypes=[C.c_uint32,*ARGS];self.bench.restype=C.c_double
        if not self.env():raise RuntimeError("unqualified host FP environment")

    @staticmethod
    def arguments(s,k,start,n,x,off,o,w,out):
        return (s,k,start,n,x.ctypes.data_as(PF),x.size,off.ctypes.data_as(P16),off.size,
                o.ctypes.data_as(P16),o.size,w.ctypes.data_as(PF),w.size,out.ctypes.data_as(PF),out.size)

    def tile(self,s,k,start,n,x,off,o,w,out):
        return int(self.call(*self.arguments(s,k,start,n,x,off,o,w,out)))

    def project(self,plan,spikes,targets,weights,k):
        """One checked transfer plan. No persistent W; stage one tile at a time."""
        if not self.env():raise RuntimeError("unqualified current FP environment")
        plan.check(targets)
        z,p,pk=plan.shape
        if type(k)is not int or k!=pk or torch.get_default_dtype()!=torch.float32:
            raise ValueError("K or default dtype")
        valid_tensor(spikes,torch.float32,(z,1,p))
        valid_tensor(weights,torch.float32,plan.shape)
        # Bind entire actual source and weight tensors before/after all tiles.
        # Synchronous single-owner caller only; digest is not a concurrent lock.
        before=(version(spikes),raw_sha(spikes),version(weights),raw_sha(weights))
        xx=spikes.numpy();ww=weights.numpy()
        result=np.empty((z,1,p),dtype=np.float32)
        for t in plan.tiles:
            off,o=t.offsets,t.ordinals
            tile_w=ww[t.zone].reshape(-1)[o] # fresh actual current W, just this tile
            out=result[t.zone,0,t.start:t.start+t.count]
            status=self.tile(p,k,t.start,t.count,xx[t.zone,0],off,o,tile_w,out)
            if status!=OK:raise ValueError(f"C refused tile status={status}")
        plan.check(targets)
        after=(version(spikes),raw_sha(spikes),version(weights),raw_sha(weights))
        if before!=after:raise ValueError("source or weight bytes/version changed during projection")
        return torch.from_numpy(result)

def scalar_oracle(x,t,w,k):
    z,b,p=x.shape
    out=np.zeros((z,1,p),dtype=np.float32)
    xa=x.clamp_min(0).numpy();ta=t.numpy();wa=w.numpy()
    if b!=1:raise ValueError("oracle B1 only")
    with np.errstate(over="ignore",invalid="ignore"):
        for zi in range(z):
            for src in range(p):
                for slot in range(k):
                    d=ta[zi,src,slot]
                    prod=np.multiply(xa[zi,0,src],wa[zi,src,slot],dtype=np.float32)
                    out[zi,0,d]=np.add(out[zi,0,d],prod,dtype=np.float32)
    return torch.from_numpy(out)

def check(host,plan,x,t,w,k):
    a=STOCK(x,t,w,k);b=host.project(plan,x,t,w,k);c=scalar_oracle(x,t,w,k)
    r=dict(stock_sha256=raw_sha(a),c_sha256=raw_sha(b),oracle_sha256=raw_sha(c),
           exact_stock=bits(a,b),exact_oracle=bits(b,c),stock_oracle=bits(a,c))
    if not r["exact_stock"] or not r["exact_oracle"]:raise AssertionError(r)
    return r

def plan_info(plan):
    edge=[len(t.ordinals) for t in plan.tiles]
    local=[(4*plan.shape[1]+4*t.count+2*(t.count+1)+2*len(t.ordinals)+4*len(t.ordinals))
           for t in plan.tiles]
    return dict(shape=list(plan.shape), tile_count=len(edge), max_edges=max(edge),
                mean_edges=statistics.mean(edge),p99_edges=float(np.percentile(edge,99)),
                cap=MAX_INCOMING, max_payload_bytes=max(local),
                total_static_offset_ordinal_bytes=sum(len(t.offset_bytes)+len(t.ordinal_bytes) for t in plan.tiles),
                actual_dynamic_weight_payload_bytes=plan.shape[0]*plan.shape[1]*plan.shape[2]*4,
                source_bytes_per_tile=4*plan.shape[1],
                total_source_payload_if_replicated_each_tile=4*plan.shape[1]*len(edge),
                target_sha256=plan.digest)

def samples(fn,calls=5,repeats=5):
    fn(); v=[]
    for _ in range(repeats):
        start=time.perf_counter_ns()
        for __ in range(calls):fn()
        v.append((time.perf_counter_ns()-start)/1000/calls)
    return dict(samples_us=v,median_us=statistics.median(v),p95_us=float(np.percentile(v,95)),calls_block=calls)

def fixture(z,p,rate,seed):
    mesh=mc.CorticalSynapticMesh(z,p,seed=seed,connections_per_source=4)
    gen=torch.Generator().manual_seed(seed+131)
    x=torch.zeros(z*p);n=round(rate*z*p)
    idx=torch.randperm(z*p,generator=gen)[:n]; x[idx]=.1+torch.rand(n,generator=gen)
    return mesh,x.view(z,1,p)

def geometry_density(host,seed):
    rows=[]
    for z,p in [(4,256),(16,1024)]:
        m,_=fixture(z,p,0.,seed)
        t,w=m.zone_targets,m.zone_connection_weights
        plan=prepare(t);info=plan_info(plan)
        prep=samples(lambda:prepare(t),calls=1,repeats=3)
        worst=max(plan.tiles,key=lambda t:len(t.ordinals))
        for i,rate in enumerate([0.,.001,.01,.1,1.]):
            _,x=fixture(z,p,rate,seed+i)
            # Only x from fixture above. Always use actual fixed native t,w.
            r=check(host,plan,x,t,w,4)
            tile_w=w.numpy()[worst.zone].reshape(-1)[worst.ordinals];out=np.empty(worst.count,np.float32)
            # Keep argument-owning arrays alive explicitly across calls.
            xx=x.numpy()[worst.zone,0];off=worst.offsets;o=worst.ordinals
            args=host.arguments(p,4,worst.start,worst.count,xx,off,o,tile_w,out)
            c_us=[host.bench(512,*args) for _ in range(3)]
            if min(c_us)<0:raise AssertionError("C timing/refusal")
            whole=samples(lambda:host.project(plan,x,t,w,4),calls=3)
            stock=samples(lambda:STOCK(x,t,w,4),calls=20)
            rows.append(dict(kind="geometry_density",geometry=info,requested_density=rate,
                actual_nonzero=int(torch.count_nonzero(x)),checks=r,prepare=prep,
                worst_tile_dest=worst.count,worst_tile_edges=len(o),c_checked_tile_process_cpu_us=c_us,
                c_checked_tile_median_us=statistics.median(c_us),
                whole_host_checked_tiles_wall=whole,stock_wall=stock))
    return rows

def native_frames(host,seed):
    m=mc.SparselyGatedCorticalMoE(4,256,64,seed=seed,collect_telemetry=True)
    mesh=m.synaptic_mesh;t,w=mesh.zone_targets,mesh.zone_connection_weights
    plan=prepare(t);before=(raw_sha(t),raw_sha(w));frames=[]
    replay=copy.deepcopy(mesh);replay_plan=prepare(replay.zone_targets)
    initial=mc.export_runtime_tree(replay);initial_hash=data_sha256(initial)
    for i in range(8):
        result=m.step(torch.full((1,64),.4+.4*(i%3)),learn=False,
                      capture_mesh_eligibility=bool(i%2))
        f=result.zone_event_frames[0]
        if (raw_sha(t),raw_sha(w))!=before or mesh.zone_targets is not t or mesh.zone_connection_weights is not w:
            raise AssertionError("map or weights changed")
        r=check(host,plan,f.spikes_by_zone,t,w,4)
        def candidate(spikes,targets,weights,k,**kwargs):
            return host.project(replay_plan,spikes,targets,weights,k)
        # Scoped disposable replay only. The producing native Cortex used stock.
        with patch.object(mc,"_project_zonal_events",candidate):
            rr=replay.integrate(f.spikes_by_zone,f.zone_weights,chemistry=f.chemistry,
                tick_id=f.tick_id,capture_eligibility=bool(i%2),prediction_error_by_zone=f.prediction_error_by_zone)
        for actual,other in [(f.mesh_activity,rr.activity),(f.mesh_winner_zones,rr.winner_zone),
                             (f.mesh_final_source,rr.final_source),(f.mesh_zonal_eligibility,rr.zonal_eligibility),
                             (f.mesh_recurrent_eligibility,rr.recurrent_eligibility)]:
            if actual is None:
                assert other is None
            else:
                assert bits(actual,other)
        state_sha=data_sha256(mc.export_runtime_tree(mesh))
        assert state_sha==data_sha256(mc.export_runtime_tree(replay))
        r["native_mesh_state_sha256"]=state_sha; r["native_replay_mesh_exact"]=True
        frames.append(dict(tick=f.tick_id,sources_nonzero=int(torch.count_nonzero(f.spikes_by_zone)),
            active_zones=list(f.active_zone_ids),source_sha256=raw_sha(f.spikes_by_zone),
            final_fresh=int((f.mesh_final_source>=0).sum()),
            final_recurrent=int((f.mesh_final_source==-2).sum()),
            final_silent=int((f.mesh_final_source==-1).sum()),
            chemistry_present=f.chemistry is not None,checks=r))
    final=data_sha256(mc.export_runtime_tree(replay))
    replay=mc.load_runtime_tree(replay,initial,_remove_missing_attributes=True)
    restored=data_sha256(mc.export_runtime_tree(replay))
    assert restored==initial_hash
    stale=False
    try:replay_plan.check(replay.zone_targets)
    except ValueError:stale=True
    # Regardless of identical bytes/identity, plans are discarded at restore.
    new_plan=prepare(replay.zone_targets);new_plan.check(replay.zone_targets)
    assert mc._project_zonal_events is STOCK
    return dict(kind="fresh_native_cortical_frames",seed=seed,ticks=8,learning=False,
                legacy_no_integrated_chemistry=True,geometry=plan_info(plan),frames=frames,
                initial_mesh_sha256=initial_hash,final_mesh_sha256=final,
                restored_mesh_sha256=restored,restore_exact=True,old_plan_rejected=stale,
                plan_reprepared_after_restore=True)

def negative_controls(host):
    x=np.array([1.,0.,0.,-0.],dtype=np.float32)
    off=np.array([0,4],dtype=np.uint16)
    o=np.array([0,1,2,3],dtype=np.uint16)
    w=np.array([2**24,1.,1.,0.],dtype=np.float32)
    out=np.array([-123.],dtype=np.float32)
    status=host.tile(4,4,0,1,x,off,o,w,out)
    assert status==OK and out[0]==2**24
    ordinary_value=float(out[0])
    tiny=np.nextafter(np.float32(0.),np.float32(1.))
    tiny_x=np.array([tiny,-0.,-1.,0.],np.float32)
    tiny_off=np.array([0,1,2,3],np.uint16)
    tiny_slots=np.array([0,4,8],np.uint16)
    tiny_w=np.ones(3,np.float32);tiny_out=np.full(3,-123.,np.float32)
    assert host.tile(4,4,0,3,tiny_x,tiny_off,tiny_slots,tiny_w,tiny_out)==OK
    assert tiny_out.view(np.uint32).tolist()==[1,0,0]
    # Original destination repeated slots still distinct. Reverse order rejected.
    bad=[]
    def refuse(label,expect,x_=x,off_=off,o_=o,w_=w,n=1,start=0,k=4):
        dest=np.full(n,-123.,dtype=np.float32);before=dest.tobytes()
        got=host.tile(4,k,start,n,x_,off_,o_,w_,dest)
        assert got==expect and dest.tobytes()==before,(label,got,expect)
        bad.append(dict(label=label,status=got,output_unchanged=True))
    refuse("reverse_slot_order",TOPOLOGY,o_=o[::-1].copy())
    refuse("out_of_bounds_ordinal",TOPOLOGY,o_=np.array([0,1,2,16],np.uint16))
    refuse("duplicate_original_slot",TOPOLOGY,o_=np.array([0,1,1,3],np.uint16))
    refuse("duplicate_slot_cross_destination",TOPOLOGY,o_=np.array([0,1,0,3],np.uint16),
           off_=np.array([0,2,4],np.uint16),n=2)
    refuse("offsets_invalid",TOPOLOGY,off_=np.array([0,5],np.uint16))
    refuse("geometry_invalid",GEOMETRY,start=4)
    refuse("negative_weight",WEIGHT,w_=np.array([-1.,0.,0.,0.],np.float32))
    refuse("nonfinite_weight_nan",NONFINITE,w_=np.array([np.nan,0.,0.,0.],np.float32))
    refuse("nonfinite_source_inf",NONFINITE,x_=np.array([1.,0.,np.inf,0.],np.float32))
    refuse("finite_operand_overflow",OVERFLOW,x_=np.array([np.finfo(np.float32).max,0,0,0],np.float32),
           w_=np.array([2.,1.,1.,0.],np.float32))
    # Empty tile is observable silence, not a missing call; +0 raw bytes.
    empty_out=np.array([-123.],np.float32)
    assert host.tile(4,4,0,1,x,np.array([0,0],np.uint16),np.empty(0,np.uint16),
                     np.empty(0,np.float32),empty_out)==OK
    assert empty_out.tobytes()==np.array([0.],np.float32).tobytes()
    # Direct C hard-cap refusal even with valid source count and destination count.
    max_x=np.ones(MAX_SOURCE,np.float32)
    max_off=np.array([0,MAX_INCOMING],np.uint16)
    max_o=np.arange(MAX_INCOMING,dtype=np.uint16)
    max_w=np.ones(MAX_INCOMING,np.float32)
    max_out=np.array([-123.],np.float32)
    assert host.tile(MAX_SOURCE,4,0,1,max_x,max_off,max_o,max_w,max_out)==OK
    assert max_out[0]==MAX_INCOMING
    cap_out=np.array([-123.],np.float32)
    over_n=MAX_INCOMING+1
    assert host.tile(MAX_SOURCE,4,0,1,max_x,np.array([0,over_n],np.uint16),
                      np.arange(over_n,dtype=np.uint16),np.ones(over_n,np.float32),cap_out)==GEOMETRY
    assert cap_out[0]==-123.
    bad.append(dict(label="direct_C_max_capacity_plus_one",status=GEOMETRY,output_unchanged=True))
    # Output aliases source. Native C address overlap must reject before any write.
    before=x.tobytes();status=host.tile(4,4,0,1,x,off,o,w,x[:1])
    assert status==ADDRESS and x.tobytes()==before
    bad.append(dict(label="output_alias_source",status=status,output_unchanged=True))
    # Explicit cap test, no split or truncation in this plan.
    t=torch.zeros(1,1024,4,dtype=torch.long)
    try:prepare(t)
    except ValueError as err: assert "capacity" in str(err)
    else:raise AssertionError("hot topology capacity not rejected")
    # Stale and dynamic W tests on real native constructor geometry.
    m,s=fixture(2,32,1.,71);tp,wp=m.zone_targets,m.zone_connection_weights
    p=prepare(tp);before=host.project(p,s,tp,wp,4)
    wp[0].mul_(.5);after=host.project(p,s,tp,wp,4)
    assert not bits(before,after) and bits(after,STOCK(s,tp,wp,4))
    stale=[]
    def reject_plan(label,tgt):
        try:p.check(tgt)
        except ValueError:stale.append(label)
        else:raise AssertionError("stale plan accepted")
    reject_plan("replacement",tp.clone())
    tp[0,0,0]=(int(tp[0,0,0])+1)%32;reject_plan("version",tp)
    p=prepare(tp);v=version(tp)
    tp.data[0,0,0]=(int(tp[0,0,0])+1)%32
    assert version(tp)==v;reject_plan("storage_alias_bytes",tp)
    # Native raw signed-zero and subnormal bitcast fixture, multiple targets.
    m,s=fixture(2,32,.5,97)
    m.zone_targets[:,:,1]=m.zone_targets[:,:,0]  # duplicate target, different slots
    s.view(-1)[::3]=-0.; m.zone_connection_weights.view(-1)[::7]=-0.
    s.view(-1)[1]=torch.nextafter(torch.tensor(0.),torch.tensor(1.))
    m.zone_connection_weights.view(-1)[4:8]=1.
    signed=check(host,prepare(m.zone_targets),s,m.zone_targets,m.zone_connection_weights,4)
    # Stock finite overflow and C refusal are intentionally different semantics.
    t=torch.zeros((1,4,4),dtype=torch.long)
    xx=torch.tensor([[[torch.finfo(torch.float32).max,0.,0.,0.]]])
    ww=torch.ones((1,4,4));ww[0,0,0]=2.
    stock=STOCK(xx,t,ww,4)
    assert torch.isinf(stock).any()
    return dict(kind="numeric_address_refusals",collision_value=ordinary_value,
                rejected=bad,capacity_host_rejected=True,max_capacity_accepted=True,empty_tile_positive_zero=True,
                direct_subnormal_negative_zero_negative_input_bits=tiny_out.view(np.uint32).tolist(),stale_rejected=stale,
                fresh_weight_changed=True,signed_subnormal_duplicate=signed,
                stock_finite_input_overflow_inf_count=int(torch.isinf(stock).sum()))

def main():
    if not __debug__:raise RuntimeError('qualification cannot run with Python -O')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--library",required=True)
    a=p.parse_args();torch.set_num_threads(1);host=HostC(a.library)
    rows=[dict(kind="environment",source_pin=SOURCE_PIN,python=platform.python_version(),
               torch=torch.__version__,numpy=np.__version__,host_cpu=platform.machine(),
               cuda_available=torch.cuda.is_available(),torch_threads=torch.get_num_threads(),
               host_fp32_environment_ok=bool(host.env()))]
    rows.append(negative_controls(host))
    rows.extend(geometry_density(host,71))
    for seed in [71,97]:rows.append(native_frames(host,seed))
    for r in rows:print(json.dumps(r,allow_nan=False,sort_keys=True))

if __name__=="__main__":main()
