"""Noninterventional exact replay of amplitude ladder with observed pyr dynamics.

No new dose/pulse controls. Wrap only each real disposable cortical pyramidal
pool's EXISTING read-only callable. Request native ephemeral refractory dwell
measurement; copy inputs/outputs before next mutation. Physical output parity
with original ladder receipts required.
"""
from __future__ import annotations
import argparse,contextlib,json,lzma,time,subprocess
from functools import wraps
from pathlib import Path
import numpy as np
import torch
import ziwago.organism.integrated as integrated
import ziwago.organism.flat as flat
from ..blue_zone_activation.benchmark import make_core
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256
from .native_chart_probe import weight_tensors,weight_changes
from .native_phasor_transport import source_bank,pack,unpack,tensor,rng_pin
from .native_phasor_post import replay_equal,FLAT_BLOB
from .native_phasor_transport import INTEGRATED_BLOB
from .native_phasor_availability import scoped_availability,run_window,ARMS,key

FACTORS=(.25,1.,1.25)
COMMON_FIELDS=("g_ampa","g_nmda","g_gaba","i_ext")
PRE_FIELDS=("refr","energy","ado_i","v_s","v_d","v_a","theta","ca","noise","ip_gain","down_phase_mask")
OUT_FIELDS=("v_s_pre_reset","theta_eff","v_d","v_a","s","energy","ca")

def packed(t):
    x=tensor(t)
    return pack(x) if x is not None else None

@contextlib.contextmanager
def observe_pyr(core):
    state={"armed":False,"rows":[]}
    patched=[]
    # Only the actual cortical columns' pyramidal pools. Do not patch SON,
    # hypothalamic or other cell pools. Keep original guarded call chain.
    for z,col in enumerate(core.moe_cortex.columns):
        pool=col.pyr;original=pool.step;had="step" in vars(pool);previous=vars(pool).get("step")
        def make(pool,original,zone):
            @wraps(original)
            def step(*args,**kwargs):
                if not state["armed"]:return original(*args,**kwargs)
                req(core.moe_cortex.columns[zone].pyr is pool,"pyramidal owner changed")
                inputs={k:packed(args[i] if i<len(args) else kwargs.get(k)) for i,k in enumerate(COMMON_FIELDS)}
                req(all(inputs[k] is not None for k in COMMON_FIELDS),"actual neuron conductance/current call missing")
                before={k:packed(getattr(pool,k,None)) for k in PRE_FIELDS}
                req(all(before[k] is not None for k in ("refr","energy","ado_i","v_s","v_d","v_a","theta")),"actual pre-step physical state missing")
                # Existing diagnostic explicitly measures actual comparator
                # before metabolic output latch and refractory decrement.
                kw=dict(kwargs);kw["capture_refractory_dwell"]=True
                out=original(*args,**kw)
                dwell=getattr(out,"refractory_dwell_summary",None)
                req(isinstance(dwell,dict) and dwell.get("valid") is True,"missing actual valid refractory dwell")

                outputs={k:packed(getattr(out,k,None)) for k in OUT_FIELDS}
                req(all(v is not None for v in outputs.values()),"missing actual comparator/dendrite/spike output")
                margin=unpack(outputs["v_s_pre_reset"])-unpack(outputs["theta_eff"])
                row=dict(zone=zone,tick=int(core.chemistry.tick),input=inputs,pre=before,out=outputs,
                         margin=pack(margin),refr_after=packed(getattr(pool,"refr",None)),
                         down_after=packed(getattr(pool,"down_phase_mask",None)),dwell={k:v for k,v in dwell.items()},
                         neuron_cfg={k:getattr(pool.cfg,k,None) for k in ("dt","refractory","theta","e_l","g_l","g_d","g_a","c_m","stochastic")})
                state["rows"].append(row)
                return out
            return step
        pool.step=make(pool,original,z);patched.append((pool,had,previous))
    try:yield state
    finally:
        for pool,had,previous in reversed(patched):
            if had:pool.step=previous
            else:delattr(pool,"step")

def run_owner(original,assets):
    req(subprocess.check_output(["git","hash-object",str(Path(integrated.__file__))],text=True).strip()==INTEGRATED_BLOB,"HMT14 overlay mismatch")
    req(subprocess.check_output(["git","hash-object",str(Path(flat.__file__))],text=True).strip()==FLAT_BLOB,"Flat overlay mismatch")
    seed=original["seed"];c=make_core(seed,assets);start=time.monotonic();ticks=0
    d=dict(seed=seed,status="preflight",records=[],physical_ticks=0,rollback_count=0,full_verified=0,weight_audits=0,scope="exact original-dose instrumentation only")
    try:
        c.configure_online_learning(enabled=False)
        oldrows=original["rows"];ids=[i for r in oldrows for i in r["tokens"]]
        rows,h=source_bank(seed,ids,c);req(h==original["native_sdr_hash"],"source extraction mismatch")
        req(all(a["h_digest"]==b["h_digest"] and a["schedules"]==b["schedules"] and a["anchor"]==b["anchor"] for a,b in zip(rows,oldrows)),"original phase/anchor mismatch")
        outside=data_sha256(c.export_runtime_state());req(outside==original["outside_initial_sha"],"original outside runtime mismatch")
        with c.evaluation_context(strict_content=True):
            initial=c.export_runtime_state();pin=data_sha256(initial)
            dy=c.export_language_dynamic_state(include_synapse_matrices=True);dy_pin=data_sha256(dy)
            req(pin==original["rollback"]["initial_full_sha"] and dy_pin==original["rollback"]["initial_dynamic_sha"] and rng_pin()==original["rollback"]["initial_rng_sha"],"original evaluation owner/RNG mismatch")
            fw=weight_tensors(initial)
            def restore():
                c.load_language_dynamic_state(dy)
                req(data_sha256(c.export_language_dynamic_state(include_synapse_matrices=True))==dy_pin and rng_pin()==original["rollback"]["initial_rng_sha"],"exact replay dynamic/RNG failure")
                d["rollback_count"]+=1
                req(data_sha256(c.export_runtime_state())==pin,"exact replay full runtime failure");d["full_verified"]+=1
            def account(q):
                nonlocal ticks
                ticks+=1;d["physical_ticks"]=ticks;d["last_commit"]=q
            with scoped_availability(c) as state,observe_pyr(c) as obs:
                for split in ("fit","held"):
                    row=next(z for z in oldrows if z["split"]==split)
                    for factor in FACTORS:
                        for arm in ARMS:
                            restore();obs["rows"]=[];obs["armed"]=True
                            try:q=run_window(c,row,arm,factor,state,account)
                            finally:obs["armed"]=False
                            primary=row["ladder"][key(factor)][arm]["records"]
                            req(replay_equal(q,primary),"instrumentation changed original physical output")
                            req(not weight_changes(fw,c.export_runtime_state(reuse_tensors=True)),"named W changed during instrumentation");d["weight_audits"]+=1
                            # Each actual active pool output must agree with the
                            # measured original zone spikes for the same tick.
                            for r in obs["rows"]:
                                actual=next(z for z in q if z["physical_tick"]==r["tick"])
                                sp=unpack(actual["spikes"])[r["zone"]]
                                req(np.array_equal(sp.reshape(-1),unpack(r["out"]["s"]).reshape(-1)),"actual pyramidal/zone spike receipt mismatch")
                            req({r["tick"] for r in obs["rows"]}=={z["physical_tick"] for z in q},"missing actual pyramidal tick")
                            d["records"].append(dict(split=split,source=row["source"],factor=factor,arm=arm,physical_parity=True,pools=obs["rows"],tick_receipts=q))
                restore()
        req(data_sha256(c.export_runtime_state())==outside,"outside exact rollback failed")
        d.update(status="complete",outside_exact=True,wall_seconds=time.monotonic()-start);return d
    except BaseException as e:
        d.update(status="refused",error=type(e).__name__+": "+str(e),wall_seconds=time.monotonic()-start);return d
    finally:c.close()

def summary(d):
    stats={}
    for factor in FACTORS:
        subset=[r for r in d["records"] if r["factor"]==factor];out=[]
        for t in range(1,5):
            pools=[p for r in subset for p in r["pools"] if p["tick"]==t]
            dwell=[p["dwell"] for p in pools]
            cols={}
            for fld in COMMON_FIELDS:cols[fld]=np.concatenate([unpack(p["input"][fld]).reshape(-1) for p in pools])
            for fld in ("refr","energy","ado_i"):cols["pre_"+fld]=np.concatenate([unpack(p["pre"][fld]).reshape(-1) for p in pools])
            for fld in ("v_s_pre_reset","theta_eff","v_d","v_a"):cols[fld]=np.concatenate([unpack(p["out"][fld]).reshape(-1) for p in pools])
            cols["margin"]=np.concatenate([unpack(p["margin"]).reshape(-1) for p in pools])
            def distribution(v):return dict(median=float(np.median(v)),p05=float(np.percentile(v,5)),p95=float(np.percentile(v,95)),min=float(np.min(v)),max=float(np.max(v)))
            out.append(dict(tick=t,pool_calls=len(pools),cells=sum(z["cell_count"] for z in dwell),
                            supra=sum(z["supra_count"] for z in dwell),refractory_blocked=sum(z["refractory_blocked_supra_count"] for z in dwell),
                            refractory_expiring=sum(z["refractory_expiring_supra_count"] for z in dwell),metabolic_blocked=sum(z["metabolic_blocked_supra_count"] for z in dwell),
                            emitted=sum(z["emitted_supra_count"] for z in dwell),metabolic_enabled=sum(bool(z["metabolic_gate_enabled"]) for z in dwell),
                            distributions={k:distribution(v) for k,v in cols.items()}))
        stats[key(factor)]=out
    # Matched source/zone comparisons, never infer missing inactive pools.
    pairs=[]
    for split in ("fit","held"):
        for factor in FACTORS:
            for a,b in (("AB","BA"),("sham_AB","sham_BA")):
                u=next(r for r in d["records"] if r["split"]==split and r["factor"]==factor and r["arm"]==a)
                v=next(r for r in d["records"] if r["split"]==split and r["factor"]==factor and r["arm"]==b)
                aa={(p["tick"],p["zone"]):p for p in u["pools"]};bb={(p["tick"],p["zone"]):p for p in v["pools"]}
                for t in range(1,5):
                    common=[k for k in aa.keys()&bb.keys() if k[0]==t]
                    diff={}
                    if not common:
                        pairs.append(dict(split=split,factor=factor,arms=[a,b],tick=t,common_zones=0,diff={}))
                        continue
                    for field,cat in (("g_ampa","input"),("g_nmda","input"),("g_gaba","input"),("i_ext","input"),("v_d","out"),("v_a","out"),("v_s_pre_reset","out"),("theta_eff","out"),("s","out"),("margin",None)):
                        x=np.concatenate([unpack(aa[k][cat][field] if cat else aa[k][field]).reshape(-1) for k in common])
                        y=np.concatenate([unpack(bb[k][cat][field] if cat else bb[k][field]).reshape(-1) for k in common])
                        diff[field]=dict(median_abs_delta=float(np.median(np.abs(x-y))),max_abs_delta=float(np.max(np.abs(x-y))),
                                         l2_delta=float(np.linalg.norm(x-y)),n=len(x))
                    pairs.append(dict(split=split,factor=factor,arms=[a,b],tick=t,common_zones=len(common),diff=diff))
    amplitude=[]
    for split in ("fit","held"):
        for arm in ARMS:
            a=next(r for r in d["records"] if r["split"]==split and r["factor"]==.25 and r["arm"]==arm)
            b=next(r for r in d["records"] if r["split"]==split and r["factor"]==1.25 and r["arm"]==arm)
            aa={(p["tick"],p["zone"]):p for p in a["pools"]};bb={(p["tick"],p["zone"]):p for p in b["pools"]}
            for t in range(1,5):
                common=[k for k in aa.keys()&bb.keys() if k[0]==t];diff={}
                if not common:
                    amplitude.append(dict(split=split,arm=arm,tick=t,common_zones=0,diff={}))
                    continue
                for field,cat in (("g_ampa","input"),("g_nmda","input"),("g_gaba","input"),("i_ext","input"),("v_d","out"),("v_a","out"),("margin",None)):
                    x=np.concatenate([unpack(aa[k][cat][field] if cat else aa[k][field]).reshape(-1) for k in common])
                    y=np.concatenate([unpack(bb[k][cat][field] if cat else bb[k][field]).reshape(-1) for k in common])
                    diff[field]=dict(median_abs_delta=float(np.median(np.abs(x-y))),max_abs_delta=float(np.max(np.abs(x-y))),l2_delta=float(np.linalg.norm(x-y)),n=len(x))
                amplitude.append(dict(split=split,arm=arm,tick=t,common_zones=len(common),diff=diff))
    return dict(by_factor=stats,phase_pairs=pairs,amplitude_pairs=amplitude)

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();source=json.loads(lzma.open(a.source).read());out=[]
    for r in source:
        req(r["status"]=="complete","original owner not complete")
        d=run_owner(r,a.assets);out.append(d)
        # Preserve raw completed or refusal receipts even on analysis failure.
        a.out.write_bytes(lzma.compress(json.dumps(out,separators=(",",":"),allow_nan=False).encode(),preset=3))
        if d["status"]=="complete":d["analysis"]=summary(d)
        a.out.write_bytes(lzma.compress(json.dumps(out,separators=(",",":"),allow_nan=False).encode(),preset=3))
        print(d["seed"],d["status"],d["physical_ticks"],d.get("error"),flush=True)
        if d["status"]!="complete":raise SystemExit(1)
if __name__=="__main__":main()
