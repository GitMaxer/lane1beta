"""Actual disposable Flat chemistry read/intervention feeding a detached codec policy.

Real zone ATP/Ado tensors are temporarily perturbed and restored. No physical
tick, no native weight/memory update. Role coactivations are authored synthetic,
not discovered native semantic roles. Real input geometry rank is a separate
diagnostic; a chemical policy change is not native cognition qualification.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import numpy as np

from .native_probe import ASSETS,corpus
from .native_morph_probe import _feature
from .metric_geometry import dimension_report
from .resonant_binding import learn_layout,choose_width,metabolism_from_arrays
from .resonance_benchmark import episodes


def _array(t):
    return t.detach().double().cpu().contiguous().numpy().copy()


def run(core,seed,torch):
    chem=core.chemistry
    clocks=(int(chem.tick),int(core.moe_cortex.global_clock_tick))
    rows,_,_,receipt=corpus(core)
    geometry={}
    for arm in ("stock64","ordered64"):
        f=np.stack([_feature(r.views,arm) for r in rows["fit"]])
        h=np.stack([_feature(r.views,arm) for r in rows["test"]])
        geometry[arm]=dimension_report(f,h)
    a0=chem.zone_atp.detach().clone();d0=chem.zone_ado.detach().clone()
    ra,rd=_array(a0),_array(d0)
    # Check directly stored chemistry tensors besides the two targeted arrays.
    # This is deliberately not a full native-state or checkpoint digest.
    targets={chem.zone_atp.data_ptr(),chem.zone_ado.data_ptr()}
    def other_sha():
        h=sha256(); names=[]
        for name,value in sorted(vars(chem).items()):
            if torch.is_tensor(value) and value.data_ptr() not in targets:
                arr=_array(value);h.update(name.encode());h.update(str(arr.shape).encode());h.update(arr.tobytes())
                names.append(name)
        return h.hexdigest(),names
    other0,names=other_sha()
    context="detached-authored-role-coactivation/v1"
    fit,cal,held=episodes(seed,context)
    layout=learn_layout("native-policy-"+str(seed),context,fit,cal)
    same_sha=layout.digest()
    # Same immutable role paths and same layout in both interventions.
    easy,wide=held[0].paths,held[-1].paths
    def measure():
        a,d=_array(chem.zone_atp),_array(chem.zone_ado)
        state=metabolism_from_arrays(a,d,ra,rd)
        return {"atp":a.tolist(),"ado":d.tolist(),"normalized":asdict(state),
                "ceiling":state.ceiling(),"easy":choose_width(layout,easy,state),
                "wide":choose_width(layout,wide,state)}
    high=measure()
    try:
        with torch.no_grad():
            chem.zone_atp.mul_(.5)
            chem.zone_ado.add_(.5)
        low=measure()
        other_low,_=other_sha()
        if other_low!=other0:raise RuntimeError("other directly stored chemical tensors changed")
    finally:
        with torch.no_grad():
            chem.zone_atp.copy_(a0);chem.zone_ado.copy_(d0)
    recovered=measure()
    after=(int(chem.tick),int(core.moe_cortex.global_clock_tick))
    if after!=clocks:raise RuntimeError("input-only/chemistry test advanced physical clocks")
    if recovered!=high or other_sha()[0]!=other0 or not torch.equal(chem.zone_atp,a0) or not torch.equal(chem.zone_ado,d0):
        raise RuntimeError("chemistry intervention not restored exactly")
    if layout.digest()!=same_sha:raise RuntimeError("layout mutated by read")
    return {"actual_geometry":geometry,"input_receipt":receipt,"clocks_before":clocks,"clocks_after":after,
            "layout_sha":same_sha,"layout_unchanged":True,"chemistry_exact_restore":True,
            "other_direct_chemistry_tensor_names":names,"other_direct_chemistry_tensor_sha":other0,
            "high":high,"low":low,"recovered_equal":recovered==high,
            "physical_energy_measured":False,"scope":"native actual chemistry -> detached role layout policy; no native semantic write"}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True);p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[8311,8317]);a=p.parse_args()
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    for name,digest in ASSETS.items():
        if sha256((a.assets/"data"/"gpt2"/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError("GPT2 asset SHA mismatch")
    torch.set_num_threads(1)
    output={"scope":"actual disposable Flat input/ATP-Ado intervention, detached policy only","assets":ASSETS,"seeds":{}}
    for seed in a.seeds:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
                  speech_representation="coincidence",collect_telemetry=False)
        try:r=run(core,seed,torch)
        finally:core.close()
        output["seeds"][str(seed)]=r
        print(seed,"actual geometry",r["actual_geometry"],"metabolic",
              {"high":[r["high"]["easy"]["width"],r["high"]["wide"]["width"]],
               "low":[r["low"]["easy"]["width"],r["low"]["wide"]["width"]],
               "restored":r["recovered_equal"],"clocks":r["clocks_after"]},flush=True)
    a.out.write_text(json.dumps(output,indent=2,allow_nan=False))

if __name__=="__main__":main()
