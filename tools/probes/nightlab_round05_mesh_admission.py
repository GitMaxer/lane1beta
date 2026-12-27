"""Prior native Mesh method vs candidate, raw malformed receipts and cost."""
import argparse
import ast
import json
from pathlib import Path
import statistics
import time
import warnings

import torch

from ziwago.cortex import moe_cortex as mc
from ziwago.organism.trainer_handoff import data_sha256


def method(path):
    tree=ast.parse(Path(path).read_text(),filename=str(path))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="CorticalSynapticMesh")
    fun=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="integrate")
    scope=dict(vars(mc))
    exec(compile(ast.Module(body=[fun],type_ignores=[]),str(path),"exec"),scope)
    return scope["integrate"]


def digest(obj):return data_sha256(mc.export_runtime_tree(obj))


def rejected_rows(old):
    rows=[]
    for field in ("imaginary_spike","bad_float_target","complex_weight","wrong_eligibility_shape","ne_sum","telemetry_alias"):
        arms=[]
        for name,fn in (("prior",old),("candidate",mc.CorticalSynapticMesh.integrate)):
            m=mc.CorticalSynapticMesh(2,8,seed=41,connections_per_source=2,collect_telemetry=True)
            s=torch.ones(2,2,8); w=torch.tensor([.7,.3]); pred=torch.tensor([.3,.7])
            chem=mc.MeshChemicalSnapshot(1,"awake",{"ne":.3},torch.ones(2,3))
            if field=="imaginary_spike":s=torch.complex(s,torch.full_like(s,float("nan")))
            elif field=="bad_float_target":m.zone_targets=m.zone_targets.float()+.1
            elif field=="complex_weight":
                m.zone_connection_weights=torch.complex(m.zone_connection_weights,
                                                        torch.ones_like(m.zone_connection_weights))
            elif field=="wrong_eligibility_shape":m.eligibility=m.eligibility[...,:1]
            elif field=="ne_sum":
                chem=mc.MeshChemicalSnapshot(1,"awake",{"ne":1.5e308},torch.ones(2,3),
                                              reference_state={"ne":1.5e308})
            pre=digest(m)
            arm=dict(name=name)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out=fn(m,s,w,chem,1,capture_eligibility=True,prediction_error_by_zone=pred)
                arm.update(admitted=True,activity_sum=float(out.activity.sum()),
                           ne_gain=out.ne_surprise_gain_by_zone.tolist(),
                           eligibility_sum=float(m.eligibility.sum()),
                           owner_after=digest(m))
                if field=="telemetry_alias":
                    old_sha=digest(m);out.telemetry["output_pattern_norm"]=-100.
                    arm["owner_changed_by_returned_receipt"]=digest(m)!=old_sha
            except (ValueError,TypeError,RuntimeError) as exc:
                arm.update(admitted=False,error_type=type(exc).__name__,error=str(exc))
            arm.update(tick=m.last_tick_id,batch=int(m.population_state.shape[0]),
                       owner_changed=digest(m)!=pre)
            arms.append(arm)
        rows.append(dict(field=field,arms=arms))
    return rows


def cost(old):
    rows=[]
    g=torch.Generator().manual_seed(307)
    for batch in (1,8):
        s=(torch.rand(16,batch,1024,generator=g)<.05).float(); w=torch.rand(16,generator=g)
        samples=[]
        fs={"prior":old,"candidate":mc.CorticalSynapticMesh.integrate}
        for repeat in range(10):
            times={}
            receipts={}
            for name in (("prior","candidate") if repeat%2==0 else ("candidate","prior")):
                m=mc.CorticalSynapticMesh(16,1024,seed=19,connections_per_source=4)
                fn=fs[name]
                for i in range(1,11): fn(m,s,w,None,i)
                start=time.perf_counter()
                for i in range(11,111):o=fn(m,s,w,None,i)
                times[name]=(time.perf_counter()-start)*10  # ms/call
                receipts[name]=[digest(m),digest(o)]
            assert receipts["prior"]==receipts["candidate"]
            samples.append(times)
        rows.append(dict(batch=batch,prior_ms=statistics.median(s["prior"] for s in samples),
            candidate_ms=statistics.median(s["candidate"] for s in samples),
            paired_ratio=statistics.median(s["candidate"]/s["prior"] for s in samples),
            repeated_exact_pairs=10))
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--baseline-source",required=True)
    arg=p.parse_args();torch.set_num_threads(2);old=method(arg.baseline_source)
    print(json.dumps(dict(torch=torch.__version__,reproductions=rejected_rows(old),native_cost=cost(old)),
                     sort_keys=True,allow_nan=False,separators=(",",":")))
