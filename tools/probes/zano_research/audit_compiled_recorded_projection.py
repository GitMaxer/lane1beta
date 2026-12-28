"""Explicit synthetic and optional fresh public-BPE actual Flat changed-field audit."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch

from ziwago.cortex.moe_cortex import CorticalSynapticMesh, MeshChemicalSnapshot
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256
from .recorded_projection import Recorder
from .compiled_recorded_projection import qualify_compiled
from .audit_recorded_projection import PUBLIC_BPE, PROMPTS


def synthetic():
    rows=[]
    for seed,z,n,k,ticks in ((71,4,256,4,20),(83,8,512,6,16),(97,12,1024,8,12)):
        owner=CorticalSynapticMesh(z,n,seed=seed,connections_per_source=k,collect_telemetry=True)
        gen=torch.Generator().manual_seed(seed+917)
        rec=Recorder(owner,ticks)
        value=torch.rand(z,1,n,generator=gen)
        with rec.capture():
            for tick in range(ticks):
                # Held, sparse, dense and changing qualification independent
                # of electrical projection; rotate non-neutral NE and ACh.
                if tick%5 in (1,4):
                    value=value.clone()
                    for q in range(z):
                        value[q,0,(tick+31*q)%n]=float((tick%3)+1)/3
                if tick%5==3:
                    value=torch.rand(z,1,n,generator=gen)*1.9
                chemistry=MeshChemicalSnapshot(tick,"awake",
                    {"ach":.3+.04*tick,"p_release":1.+.03*tick,"ne":.1+.05*tick,
                     "da_phasic":.1,"nmda_gain":1.},
                    torch.stack((torch.linspace(.35,.95,z),torch.linspace(.01,.21,z),
                                 torch.full((z,),.1+.01*tick)),dim=1),{"ne":.3})
                weights=torch.linspace(.4,1.,z)*(1.-.01*tick)
                owner.integrate(value,weights,chemistry,tick,capture_eligibility=True,
                                prediction_error_by_zone=torch.linspace(.2,.8,z))
        result=qualify_compiled(rec.segments)
        result["seed"]=seed;result["panel"]="synthetic_current_field"
        result["retained_recorded_tensor_bytes"]=rec.retained_tensor_bytes
        rows.append(result)
    return rows


def flat(assets):
    source=Path(assets)/"data"/"gpt2"
    for filename,digest in PUBLIC_BPE.items():
        if hashlib.sha256((source/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError("exact public GPT2 assets required")
    rows=[]
    for seed in (71,83):
        with tempfile.TemporaryDirectory(prefix="zano-compiled-flat-") as directory:
            root=Path(directory);target=root/"data"/"gpt2";target.mkdir(parents=True)
            for filename in PUBLIC_BPE:shutil.copyfile(source/filename,target/filename)
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,
                    seed=seed,cortical_shape=(4,256),speech_representation="coincidence",
                    collect_telemetry=True)
            try:
                core.dialogue_writes_enabled=False;core.online_learning_enabled=False
                ids=[core.encode_text(s) for s in PROMPTS]
                candidates=sorted({t for row in ids for t in row}|{core.eos_token_id})
                core.spiking_language_loop.ensure_tokens(candidates)
                core.learning_enabled=False;core.life.learning_enabled=False
                core.spiking_language_loop.learning_enabled=False
                core.external_online_learning_allowed=False
                anchor=data_sha256(core.export_runtime_state())
                for i,prompt in enumerate(PROMPTS):
                    with core.evaluation_context(strict_content=True):
                        rec=Recorder(core.moe_cortex.synaptic_mesh,128,read_only_core=core)
                        with rec.capture():
                            out=core.pure_neural_generate_response(prompt,max_tokens=2)
                        result=qualify_compiled(rec.segments)
                        result.update(seed=seed,panel="free_generation",prompt_index=i,
                                      finish=out["generation_finish_reason"])
                    assert data_sha256(core.export_runtime_state())==anchor
                    result["anchor_restored"]=True
                    result["retained_recorded_tensor_bytes"]=rec.retained_tensor_bytes
                    rows.append(result)
                with core.evaluation_context(strict_content=True):
                    rec=Recorder(core.moe_cortex.synaptic_mesh,128,read_only_core=core)
                    windows=[]
                    with rec.capture():
                        for prompt_ids in (*ids,*ids):
                            x=core.compute_stimulus_vec64(prompt_ids)
                            out=core.life.present(core,x,plastic_override=False,
                                                  hippocampal_learning_override=False)
                            windows.append({"ticks":len(out.zone_event_frames),
                                            "has_event":any(bool((f.mesh_final_source>=0).any())
                                                            for f in out.zone_event_frames)})
                    result=qualify_compiled(rec.segments)
                    result.update(seed=seed,panel="native_sensory_windows",windows=windows)
                assert data_sha256(core.export_runtime_state())==anchor
                result["anchor_restored"]=True
                result["retained_recorded_tensor_bytes"]=rec.retained_tensor_bytes
                rows.append(result)
            finally:core.close()
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path)
    parser.add_argument("--flat-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    rows=[] if args.flat_only else synthetic()
    if args.assets is not None:rows.extend(flat(args.assets))
    if not rows:raise ValueError("no requested audit")
    print(json.dumps({"scope":"detached current native field qualification, no live C hook",
                      "public_assets":PUBLIC_BPE if args.assets else None,"rows":rows},indent=2))


if __name__=="__main__":main()
