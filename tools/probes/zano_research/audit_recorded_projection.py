"""Fresh untrained native Flat with public GPT2 assets; no private checkpoint.

The original generation is unmodified apart from recording genuine Mesh
calls. Detached qualification never feeds logits, text or replay state
back into Flat. Only aggregate counts and measured replay timings escape.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256
from .recorded_projection import Recorder

PUBLIC_BPE={
    "vocab.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    "merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
}
PROMPTS=("The blue cup rests beside a copper lantern.","A small bridge crosses the quiet stream.")


def run(assets):
    torch.set_num_threads(1)
    source=Path(assets)/"data"/"gpt2"
    for filename,digest in PUBLIC_BPE.items():
        if hashlib.sha256((source/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError("this audit requires the exact public GPT2 BPE assets")
    rows=[]
    for seed in (71,83):
        # Never instantiate against a private G3 root or mutate shared assets.
        with tempfile.TemporaryDirectory(prefix="zano-flat-record-") as directory:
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
                assert core.spiking_language_loop.token_ids==candidates
                core.learning_enabled=False;core.life.learning_enabled=False
                core.spiking_language_loop.learning_enabled=False
                core.external_online_learning_allowed=False
                anchor=data_sha256(core.export_runtime_state())
                for i,prompt in enumerate(PROMPTS):
                    with core.evaluation_context(strict_content=True):
                        mesh=core.moe_cortex.synaptic_mesh
                        rec=Recorder(mesh,128,read_only_core=core)
                        with rec.capture():
                            out=core.pure_neural_generate_response(prompt,max_tokens=2)
                        report=rec.report()
                        report.update(seed=seed,panel="free_generation",prompt_index=i,main_beam_entered=out["main_beam_entered"],
                                      finish=out["generation_finish_reason"],
                                      registered_candidates=len(core.spiking_language_loop.token_ids))
                    assert data_sha256(core.export_runtime_state())==anchor
                    report["anchor_restored"]=True
                    rows.append(report)
                # Independent physical sensory presentation: distinguish
                # early free stop from the ordinary continuing native
                # clock. No forced routing, input spikes, or teacher label.
                with core.evaluation_context(strict_content=True):
                    mesh=core.moe_cortex.synaptic_mesh
                    rec=Recorder(mesh,128,read_only_core=core)
                    windows=[]
                    with rec.capture():
                        for prompt_ids in (*ids,*ids):
                            x=core.compute_stimulus_vec64(prompt_ids)
                            out=core.life.present(core,x,plastic_override=False,
                                                  hippocampal_learning_override=False)
                            windows.append(dict(ticks=len(out.zone_event_frames),
                                                has_event=any(bool((f.mesh_final_source>=0).any())
                                                              for f in out.zone_event_frames)))
                    report=rec.report();report.update(seed=seed,panel="native_sensory_windows",
                                                windows=windows,registered_candidates=len(candidates))
                assert data_sha256(core.export_runtime_state())==anchor
                report["anchor_restored"]=True
                rows.append(report)
            finally:core.close()
    return dict(scope="fresh full native Flat constructor, public GPT2 codec, 4x256, untrained selective candidate; detached Mesh replay only; no G3/language claim",public_asset_sha256=PUBLIC_BPE,
                geometry=[4,256],rows=rows,total_ticks=sum(r["ticks"] for r in rows),
                total_native_rows=sum(r["native_projected_rows"] for r in rows),
                total_projected_rows=sum(r["projected_rows"] for r in rows),
                total_held_adjacent=sum(r["held_adjacent"] for r in rows),
                total_effective_field_held_adjacent=sum(r["effective_field_held_adjacent"] for r in rows),
                total_raw_all_zone_spikes_held_adjacent=sum(r["raw_all_zone_spikes_held_adjacent"] for r in rows),
                total_non_neutral_ne_ticks=sum(r["neutral_ne_false_ticks"] for r in rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(run(args.assets),indent=2,allow_nan=False))


if __name__=="__main__":main()
