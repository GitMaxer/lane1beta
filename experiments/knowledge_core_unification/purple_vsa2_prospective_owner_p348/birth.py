"""Fresh Wave18 owner birth; monitored A and sealed disjoint confirmation B."""
from pathlib import Path
import argparse, json, random, hashlib, os
import numpy as np
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from .panel import make_manifest, score_panel
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair

SEEDS=(12101,12107,12109,12113,12119,12143)
RUNTIME=("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
ASSETS={"vocab.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783","merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"}
OLD=(("The lamp identified as quartz has a recorded color. Name it.","white"),
     ("What color was assigned to the quartz lamp?","white"),
     ("The lamp identified as obsidian has a recorded color. Name it.","black"),
     ("What color was assigned to the obsidian lamp?","black"))
OLD_HELD=(("State the recorded color of the quartz lamp.","white"),("Identify the specified obsidian lamp color.","black"))
A=tuple((t.format(name),label) for name,label in (("quartz","white"),("obsidian","black")) for t in
        ("For the lamp called {}, provide the stored colour.","Which color was registered for {}?","Look up the {} lamp recorded color."))
B=tuple((t.format(name),label) for name,label in (("quartz","white"),("obsidian","black")) for t in
        ("The {} lamp: recall its color from the record.","Retrieve the documented hue of the lamp named {}.","Give the remembered colour for the light designated {}."))
assert len({p for p,t in OLD+OLD_HELD+A+B})==18

def saved_json(path,obj):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n");os.replace(tmp,path)

def main():
    import torch,ziwago
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--root",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if runtime_package_sha256(a.root)!=RUNTIME or Path(ziwago.__file__).resolve().parents[1]!=a.root.resolve():
        raise ValueError("wrong pinned native runtime")
    for f,h in ASSETS.items():
        if hashlib.sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()!=h:
            raise ValueError("wrong pinned BPE asset")
    a.out.mkdir(parents=True,exist_ok=True)
    for f in (f"{a.seed}.json",f"{a.seed}.pt",f"{a.seed}-B-sealed.json",
              f"{a.seed}.tmp",f"{a.seed}-B-sealed.tmp"):
        if (a.out/f).exists():
            raise FileExistsError("preserve previous owner attempt: "+f)
    seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        loop=core.spiking_language_loop;loop.projector_optimizer="sgd";loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
        for q,t in OLD+OLD_HELD+A+B:core.encode_text(q);core.encode_text(t)
        # Freeze the scored manifests before training; B stays separate and
        # contributes no score to owner selection.
        manifests={"old":make_manifest(OLD+OLD_HELD,core.encode_text),
                   "monitor":make_manifest(A,core.encode_text)}
        start_pin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
        waves=[];evals=[];ticks=0
        for i in range(1,17):
            pairs=[TokenizedDialogPair("p348-"+str(j),core.encode_text(q),core.encode_text(t),quality_reward_hint=2.) for j,(q,t) in enumerate(OLD)]
            start=int(core.chemistry.tick)
            r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules="spiking,hippocampus")
            tick=int(core.chemistry.tick)-start;ticks+=tick
            waves.append(dict(wave=i,ticks=tick,updates=r.get("spiking_token_updates"),eventless=r.get("spiking_eventless_tokens")))
            print(seed,waves[-1],flush=True)
            if i in (4,8,16):
                groups={"old":test_rows(core,OLD+OLD_HELD,torch)}
                if i==16:groups["monitor"]=test_rows(core,A,torch)
                ticks+=sum(x["teacher"]["physical_ticks"]+x["free_physical_ticks"] for group in groups.values() for x in group)
                scores={g:score_panel(rows,manifests[g]) for g,rows in groups.items()}
                evals.append(dict(wave=i,groups=groups,scores=scores));print(seed,scores,flush=True)
        qualified=evals[-1]["scores"]=={"old":6,"monitor":6}
        pin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
        # B evaluation occurs for every attempted owner. It must not choose owner
        # or checkpoint; keep separately sealed and do not inspect until selection.
        confirmation=test_rows(core,B,torch)
        bticks=sum(x["teacher"]["physical_ticks"]+x["free_physical_ticks"] for x in confirmation)
        ticks+=bticks
        if data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))!=pin:
            raise RuntimeError("sealed B changed the selected owner")
        bpath=a.out/f"{seed}-B-sealed.json"
        saved_json(bpath,dict(seed=seed,state=pin,rows=confirmation,ticks=bticks))
        if qualified:
            cp=a.out/f"{seed}.pt";tmp=cp.with_suffix(".tmp")
            torch.save(dict(seed=seed,state=core.export_runtime_state(),pin=pin,torch=torch.random.get_rng_state(),numpy=np.random.get_state(),random=random.getstate()),tmp);os.replace(tmp,cp)
        saved_json(a.out/f"{seed}.json",dict(seed=seed,runtime=RUNTIME,assets=ASSETS,initial=start_pin,final_pin=pin,qualified=qualified,waves=waves,evaluations=evals,physical_ticks=ticks,confirmation_sha=hashlib.sha256(bpath.read_bytes()).hexdigest()))
    finally:core.close()
if __name__=="__main__":main()
