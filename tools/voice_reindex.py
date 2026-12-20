"""Rebuild only the CA3 SDR and usage from the original training prompts."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--data",type=Path,required=True)
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Choose a new file to preserve existing weights")
    v.verify_limiter()
    sys.path.insert(0,str(v.ROOT))
    import torch
    torch.set_grad_enabled(False)
    data = torch.load(args.model,map_location="cpu",weights_only=True)
    if data["format"]!="mesh-voice-2" or data["cfg"].get("address","bpe")!="bpe":
        raise ValueError("Expected a v2 profile with native BPE addresses")
    data["cfg"] = dict(data["cfg"],address="word-on-empty-v1")
    core = v.build(data["cfg"])
    if (v.frozen(core)!=data["frozen"] or data["tokenizer"]!=core.tokenizer_sha256
            or data["architecture_id"]!=core.spiking_language_loop.architecture_id):
        raise ValueError("Incompatible model")
    ro = core.dendritic_plateau_readout
    prompts = [(p,None) for p,_ in v.read(args.data)]
    v.imprint(core,prompts)
    old = data["memory"]
    if len(prompts)!=len(ro.w_ca3_attractors):
        raise ValueError("Reindex requires one training prompt for each distinct pole")
    for k in ("w_ca3_attractors","w_ca3_salience"):
        if not torch.equal(old[k],getattr(ro,k)):
            raise ValueError("Prompt order or dense CA3 bank changed")
    changed = (ro.w_ca3_sdr!=old["w_ca3_sdr"]).any(dim=1).nonzero().flatten().tolist()
    old_hash = v.fingerprint(old["w_ca3_sdr"],old["sdr_column_usage"])
    for k in ("w_ca3_sdr","sdr_column_usage"):
        old[k] = getattr(ro,k).clone()
    with args.destination.open("xb") as f:
        torch.save(data,f)
    v.record(stage="reindex", changed=changed, size=len(prompts), projector=v.fingerprint(data["W"]),
             dense=v.fingerprint(old["w_ca3_attractors"]), previous=old_hash,
             current=v.fingerprint(old["w_ca3_sdr"],old["sdr_column_usage"]))


if __name__=="__main__":
    main()
