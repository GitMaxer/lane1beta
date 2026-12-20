"""Confirm frozen profile comparability on CPU, without building any organism."""
from pathlib import Path
import argparse
import sys
import json

sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    folder=parser.parse_args().folder
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    from ziwago.cognition.language.query_preparation import validate_phase_map
    def load(stem):
        return torch.load(folder/(stem+".pt"),map_location="cpu",weights_only=True)
    for model,seed in (("cross",42),("replica",43)):
        base=load(model)
        phase=load(f"phase{seed}")
        captures=[json.loads(line) for line in (folder/f"fit_phase{seed}.log").read_text(
            encoding="utf-8").splitlines() if line.startswith("{")]
        if [r["prompt"] for r in captures if r["stage"]=="capture"]!=[
                p for p,_ in voice.read(folder/"rehearsal.json")]:
            raise RuntimeError("Training stimuli changed")
        if not all(phase[k]==base[k] for k in ("frozen","ids","tokenizer","architecture_id")):
            raise RuntimeError("Mismatched frozen weights, vocabulary or feature layout")
        for key in voice.BANK:
            if not torch.equal(base["memory"][key],phase["memory"][key]):
                raise RuntimeError("Changed memory: "+key)
        if not torch.equal(base["statistics"]["counts"],phase["statistics"]["counts"]):
            raise RuntimeError("Unequal training coverage")
        ref=validate_phase_map(phase["phase_map"])
        voice.record(stage="profile",seed=seed,ids=phase["ids"],
                     W_delta=float((phase["W"]-base["W"]).norm()),
                     per_token_support=phase["statistics"]["counts"].tolist(),
                     phase_rms=ref["rms"].tolist(), frozen=phase["frozen"],
                     bank=voice.fingerprint(*(phase["memory"][k] for k in voice.BANK)))
    voice.record(stage="checked")


if __name__=="__main__":
    main()
