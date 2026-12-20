"""Prospective 8-turn blocks, continuous physiology within each block, fixed W."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from probe_voice_delivery import parent_id


def blocks(rows):
    # The first block interleaves participants instead of grouping the two
    # directions by pair. Ask about each role exactly as often as the other.
    held = [r for r in rows if r["split"]=="heldout"]
    if len(held)!=8:
        raise ValueError("Expected the locked crossed role task")
    order=[0,5,3,6,1,4,2,7]
    normal=[(held[i]["prompt"],held[i]["answer"]) for i in order]
    item=[(p.replace("book","pen"),a) for p,a in normal]
    shifted=[(p.removeprefix("Today "),a) for p,a in normal]
    if len(set(p for p,_ in normal+item+shifted))!=24:
        raise ValueError("Missing or repeated probe")
    return {"dialogue": normal, "object": item, "shift": shifted}


def new_blocks(rows):
    """Untrained paraphrases. Never supplied to the training path."""
    examples = blocks(rows)["dialogue"]
    result = {"time_object": [], "short_verb": [], "reverse_construction": []}
    for prompt, answer in examples:
        statement, question = prompt.split(". ")
        _, giver, _, receiver, _, _ = statement.split()
        result["time_object"].append(
            (prompt.replace("Today", "Yesterday").replace("book","gift"), answer))
        result["short_verb"].append(
            (prompt.removeprefix("Today ").replace("gave","handed").replace("book","letter"),
             answer))
        result["reverse_construction"].append(
            (f"Today {receiver} received a book from {giver}. {question}", answer))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("--data",type=Path,default=Path(__file__).with_name("voice_role_crossed.json"))
    parser.add_argument("--ablate",action="store_true")
    parser.add_argument("--new-blocks",action="store_true")
    args=parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    data=torch.load(args.model,map_location="cpu",weights_only=True)
    cfg=data["cfg"]
    if cfg["query_preparation_mode"] not in ("consistent", "phase"):
        raise ValueError("Expected a trained consistent query path")
    core=voice.build(cfg)
    voice.restore(core,data,"native")
    if args.ablate and args.new_blocks:
        parser.error("Use --ablate with the original dialogue only")
    plans=(new_blocks if args.new_blocks else blocks)(voice.read(args.data))
    if args.ablate:
        plans["native-query"]=plans["dialogue"]
    parent=parent_id(core)
    for name,pairs in plans.items():
        local=dict(cfg,query_preparation_mode="native") if name=="native-query" else cfg
        with core.evaluation_context():
            for prompt,expected in pairs:
                result=voice.generate(core,prompt,local,8,continuous=True)
                gold=core.encode_text(expected)+[core.eos_token_id]
                voice.record(stage="transfer",condition=name,expected=expected,
                             exact=result["ids"]==gold,first=result["ids"][:1]==gold[:1],**result)
        if parent_id(core)!=parent or not torch.equal(data["W"],core.spiking_language_loop.w_projector):
            raise RuntimeError("Branch state escaped")
    if data["frozen"]!=voice.frozen(core):
        raise RuntimeError("Frozen weights changed")
    voice.record(stage="checked",parent=parent,projector=voice.fingerprint(data["W"]))


if __name__=="__main__":
    main()
