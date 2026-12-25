"""Run with tools/limited_run.py. Evaluate a disposable cortical transfer with no text replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from docs.archive.connectome import SpikingConnectome
from docs.archive.connectome.corpus import GPT2Codec
from docs.archive.connectome.probes import probe_mode_equivalence


def emit(stage, **values):
    print(json.dumps({"stage": stage, **values}, ensure_ascii=False, allow_nan=False), flush=True)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


FACTS = (
    ("Пользователь: Что такое вода?\nАссистент:", " Вода — это прозрачная жидкость без цвета, вкуса и запаха.",
     "Пользователь: Дай определение воды.\nАссистент:", "Пользователь: Что такое огонь?\nАссистент:"),
    ("Which vials does protocol X use?", " red vials.", "What vials are used by protocol X?",
     "Which vials does protocol Z use?"),
    ("Where is the spare sensor kept?", " blue drawer.", "Where do we store the spare sensor?",
     "Where is the spare battery kept?"),
)


def measure(model, codec, arm, lr, *, controls=True):
    for group, (prompt, answer, reword, neighbor) in enumerate(FACTS):
        target = codec.encode(answer) + [codec.eos_token_id]
        queries = {"taught": prompt}
        if controls:
            queries.update(reword=reword, neighbor=neighbor)
            if arm == "cortex_only":
                queries["metabolism"] = prompt
        for kind, q in queries.items():
            ids = codec.encode(q)
            out, info = model.generate_live(ids, max_new_tokens=24, temperature=0, repetition_penalty=1,
                                            use_ca3=False, update_physiology=kind == "metabolism")
            got = out + ([codec.eos_token_id] if info["finish_reason"] == "eos" else [])
            first_error = next((i for i, t in enumerate(target) if i >= len(got) or got[i] != t), None)
            rec = dict(group=group, arm=arm, kind=kind, lr=lr, q=q, taught=answer, reply=codec.decode(out),
                       exact_including_eos=got == target, first_error=first_error,
                       finish=info["finish_reason"], no_events=info["no_event_steps"],
                       cortical_gate_steps=info["cortical_gate_steps"], atp=info["final_atp"],
                       ado=info["final_ado"])
            if kind not in ("neighbor", "metabolism"):
                x = torch.tensor([ids + target[:-1]])
                logits = model.forward_sequence(x, collect_stats=False)[0][0, -len(target):]
                rec.update(target_tokens=len(target), ce=float(F.cross_entropy(logits, torch.tensor(target))),
                           correct=int(logits.argmax(-1).eq(torch.tensor(target)).sum()),
                           first_rank=1 + int((logits[0] > logits[0, target[0]]).sum()))
            emit("reply", **rec)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--evolve-encoding", action="store_true")
    parser.add_argument("--paired-replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(42)
    codec = GPT2Codec(tokenizer_dir=args.tokenizer_dir)
    initial = sha(args.checkpoint)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    assert ck["tokenizer_sha256"] == codec.sha256 and ck["config"]["spike_only"]
    assert not ck["dg_synapses"] and not ck["online_token_deltas"] and not ck["ca3"]["episodes"]
    emit("parent", sha256=initial, checkpoint=str(args.checkpoint), evolve_encoding=args.evolve_encoding,
         paired_replay=args.paired_replay)
    reference = SpikingConnectome.from_checkpoint(ck).eval().state_dict()
    for lr in (.12, .8):
        model = SpikingConnectome.from_checkpoint(ck).eval()
        if lr == .12:
            measure(model, codec, "base", None)
        for group, (prompt, answer, _, _) in enumerate(FACTS):
            teach = model.teach_episode_live(codec.encode(prompt), codec.encode(answer), lr=lr,
                                             store_ca3=False, timestamp=group, update_physiology=args.evolve_encoding,
                                             paired_replay=args.paired_replay)
            emit("teach", group=group, lr=lr, **teach)
        measure(model, codec, "awake", lr, controls=False)
        # No possibility to recover targets from CA3 or to re-tokenize prompts during replay.
        report = model.sleep_consolidate(None, current_ado=.35)
        emit("sleep", lr=lr, **report)
        payload = model.export_checkpoint(codec.sha256, cortex_only=True)
        changed = [name for name, v in payload["state_dict"].items() if not torch.equal(v, reference[name])]
        assert set(changed) == {"plastic_a", "plastic_b"}, changed
        if lr == .8 and args.export:
            with args.export.open("xb") as f:
                torch.save(payload, f)
            payload = torch.load(args.export, map_location="cpu", weights_only=True)
        cortex = SpikingConnectome.from_checkpoint(payload).eval()
        assert not cortex._dg_synapses and not cortex._online_token_deltas and not len(cortex.ca3)
        emit("cortex_only", lr=lr, changed=changed, dg=0, ca3=0, sparse_motor=0,
             parity=probe_mode_equivalence(cortex, codec.encode(FACTS[0][0])))
        measure(cortex, codec, "cortex_only", lr)
        cortex.plastic_b.zero_()
        measure(cortex, codec, "cut_b", lr, controls=False)
        del model, cortex, payload
    assert sha(args.checkpoint) == initial
    emit("done", parent_unchanged=True)


if __name__ == "__main__":
    main()
