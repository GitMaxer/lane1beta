"""One-pass teacher observations and two SWS budgets on a real training shard.

No examples from validation. The first matching short QA pairs are used in
source order, irrespective of how well they are generated. Outputs are novel
only in the sense of free decoding, not new questions.
"""
import argparse
from pathlib import Path
import json
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from docs.archive.connectome.tools.connectome_transfer import emit, sha, GPT2Codec, SpikingConnectome, FACTS


def examples(directory, codec, count):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = directory / manifest["train"]["file"]
    assert manifest["tokenizer_sha256"] == codec.sha256
    assert sha(path) == manifest["train"]["sha256"]
    data = np.memmap(path, mode="r", dtype=np.uint16)
    out = []
    left = 0
    for i, stop in enumerate(np.flatnonzero(data == codec.eos_token_id)):
        ids = data[left:int(stop)].tolist()
        left = int(stop) + 1
        if not 4 <= len(ids) <= 80:
            continue
        text = codec.decode(ids)
        if not text.startswith("Пользователь:") or text.count("\nАссистент:") != 1:
            continue
        head, sep, body = text.partition("\nАссистент:")
        prefix = codec.encode(head + sep)
        target = codec.encode(body)
        if 2 <= len(target) <= 16 and len(prefix) <= 64 and prefix + target == ids:
            out.append((i, prefix, target))
            if len(out) == count:
                emit("selection", doc_count=i+1, eligible=len(out), positions=sum(len(t)+1 for _,_,t in out),
                     train_sha=manifest["train"]["sha256"], source=str(path))
                return out
    raise RuntimeError(f"Only {len(out)} eligible documents")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(3)
    codec = GPT2Codec(tokenizer_dir=args.tokenizer_dir)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    assert ck["tokenizer_sha256"] == codec.sha256
    model = SpikingConnectome.from_checkpoint(ck).eval()
    assert not len(model.ca3) and not model._dg_synapses and not model._online_token_deltas
    emit("parent", sha256=sha(args.checkpoint), rank=int(model.plastic_a.any(dim=0).sum()))
    pairs = examples(args.data, codec, args.count)
    old = [(-i-1, codec.encode(p), codec.encode(t)) for i, (p,t,_,_) in enumerate(FACTS)]
    def score(m, arm, rows):
        exact = 0
        for doc, prefix, answer in rows:
            pred, meta = m.generate_live(prefix, max_new_tokens=24, temperature=0,
                                         repetition_penalty=1, use_ca3=False)
            hit = pred == answer and meta["finish_reason"]=="eos"
            exact += int(hit)
            emit("reply", arm=arm, doc=doc, question=codec.decode(prefix), target=codec.decode(answer),
                 prediction=codec.decode(pred), exact=hit, **meta)
        emit("score", arm=arm, hits=exact, total=len(rows))

    score(model, "before", pairs)
    for doc, prefix, target in pairs:
        teach = model.teach_episode_live(prefix, target, lr=.8, store_ca3=False)
        emit("teach", doc=doc, **teach)
    snap = model.export_checkpoint(codec.sha256)
    n_traces = sum(e.get("cortical_trace") is not None for e in snap["dg_synapses"])
    for arm in ("fixed", "reserved"):
        branch = SpikingConnectome.from_checkpoint(snap).eval()
        if arm == "reserved":
            branch.reserve_cortical_rank(min(branch.spike_key_dim, branch.cfg.plastic_rank + n_traces))
        sleep = branch.sleep_consolidate(None, current_ado=.35)
        emit("sleep", arm=arm, capacity=branch.cfg.plastic_rank, **sleep)
        cortex = SpikingConnectome.from_checkpoint(branch.export_checkpoint(codec.sha256, cortex_only=True)).eval()
        score(cortex, arm, pairs)
        score(cortex, arm+"_prior", old)
        del branch, cortex


if __name__ == "__main__":
    main()
