#!/usr/bin/env python3
"""Profile preparation and one native training wave per requested JSONL record.

python tools/probes/train_step_profile.py --curriculum train.jsonl --records 1
"""
from __future__ import annotations

import argparse
import cProfile
import io
from itertools import islice
import json
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CURRICULUM = Path(r"D:\Ziwago18-storage\data\hf\squad\language_v19_v9_subset2500\train.jsonl")


def load_records(path: Path, limit: int) -> list[dict]:
    """Read only the requested nonempty prefix before building the organism."""
    if type(limit) is not int or limit < 1:
        raise ValueError("record limit must be positive")
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in islice((s for s in source if s.strip()), limit)]
    if not rows:
        raise ValueError("empty curriculum")
    return rows


def peak_rss_bytes():
    """Process high-water mark including construction. Omit unsupported units."""
    if sys.platform not in ("linux", "darwin"):
        return None
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform == "linux" else 1)


def profile_record(core, item, pair_type):
    start = time.perf_counter()
    question = core.encode_text(item["prompt"])
    response = core.encode_text(item["response"])
    pair = pair_type(item["source"], question, response, quality_reward_hint=2.0)
    before = int(core.chemistry.tick)
    prepared = time.perf_counter()
    result = core.train_wave_with_neuromodulator_reward([pair], wave_idx=1)
    elapsed = time.perf_counter() - prepared
    ticks = int(core.chemistry.tick) - before
    if ticks < 0:
        raise RuntimeError("training clock moved backwards")
    return {"seconds": elapsed, "prepare_seconds": prepared - start, "ticks": ticks,
            "seconds_per_tick": elapsed / ticks if ticks else None, "phase": core.chemistry.phase,
            "prompt_tokens": len(question), "response_tokens": len(response),
            "trained": result.get("dendritic_pairs_trained"),
            "spiking_updates": result.get("spiking_token_updates"),
            "eventless": result.get("spiking_eventless_tokens"),
            "peak_rss_bytes": peak_rss_bytes()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curriculum", type=Path, default=CURRICULUM)
    parser.add_argument("--assets", type=Path, default=ROOT, help="root containing data/gpt2")
    parser.add_argument("--records", type=int, default=1)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.records, args.top, args.threads) < 1:
        parser.error("--records, --top and --threads must be positive")

    started = time.perf_counter()
    try:
        records = load_records(args.curriculum, args.records)
    except (OSError, ValueError) as error:
        parser.error(f"cannot read --curriculum {args.curriculum}: {error}")
    read_seconds = time.perf_counter() - started
    for i, record in enumerate(records):
        if not isinstance(record, dict) or not all(isinstance(record.get(k), str) and record[k].strip()
                                                   for k in ("source", "prompt", "response")):
            parser.error(f"record {i} requires strings for source, prompt and response (nonempty)")

    import torch
    torch.set_num_threads(args.threads)
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant
    from ziwago.app.data import TokenizedDialogPair

    started = time.perf_counter()
    with ZiwagoBiologicalSNNAssistant(root=args.assets, checkpoint_path=None, workers=1,
                                     cpu_threads=args.threads, seed=20261116, runtime_version=20,
                                     auto_load_checkpoint=False) as assistant:
        core = assistant.organism
        print(json.dumps({"stage": "constructed", "seconds": time.perf_counter() - started,
                          "read_seconds": read_seconds, "records": len(records),
                          "torch": str(torch.__version__), "threads": torch.get_num_threads(),
                          "device": str(core.spiking_language_loop.w_projector.device),
                          "peak_rss_bytes": peak_rss_bytes()}), flush=True)
        profiler = cProfile.Profile()
        try:
            for index, item in enumerate(records):
                row = profiler.runcall(profile_record, core, item, TokenizedDialogPair)
                print(json.dumps({"stage": "record", "record": index, **row},
                                 ensure_ascii=False, allow_nan=False), flush=True)
        finally:
            stream = io.StringIO()
            stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
            stats.print_stats(args.top)
            print(stream.getvalue(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
