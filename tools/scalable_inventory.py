"""Count actual BPE demand and coverage before allocating a GPU. No torch import."""
from collections import Counter
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import scalable_learning as io
from ziwago.app.tokenizer import _bpe_encode_piece, _GPT2_PAT, _init_bpe_worker, _worker_bpe_state


def training_cost(paths, sha, demand, chunk, group_size):
    """Estimate cost from consecutive completed live sessions on this corpus."""
    first = last = None
    wall = 0.0
    phases = Counter()
    modules = Counter()
    for path in paths:
        start = finish = commit = None
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.startswith("{"):
                    continue
                row = json.loads(line)
                stage = row["stage"]
                if stage == "live_start":
                    if start is not None:
                        raise ValueError(f"Expected one live session per file: {path}")
                    start = row
                    plan = row["plan"]
                    if (plan["source"], plan["chunk"], plan["group_size"]) != (sha, chunk, group_size):
                        raise ValueError(f"Corpus or window limits differ: {path}")
                    if last and (last["clock"] != start["clock"] or last["progress"] != start["progress"]
                                 or first["plan"]["cfg"] != plan["cfg"]):
                        raise ValueError(f"Discontinuous live history: {path}")
                    first = first or start
                if stage == "commit":
                    commit = row
                if stage == "live_end":
                    finish = row
                if stage in ("learn", "revisit", "commit", "sleep_end"):
                    phases[stage] += row["seconds"]
                if stage == "learn":
                    modules.update(row["modules"])
        if not (start and finish and commit and finish["clock"] == commit["clock"]
                and finish["progress"] == commit["progress"]):
            raise ValueError(f"Session has no matching final commit: {path}")
        last = finish
        wall += finish["seconds"]
    def delta(section, key):
        return last[section][key] - first[section][key]
    new = delta("progress", "positions")
    pending = last["debt"]["pending"]
    rate = new / wall
    todo = demand - last["progress"]["positions"]
    io.voice.record(stage="live_cost", source_sha256=sha, session_seconds=wall, seconds=phases,
                    modules_first_pass=modules, new_positions=new, positions_per_second=rate,
                    physical_ticks=delta("clock", "tick"), first_pass_silent=delta("progress", "silent"),
                    recovered=delta("debt", "recovered"), pending=pending,
                    unlocated=last["debt"]["unlocated"], pending_growth=delta("debt", "pending"),
                    replayed=delta("clock", "replayed"), evicted=delta("clock", "evicted"),
                    remaining_unseen=todo, days_at_observed_rate=todo/(86400*rate) if rate else None)


def main():
    if os.name=="nt":
        io.verify_job()
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--chunk",type=int,default=63)
    cli.add_argument("--world",type=int,default=1)
    cli.add_argument("--group-size",type=int,default=1)
    cli.add_argument("--live-log",type=Path,action="append",default=[],
                     help="Consecutive completed live sessions, oldest first")
    args=cli.parse_args()
    if args.chunk<1 or args.world<1 or args.group_size<1:
        cli.error("Positive limits required")
    root=io.voice.ROOT/"data"/"gpt2"
    _init_bpe_worker(str(root/"vocab.json"),str(root/"merges.txt"))
    vocab,merges,cache=_worker_bpe_state()
    def encode(text):
        return [v for part in _GPT2_PAT.findall(" "+text.strip())
                for v in _bpe_encode_piece(part,vocab,merges,cache)]
    start=time.perf_counter()
    support,starts=set(),set()
    sha=io.digest(args.source)
    for split in ("train","heldout"):
        stats=Counter()
        groups=set()
        length_hist=Counter()
        lanes=[0]*args.world
        # Train-only first-seen trajectory for the three padded dense banks.
        milestones={1:None,2:None,3:None}
        for row in io.records(args.source,split=split):
            y=encode(row.answer)
            if not y or vocab["<|endoftext|>"] in y:
                raise ValueError(f"Bad response at {row.cursor}")
            stats["records"]+=1
            groups.add(row.key)
            length_hist[len(y)]+=1
            stats["prompt_bpe"]+=len(encode(row.prompt))
            stats["content_bpe"]+=len(y)
            stats["positions_with_eos"]+=len(y)+1
            stats["chunks"]+=(len(y)+args.chunk-1)//args.chunk
            stats["long_records"]+=len(y)>args.chunk
            stats["single_bpe"]+=len(y)==1
            lanes[int(row.key[16:32],16)%args.world]+=len(y)+1
            if split=="train":
                for position, token in enumerate(y, start=stats["content_bpe"]-len(y)+1):
                    if token not in support:
                        support.add(token)
                        columns_now=((len(support)+1+255)//256)*256
                        one_bytes=columns_now*8192*4
                        three_bytes=one_bytes*3
                        for gib in milestones:
                            if milestones[gib] is None and three_bytes >= gib*(1024**3):
                                milestones[gib]={"train_record":stats["records"],
                                                 "content_position":position,
                                                 "positions_with_prior_eos":position+stats["records"]-1,
                                                 "unique_tokens":len(support),
                                                 "columns":columns_now,
                                                 "one_bank_bytes":one_bytes,
                                                 "three_banks_bytes":three_bytes}
                starts.add(y[0])
            else:
                stats["seen_content"]+=sum(t in support for t in y)
                stats["seen_first_anywhere"]+=y[0] in support
                stats["seen_first_at_start"]+=y[0] in starts
                stats["all_content_supported"]+=all(t in support for t in y)
            if len(cache)>len(vocab):
                cache.clear()
        if sum(lanes)!=stats["positions_with_eos"]:
            raise ValueError("Lane imbalance in records")
        def quantile(q):
            target=int((stats["records"]-1)*q)
            seen=0
            for length,count in sorted(length_hist.items()):
                seen+=count
                if seen>target:
                    return length
            return 0
        stats["groups"]=len(groups)
        stats["answer_bpe_length"]={"p50":quantile(.50),"p90":quantile(.90),
                                    "p99":quantile(.99),"max":max(length_hist,default=0)}
        stats["waves_at_group_size"]=(stats["chunks"]+args.group_size-1)//args.group_size
        if split == "train":
            demand = stats["positions_with_eos"]
            # Flat registers every response token and EOS. These are only
            # the three FP32 slabs in DendriticPlateauMatrixReadout.
            columns = ((len(support) + 1 + 255) // 256) * 256
            stats["readout_fp32"] = dict(columns=columns, rows=8192, banks=3,
                                        bytes=columns*8192*3*4,
                                        trajectory={"method":"first-seen answer token changes, checked only on new token; EOS included once; columns rounded up to 256, matching readout.py output_capacity_block=256 and d_dend=8192",
                                                    "thresholds_gib":milestones,
                                                    "one_bank_bytes":columns*8192*4,
                                                    "three_banks_bytes":columns*8192*3*4,
                                                    "peak_reallocation_model":{"description":"old and new allocations coexist while each of the three matrices is resized sequentially; peak extra is one new full bank, retained old bank included in baseline",
                                                                               "extra_bytes":columns*8192*4}})
        io.voice.record(stage="demand",split=split,source_sha256=sha,chunk=args.chunk,
                        train_support=len(support),train_onsets=len(starts),vocabulary=len(vocab),
                        group_size=args.group_size,demand=stats,positions_by_lane=lanes,elapsed_sec=time.perf_counter()-start)
    if args.live_log:
        training_cost(args.live_log, sha, demand, args.chunk, args.group_size)


if __name__=="__main__":
    main()
