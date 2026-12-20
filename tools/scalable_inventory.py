"""Count actual BPE demand and coverage before allocating a GPU. No torch import."""
from collections import Counter
import argparse
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import scalable_learning as io
from ziwago.app.tokenizer import _bpe_encode_piece, _GPT2_PAT, _init_bpe_worker, _worker_bpe_state


def main():
    if os.name=="nt":
        io.verify_job()
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--chunk",type=int,default=63)
    cli.add_argument("--world",type=int,default=1)
    args=cli.parse_args()
    if args.chunk<1 or args.world<1:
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
        lanes=[0]*args.world
        for row in io.records(args.source,split=split):
            y=encode(row.answer)
            if not y or vocab["<|endoftext|>"] in y:
                raise ValueError(f"Bad response at {row.cursor}")
            stats["records"]+=1
            stats["prompt_bpe"]+=len(encode(row.prompt))
            stats["content_bpe"]+=len(y)
            stats["positions_with_eos"]+=len(y)+1
            stats["chunks"]+=(len(y)+args.chunk-1)//args.chunk
            stats["long_records"]+=len(y)>args.chunk
            stats["single_bpe"]+=len(y)==1
            lanes[int(row.key[16:32],16)%args.world]+=len(y)+1
            if split=="train":
                support.update(y)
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
        io.voice.record(stage="demand",split=split,source_sha256=sha,chunk=args.chunk,
                        train_support=len(support),train_onsets=len(starts),vocabulary=len(vocab),
                        demand=stats,positions_by_lane=lanes,elapsed_sec=time.perf_counter()-start)


if __name__=="__main__":
    main()
