"""One separately prospective native cache parity qualification.
Predeclared independent seeds; a new local exact owner checkpoint, no previous owner pin,
no resume or repeat in this experiment. No cache in lessons.
"""
import argparse,json,lzma
from pathlib import Path
from .native_query_session import run,summarize
SEED=13843
SEEDS=(13843,13853)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--folder',type=Path,default=Path(__file__).parent);p.add_argument('--seed',type=int,choices=SEEDS,default=SEED);a=p.parse_args()
    out=a.folder/f'native_query_session_evidence_{a.seed}.json.xz';summary=a.folder/f'native_query_session_evidence_{a.seed}_summary.json'
    if out.exists() or a.checkpoint.exists():raise ValueError('one prospective run, not retry')
    try:run(a.assets,out,seed=a.seed,checkpoint=a.checkpoint,verified_checkpoint=True)
    finally:
        if out.exists():summary.write_text(json.dumps(summarize(json.loads(lzma.decompress(out.read_bytes()))),indent=2,allow_nan=False))
