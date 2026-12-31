"""Wave 3 stock-only localization: fixed 4-ms native dwell vs Wave 2 adaptive.
Same seed/input cases/one round/full vocab/native learning; no route intervention.
"""
import argparse,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"wave2"),str(HERE.parent)]
import native_flat as w2
stock=w2.Flat

def fixed(*args,**kwargs):
    owner=stock(*args,**kwargs)
    owner.life.cfg.language_full_window=True
    owner.life.cfg.ticks_per_token=4
    owner.life.cfg.validate_controls()
    return owner

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[8311,8317])
    a=p.parse_args()
    w2.Flat=fixed
    with a.out.open("x",encoding="utf-8") as f:
        for seed in a.seeds:w2.run(seed,"cpu",w2.ROOT,f,("stock",),1,360.)
if __name__=="__main__":main()
