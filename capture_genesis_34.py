"""Two independent physical seeds, same I-25 schedule (no new native learning)."""
from capture_order_25 import capture,ProcessPoolExecutor,ROOT,json
SEEDS=(9901,10007)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as p:r=list(p.map(capture,SEEDS))
    (ROOT/'results'/'capture_34.json').write_text(json.dumps(dict(seeds=SEEDS,runs=r),indent=2))
