"""Re-use the I-25 schedule and physiology on two previously unused seeds."""
from capture_order_25 import capture,ProcessPoolExecutor,ROOT,json
SEEDS=(9701,9803)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as p:r=list(p.map(capture,SEEDS))
    (ROOT/'results'/'capture_33.json').write_text(json.dumps(dict(seeds=SEEDS,runs=r),indent=2))
