"""Fresh independent physical trajectories, same protocol as I-27."""
from capture_context_27 import run,ROOT,ProcessPoolExecutor,json
SEEDS=(7403,7507)
def capture(seed):
    report=run(seed)
    (ROOT/'results'/f'context27_{seed}.npz').rename(ROOT/'results'/f'availability28_{seed}.npz')
    return report
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:r=list(pool.map(capture,SEEDS))
    (ROOT/'results'/'capture_28.json').write_text(json.dumps(dict(runs=r),indent=2))
