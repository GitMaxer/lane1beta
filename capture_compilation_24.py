"""Fresh physical trajectories; protocol frozen from I-23, new seeds only."""
from run_invariant_23 import capture, ROOT, ProcessPoolExecutor
SEEDS=(4903,5003,5101)
def run(seed):
    n=capture(seed)
    p=ROOT/'results'/f'invariant23_{seed}.npz'
    p.rename(ROOT/'results'/f'compilation24_{seed}.npz')
    return n
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:print(list(pool.map(run,SEEDS)))
