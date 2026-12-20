"""Positive control: known permutation of coordinates, not host physiology."""
from analyze_alignment_26 import report,head,FIT,END,TEST,ROOT,np,torch,json

def run(seed):
    rng=np.random.default_rng(seed);n=FIT+TEST;y=rng.integers(2,size=n)
    ref=rng.normal(0,.35,(n,12));ref[:,0]+=(2*y-1)*1.5;ref[:,1]-=(2*y-1)*1.5
    shifted=ref.copy();shifted[FIT:]=ref[FIT:][:,[1,0,*range(2,12)]]+.3
    h=head(ref,y,0,FIT)
    return dict(seed=seed,result=report(shifted,y,ref,h))
if __name__=='__main__':
    torch.set_num_threads(1);r=[run(s) for s in (6301,6407,6503)];(ROOT/'results'/'controlled_26.json').write_text(json.dumps(dict(runs=r),indent=2,allow_nan=False));print([{k:v['score']['correct'] for k,v in x['result']['maps'].items()}|{k:x['result'][k]['correct'] for k in ('fixed','new_head')} for x in r])
