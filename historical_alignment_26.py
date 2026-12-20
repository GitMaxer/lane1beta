"""Reanalysis of I-25, not new physical trajectories; split prior test in two."""
from analyze_alignment_26 import report,head,ROOT,np,torch,json
from capture_order_25 import SEEDS,GROW,FIT,TEST
from analyze_sleep_10 import phases

def run(seed):
    ds={}
    for mode in ('immediate','sleep'):
        p=ROOT/'results'/f'order25_{seed}_{mode}.npz'
        with np.load(p,allow_pickle=False) as z, np.load(p.with_name(p.stem+'_shadow.npz'),allow_pickle=False) as a:
            y=z['labels'];rec=z['records'];ticks=z['ticks'];ph=phases(ticks,json.loads(z['transitions'].item()));assert (ph[rec[GROW+FIT,0]:]=='awake').all();f=a['zone_recency'][rec[:,1]-1];ds[mode]=(f.reshape(len(y),-1),y)
    x,y=ds['immediate'];z,ys=ds['sleep'];assert np.array_equal(y,ys);assert np.array_equal(x[:GROW+FIT],z[:GROW+FIT]);h=head(x,y,GROW,GROW+FIT)
    r={m:report(v,y,x,h,fit=GROW+FIT,anchors=TEST//2) for m,v in [('immediate',x),('sleep',z)]};print(seed,{m:dict(fixed=a['fixed']['correct'],new=a['new_head']['correct'],**{k:v['score']['correct'] for k,v in a['maps'].items()}) for m,a in r.items()},flush=True);return dict(seed=seed,branches=r)
if __name__=='__main__':
    torch.set_num_threads(1);r=[run(s) for s in SEEDS];(ROOT/'results'/'historical_26.json').write_text(json.dumps(dict(runs=r,fit=FIT,anchors=TEST//2,test=TEST//2),indent=2,allow_nan=False))
