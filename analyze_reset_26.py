"""Independent awake trial evaluation. Reference pairs are counterfactual.
No cross-episode temporal traces enter the diagnostic features.
"""
from capture_reset_26 import SEEDS,ANCHORS,HELD,FIT,ROOT,np,torch,json
from analyze_alignment_26 import report,head
from ziwago.scco.representation_alignment import functional_sources

def run(seed):
    with np.load(ROOT/'results'/f'reset26_{seed}.npz',allow_pickle=False) as z:d={k:z[k] for k in z.files}
    y=d['labels'];ref=d['features_immediate'];assert np.array_equal(ref[:FIT],d['features_sleep'][:FIT]);assert len(y)==FIT+ANCHORS+HELD
    ids={'all192':tuple(range(192)),'functional52':functional_sources(ref[:FIT],y[:FIT],3,52)};o={}
    for mode in ('immediate','sleep'):
        assert d['awake_'+mode].all(), 'trial left awake phase'
        o[mode]={}
        for name,src in ids.items():
            x=d['features_'+mode][:,:,src].reshape(len(y),-1);xr=ref[:,:,src].reshape(len(y),-1);h=head(xr,y,0,FIT)
            o[mode][name]=report(x,y,xr,h,fit=FIT,anchors=ANCHORS)
        print(seed,mode,{n:dict(fixed=a['fixed']['correct'],new=a['new_head']['correct'],**{m:v['score']['correct'] for m,v in a['maps'].items()}) for n,a in o[mode].items()},flush=True)
    return dict(seed=seed,ids=ids,branches=o)
if __name__=='__main__':
    torch.set_num_threads(1);r=[run(s) for s in SEEDS];out=dict(runs=r,fit=FIT,anchors=ANCHORS,test=HELD)
    path=ROOT/'results'/'reset_alignment_26.json';import sys
    if '--verify' in sys.argv:assert json.loads(json.dumps(out,allow_nan=False))==json.loads(path.read_text())
    else:path.write_text(json.dumps(out,indent=2,allow_nan=False))
