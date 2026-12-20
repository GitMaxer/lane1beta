"""Post-hoc phase-only cutoff: first 24 post-boundary episodes, 12/12.
This subset is not a new experiment. Chosen after phase audit, before scores.
"""
from analyze_alignment_26 import load,report,head,SEEDS,ROOT,FIT,np,torch,json
from ziwago.scco.representation_alignment import functional_sources
from ziwago.scco.state_compilation import select_sources

ANCHOR=12;STOP=FIT+24

def run(seed):
    ds={m:load(seed,m) for m in ('immediate','sleep')};a=ds['immediate'];y=a['labels'][:STOP];ref=a['features'][:STOP];n=int(a['records'][FIT-1,1]);r=a['zone_state'][:n];release=r[:,:,0]/(1+(r[:,:,1]/.35)**2)
    ids={'all192':tuple(range(192)),'variance52':select_sources(a['spikes'][:n],release,52,mode='variance').sources,'functional52':functional_sources(ref[:FIT],y[:FIT],3,52)};o={}
    for m,d in ds.items():
        assert np.array_equal(d['labels'][:STOP],y) and np.array_equal(d['features'][:FIT],ref[:FIT]);p=d['phase'];awake=[bool((p[b:e]=='awake').all()) for b,e in d['records'][:STOP]];o[m]=dict(awake_fit=sum(awake[:FIT]),awake_anchor=sum(awake[FIT:FIT+ANCHOR]),awake_test=sum(awake[FIT+ANCHOR:]),scores={})
        for name,src in ids.items():
            x=d['features'][:STOP,:,src].reshape(len(y),-1);xr=ref[:,:,src].reshape(len(y),-1);h=head(xr,y,0,FIT);o[m]['scores'][name]=report(x,y,xr,h,fit=FIT,anchors=ANCHOR)
        print(seed,m,'awake',o[m]['awake_anchor'],o[m]['awake_test'],{n:dict(fixed=v['fixed']['correct'],new=v['new_head']['correct'],**{k:a['score']['correct'] for k,a in v['maps'].items()}) for n,v in o[m]['scores'].items()},flush=True)
    return dict(seed=seed,branches=o,ids=ids)
if __name__=='__main__':
    torch.set_num_threads(1);r=[run(s) for s in SEEDS];out=dict(runs=r,fit=FIT,anchor=ANCHOR,test=12);path=ROOT/'results'/'early_26.json';import sys
    if '--verify' in sys.argv:assert json.loads(json.dumps(out,allow_nan=False))==json.loads(path.read_text())
    else:path.write_text(json.dumps(out,indent=2,allow_nan=False))
