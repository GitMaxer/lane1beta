"""Independent idealized event task: isolated cue, common burst, unseen lags.
Same policy defaults and budget as physical analysis; no physiological claims."""
from analyze_invariant_23 import *

def run(seed):
    rng=np.random.default_rng(seed);labels=rng.integers(0,3,size=GROW+FIT+TEST);n=len(labels);block=120;s=np.zeros((n*block,8),np.uint8);records=[];conditions=[]
    for i,k in enumerate(labels):
        begin=i*block;gap=int(rng.choice([1,20] if i<GROW+FIT else [10,40,60]));noise=int(rng.integers(2));s[begin,k]=1;s[begin+gap:begin+gap+8,3]=1
        if noise:s[begin+int(rng.integers(1,gap+8)),int(rng.integers(4,8))]=1
        records.append((begin,begin+gap+8));conditions.append((gap,noise))
    records=np.array(records);conditions=np.array(conditions);ticks=np.arange(len(s));r=np.ones(s.shape);freeze=GROW*block
    result={};graphs={};events={}
    for mode in MODES:
        f,g=relations(s,r,ticks,freeze,mode);feat=np.stack([f[max(b,e-8):e].any(0) for b,e in records]);result[mode]=evaluate(feat,labels,conditions);graphs[mode]=g;events[mode]=int(sum(f[e-8:e].sum() for b,e in records[GROW+FIT:]))
    a=RecencyBank(8);v=np.stack([a.step(int(t),x) for t,x in zip(ticks,s)]);result['recency']=evaluate(np.stack([v[e-1].reshape(-1) for b,e in records]),labels,conditions)
    result['last8']=evaluate(np.stack([s[e-8:e].reshape(-1) for b,e in records]),labels,conditions)
    return dict(seed=seed,scores=result,graphs=graphs,events=events,labels=np.bincount(labels[GROW+FIT:],minlength=3).tolist())
if __name__=='__main__':
    torch.set_num_threads(1);out=[run(s) for s in (5011,5101,5209)];(ROOT/'results'/'controlled_23.json').write_text(json.dumps(dict(runs=out),indent=2,allow_nan=False));print([{k:v['correct'] for k,v in x['scores'].items()} for x in out],flush=True)
