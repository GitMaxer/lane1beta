"""Exploratory held-out transfer across delays, plus prior-only control.
The paired condition test cues are reused from the main experiment, not a second
independent held-out set. No test labels used to fit or choose the head.
"""
from run_retention_22 import *
from ziwago.scco.language_probe import fit_linear,metrics

def features(seed,gap,mode):
    p=ROOT/'results'/f'retention22_{seed}_{gap}_{mode}.npz'
    with np.load(p,allow_pickle=False) as z:
        y=z['labels'];r=z['records'];ticks=z['ticks'];sp=z['spikes'].reshape(len(ticks),-1)
    with np.load(p.with_name(p.stem+'_shadow.npz'),allow_pickle=False) as z:
        a={k:z[k] for k in ('zone_recency','fixed52_recency','sem_recency')}
    data={}
    for key,v in a.items():
        data[key]=np.stack([v[e-1].reshape(-1) for i,e in r]);data[key+'_prior']=np.stack([v[i-1].reshape(-1) if i else np.zeros(v.shape[1]*v.shape[2],dtype=np.uint8) for i,e in r])
    return y,data

def main():
    torch.set_num_threads(1);out=[]
    tr=np.arange(N_GROW,N_GROW+N_FIT);te=np.arange(N_GROW+N_FIT,N_GROW+N_FIT+N_TEST)
    for seed in SEEDS:
        d={c:features(seed,*c) for c in CONDITIONS};y,base=d[(24,'blank')]
        res={}
        for name in ('zone_recency','fixed52_recency','sem_recency'):
            x=torch.tensor(base[name],dtype=torch.float32);a=x[tr];mu=a.mean(0);sd=a.std(0,unbiased=False).clamp_min(.1)
            def transform(x):
                x=torch.tensor(x,dtype=torch.float32);return torch.cat((((x-mu)/sd).clamp(-8,8),torch.ones(len(x),1)),1)
            w=fit_linear(transform(base[name][tr]),torch.tensor(y[tr]),3,steps=150,l2=.1)
            res[name]={}
            for (g,m),(ys,f) in d.items():
                assert np.array_equal(y,ys)
                prior=torch.tensor(f[name+'_prior'],dtype=torch.float32)
                q=probe({'x':prior[tr],'y':torch.tensor(y[tr])},{'x':prior[te],'y':torch.tensor(y[te])},'x')
                res[name][f'{g}_{m}']={'transfer':metrics(transform(f[name][te])@w,y[te]),'prior_only':q}
        out.append(dict(seed=seed,results=res))
    (ROOT/'results'/'transfer_22.json').write_text(json.dumps(dict(runs=out,fit_condition='24_blank',note='Exploratory reuse of main test cues; prior-only uses last recency state before current prefix. Balanced random permutations in groups of three may induce serial correlations; chance is marginal 1/3, not conditional prior-only chance.'),indent=2,allow_nan=False))
if __name__=='__main__':main()
