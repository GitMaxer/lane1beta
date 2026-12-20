"""Independent timestamp oracle and external-world receipt audit.
Also compare frozen heads on random-policy states against evaluator-only optimum.
This latter comparison is offline, not another executed action or reward.
"""
from run_action_genesis_35 import *
from ziwago.scco.action_genesis import select

def oracle(sp,ch,ticks,records,pairs):
    n=len(sp);s=sp.reshape(n,-1);ids=np.arange(n)[:,None];last=np.maximum.accumulate(np.where(s,ids,-1),axis=0);end=np.asarray(records)[:,1]-1;age=end[:,None]-last[end];valid=(last[end]>=0)&(age<96)
    ages=np.where(valid,1-age/96,0.);rb=np.stack([valid&(age>=l)&(age<h) for l,h in ((0,12),(12,36),(36,96))],axis=1).reshape(len(end),-1).astype(np.uint8)
    c=ch.astype(float);r=(c[:,:,0]/(1+(c[:,:,1]/.35)**2))**.25;r=r.repeat(64,axis=1);q=r[np.maximum(last[end],0),np.arange(s.shape[1])[None,:]];a,b=np.asarray(pairs,int).T;ok=valid[:,a]&valid[:,b]&(q[:,a]*q[:,b]>=.18)
    z=np.where(ok,np.sign(last[end][:,b]-last[end][:,a]),0).astype(np.int8)
    assert np.all(np.diff(ticks)==1);return rb,ages,z

def audit_receipts(d):
    expected=(d['uniforms']<np.where(d['actions']==d['states'],.9,.1)).astype(int);assert np.array_equal(expected,d['rewards']);assert all(bool(x)==bool((d['phase'][b:e]==0).all()) for x,(b,e) in zip(d['awake'],d['records']));assert np.array_equal(d['feedback_end'],d['records'][:,1]+4)

def physical_verify(results):
    out=[]
    for run in results:
        seed=run['seed'];d=dict(np.load(ROOT/'results'/f'action35_{seed}_train.npz',allow_pickle=False));audit_receipts(d);warm=run['warmup'];g=warm+run['growth'];f=g+run['fit'];v=f+run['validation'];rb,ages,z=oracle(d['spikes'],d['zone_state'],d['ticks'],d['records'],d['pairs']);assert np.array_equal(rb[warm:],d['recency']) and np.array_equal(ages[warm:],d['ages']) and np.array_equal(z[warm:],d['z']);pairs=[tuple(map(int,p)) for p in d['pairs']];plans,audit=select(z[warm:g],d['actions'][warm:g],d['rewards'][warm:g],pairs,seed);assert audit==run['audit']
        fs=features(rb[warm:],ages[warm:],z[warm:],plans);heads={k:ValueHead(x[g-warm:f-warm],d['actions'][g:f],d['rewards'][g:f]) for k,x in fs.items()};va={k:ips(h.action(fs[k][f-warm:v-warm]),d['actions'][f:v],d['rewards'][f:v]) for k,h in heads.items()};assert va==run['validation_ips'];admit=run['fec_admitted'];frames=len(d['ticks']);predictions=0;rows=0;offline={}
        # Compare all policy actions on the *random policy* trajectory only.
        for mode,reported in run['test'].items():
            b=dict(np.load(ROOT/'results'/f'action35_{seed}_{mode}.npz',allow_pickle=False));audit_receipts(b);st=len(d['ticks']);records=b['records']+st;sp=np.concatenate([d['spikes'],b['spikes']]);ch=np.concatenate([d['zone_state'],b['zone_state']]);t=np.r_[d['ticks'],b['ticks']];rb2,h2,z2=oracle(sp,ch,t,records,d['pairs']);assert np.array_equal(rb2,b['recency']) and np.array_equal(h2,b['ages']) and np.array_equal(z2,b['z']);ff=features(rb2,h2,z2,plans)
            if mode=='random_action':
                pred=np.random.default_rng(seed+333).integers(2,size=len(z2));offline={k:dict(n=len(z2),optimal=int((hh.action(ff[k])==b['states']).sum()),ips=ips(hh.action(ff[k]),b['actions'],b['rewards'])) for k,hh in heads.items()}
            else:pred=heads[('combined' if admit else 'recency') if mode=='fec' else mode].action(ff[('combined' if admit else 'recency') if mode=='fec' else mode])
            assert np.array_equal(pred,b['actions']) and reported['reward']==int(b['rewards'].sum()) and reported['optimal']==int((pred==b['states']).sum());predictions+=len(pred);frames+=len(b['ticks']);rows+=len(pred)
        out.append(dict(seed=seed,unique_executed_frames=frames,oracle_decision_rows=len(d['records'])-warm+rows,verified_action_receipts=len(d['records'])+rows,verified_frozen_actions=predictions,offline_on_random_trajectory=offline))
    return out

def main_effect():
    # Predefined direct action effect, independent of order states. This is a
    # separate synthetic receipt-level stress test, not a physical experiment.
    out=[]
    for seed in (3551,3557,3559,3571,3581):
        rng=np.random.default_rng(seed);n=240;pairs=list(combinations(range(12),2));z=rng.choice([-1,0,1],(n,len(pairs)),p=[.45,.1,.45]);a=rng.integers(2,size=n);y=(rng.random(n)<np.where(a==0,.9,.1)).astype(int);plans,audit=select(z,a,y,pairs,seed);out.append(dict(seed=seed,strict=len(plans['strict']),guided=len(plans['guided']),audit=audit))
    return out
if __name__=='__main__':
    d=dict(physical=physical_verify(json.loads((ROOT/'results'/'action_physical_35.json').read_text())),main_effect_control=main_effect());p=ROOT/'results'/'verify_35.json';p.write_text(json.dumps(d,indent=2,allow_nan=False));print(json.dumps(d,indent=2)[:7000])
