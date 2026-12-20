"""Post-hoc stricter acquisition control: family-wise permutation maximum.
Only growth receipts; permutations preserve per-partition class counts.
This is not independent confirmatory evidence. No test labels for selection.
"""
from analyze_genesis_34 import *

def strict_graph(s,r,rec,y,grow,seed,trials=199):
    n=int(rec[grow-1,1]);s=s[:n];r=r[:n];last=np.maximum.accumulate(np.where(s,np.arange(n)[:,None],-1),axis=0);q=np.take_along_axis(r,np.maximum(last,0),axis=0);end=rec[:grow,1]-1;last=last[end];q=q[end];valid=(last>=0)&(end[:,None]-last<=96);a,b=np.triu_indices(s.shape[1],1)
    z=np.where(valid[:,a]&valid[:,b]&(q[:,a]*q[:,b]>=.18),np.sign(last[:,b]-last[:,a]),0).astype(np.int8);direction=np.stack([(z==1).sum(0),(z==-1).sum(0)]);eligible=np.flatnonzero(direction.min(0)>=3);labels=y[:grow].copy();rng=np.random.default_rng(seed+3400);p=np.tile(labels,(trials+1,1));parts=np.arange(grow)%2
    for k in range(1,len(p)):
        for part in (0,1):p[k,parts==part]=rng.permutation(labels[parts==part])
    contrasts=[]
    for part in (0,1):
        x=p[:,parts==part];pos=x.sum(1);neg=x.shape[1]-pos
        if min(pos.min(),neg.min())<2:return (),dict(eligible=len(eligible),tests=0,reason='class support')
        w=x/pos[:,None]-(1-x)/neg[:,None];contrasts.append(w@z[parts==part][:,eligible].astype(float))
    c,d=contrasts;sc=np.where(c*d>0,np.minimum(np.abs(c),np.abs(d)),0.);nullmax=sc[1:].max(1) if len(eligible) else np.zeros(trials);pv=(1+(nullmax[:,None]>=sc[0][None,:]-1e-12).sum(0))/(trials+1)
    ids=sorted(np.flatnonzero((pv<=.05)&(sc[0]>=.15)),key=lambda i:(pv[i],-sc[0,i],int(eligible[i])))[:6];graph=tuple((int(a[eligible[i]]),int(b[eligible[i]])) for i in ids)
    return graph,dict(eligible=len(eligible),tests=trials,permutation_p=[float(pv[i]) for i in ids],scores=[float(sc[0,i]) for i in ids],max_null=float(nullmax.max()),receipt_bytes=z.nbytes,contrast_products=int((trials+1)*grow*len(eligible)))

def control_data(seed,null):
    rng=np.random.default_rng(seed);rows=[];rec=[];labels=[]
    for j in range(200):
        k=int(rng.integers(2));gap=int(rng.choice([2,10] if j<140 else [20,36,60]));x=np.zeros((gap+20,12),np.uint8);x[1,k]=1;x[1+gap,1-k]=1;x[-1,2]=1
        for i in range(3,12):x[rng.integers(2,len(x)-1,size=4),i]=1
        b=len(rows);rows.extend(x);rec.append((b,len(rows)));labels.append(int(rng.integers(2)) if null else k)
    s=np.stack(rows);return s,np.ones_like(s,float),np.arange(len(s)),np.array(rec),np.array(labels)

def evaluate_strict(s,r,t,rec,y,grow,fit_end,val_end,seed,previous=None,mask=None):
    if previous is None:g,audit=strict_graph(s,r,rec,y,grow,seed)
    else:g,audit,heads,val,admit=previous
    f,checks=extract(s,r,t,rec,{'guided':g})
    if previous is None:heads,val,admit=fit(f,y,grow,fit_end,val_end)
    ids=np.arange(val_end,len(y));ids=ids if mask is None else ids[mask[val_end:]];result={k:report(v[ids],y[ids],heads[k]) for k,v in f.items()};result['fec']=result['combined_guided' if admit else 'recency']
    return dict(graph=g,audit=audit,validation=val,fec_admitted=admit,test=result,frame_checks=checks),(g,audit,heads,val,admit)

def run_strict():
    torch.set_num_threads(1);d={}
    for k in ('controlled','null'):
        d[k]=[dict(seed=seed,**evaluate_strict(*control_data(seed,k=='null'),80,120,140,seed)[0]) for seed in (3401,3407,3413,3421,3433)]
    d['physical']=[]
    for seed in (9701,9803,9901,10007):
        prev=None;out={}
        for mode in ('immediate','sleep'):
            with np.load(ROOT/'results'/f'order25_{seed}_{mode}.npz',allow_pickle=False) as z:sp,ch,t,rec,y,awake=[z[k] for k in ('spikes','zone_state','ticks','records','labels','awake')]
            s=sp.reshape(len(sp),-1);r=np.stack([act(ti,zi).release for ti,zi in zip(t,ch)]).repeat(64,axis=1)**.25;out[mode],prev=evaluate_strict(s,r,t,rec,y,20,40,48,seed,prev,awake)
        d['physical'].append(dict(seed=seed,branches=out))
    return d
if __name__=='__main__':
    d=run_strict();p=ROOT/'results'/'permutation_34.json';encoded=json.dumps(d,indent=2,allow_nan=False)
    if '--verify' in sys.argv:assert json.loads(encoded)==json.loads(p.read_text());print('exact repeat')
    else:p.write_text(encoded)
    for k in ('controlled','null'):
        for v in d[k]:print(k,v['seed'],v['graph'],v['audit'],v['fec_admitted'],v['test'],flush=True)
    for v in d['physical']:
        print(v['seed'],[(k,b['graph'],b['audit'],b['fec_admitted'],b['test']) for k,b in v['branches'].items()],flush=True)
