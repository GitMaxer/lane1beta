"""Historical SEM comparison and independent oracle for I-23 relation frames."""
from analyze_invariant_23 import *
from ziwago.scco import AdaptiveMesh,AdaptiveConfig

def run(seed):
    torch.set_num_threads(1);p=ROOT/'results'/f'invariant23_{seed}.npz'
    with np.load(p,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    with np.load(p.with_name(p.stem+'_shadow.npz'),allow_pickle=False) as z:a={k:z[k] for k in z.files}
    ticks,sp,ch,rec,y,cond=[d[k] for k in ('ticks','spikes','zone_state','records','labels','conditions')];freeze=int(rec[GROW-1,1]);start=int(ticks[0]);r=np.stack([act(t,z).release**.25 for t,z in zip(ticks,ch)])
    manifest=next(q for q in json.loads((ROOT/'results'/'invariant_23.json').read_text())['runs'] if q['seed']==seed);src=manifest['sources'];rz={'zone':np.repeat(r,64,axis=1),'alias':r[:,np.arange(52)%3],'unique':r[:,np.array(src)//64]};checks=0
    for k in rz:
        s=a[k+'_base'];indices=np.arange(len(ticks));last=np.maximum.accumulate(np.where(s,indices[:,None],-1),axis=0);last=np.vstack([np.full((1,s.shape[1]),-1),last[:-1]])
        for mode in MODES:
            oracle=np.zeros_like(a[k+'_'+mode]);g=manifest['graphs'][k][mode]
            for i,c in enumerate(g):
                u,v=c['source'],c['target'];prev=last[:,u];age=indices-prev;band=np.searchsorted([5,12,36,72],age,side='left');oracle[:,i]=(indices>=freeze)&(prev>=0)&(age>0)&s[:,v].astype(bool)&np.isin(band,c['bands'])&(rz[k][np.maximum(prev,0),u]*rz[k][:,v]>=.18)
            assert np.array_equal(oracle,a[k+'_'+mode]),(seed,k,mode);checks+=len(ticks)
    net=AdaptiveMesh(CFG,[e for e in wiring(3.) if e.target<52],adaptive=AdaptiveConfig(level1=8,level2=4,candidate_limit=512,selection='predictive',sketch_bins=2048,sem_release_power=.25),stream_ids=('org',),start_tick=start);out=[]
    for i,(t,s,z) in enumerate(zip(ticks,sp,ch)):
        if i==freeze:digest=net.graph_digest()
        out.append(net.step(s[:,None,:],act(t,z),stream_ids=('org',),learn=i<freeze).activity[0].copy())
    out=np.stack(out);assert np.array_equal(out[:,:52],a['alias_base']);assert net.graph_digest()==digest
    bank=RecencyBank(64,start_tick=start);v=np.stack([bank.step(int(t),x) for t,x in zip(ticks,out)]);feat=np.stack([v[e-1].reshape(-1) for b,e in rec]);sem=np.stack([out[e-12:e,52:].any(0) for b,e in rec]);base=np.stack([a['alias_recency'][e-1].reshape(-1) for b,e in rec]);scores={'recency':evaluate(feat,y,cond),'only':evaluate(sem,y,cond),'plus':evaluate(np.concatenate([base,sem],axis=1),y,cond)}
    np.savez_compressed(p.with_name(p.stem+'_legacy.npz'),sem=out,recency=v,graph_digest=digest)
    result=dict(seed=seed,oracle_frames=checks,legacy_graph=net.graph(),legacy_graph_digest=digest,base_identical=True,test_sem_events=int(sum(out[e-12:e,52:].sum() for b,e in rec[GROW+FIT:])),scores=scores,train_majority_correct=int((y[GROW+FIT:]==np.bincount(y[GROW:GROW+FIT],minlength=3).argmax()).sum()))
    print(seed,result['oracle_frames'],result['test_sem_events'],{k:v['correct'] for k,v in scores.items()},flush=True);return result
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:r=list(pool.map(run,SEEDS))
    (ROOT/'results'/'legacy_23.json').write_text(json.dumps(dict(runs=r),indent=2,allow_nan=False))
