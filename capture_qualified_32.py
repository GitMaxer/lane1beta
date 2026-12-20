"""New physical trajectories. Calibration repeats committed; validation/test alternatives restored."""
from capture_context_31 import Trial,ROOT,np,json,ProcessPoolExecutor,indices,prediction
from ziwago.scco.qualified_reconstruction import ObservedEpisode,ExternalRepeat,ExternalCalibration
from capture_recovery_29 import differences

SEEDS=(9301,9403,9503,9601); CAL=8; VAL=4; TEST=8

def capture(seed):
    t=Trial(seed);t.setup();rows=[];raw=[];cal=ExternalCalibration(str(seed),0,192,max_pairs=2*CAL)
    committed=t.prefix;checks=0
    for k in range(40,40+CAL+VAL+TEST):
        y,gap,noise,gap2,xs=t.rows[k];stage='cal' if k<40+CAL else 'val' if k<40+CAL+VAL else 'test'
        prior=t.bank.last.copy();obs=t.advance(xs);base=t.evaluate(obs);committed+=base['ticks'];i,j=indices(gap);seg=((12*i,12*(i+1)),(12*j,12*(j+1)))
        tr=ObservedEpisode.seal(str(seed),0,k,int(obs['ticks'][0]),obs['sp'],prior,seg);assert np.array_equal(tr.original(),obs['age']);s=t.snapshot();bs=[];qraw=[];starts=[]
        try:
            for slot,idx in enumerate((i,j)):
                if stage!='cal':t.restore(s)
                q=t.advance([xs[idx]]);v=t.evaluate(q);r=ExternalRepeat.seal(tr,slot,int(q['ticks'][0]),q['sp']);qraw.append(q['sp']);starts.append(r.start)
                if stage=='cal':
                    # No target labels needed for evidence calibration.
                    if base['awake'] and v['awake']:cal.observe(tr,r)
                    committed+=v['ticks'];bs.append(dict(physical=v));continue
                model=cal.freeze();before=t.snapshot();h=model.reconstruct(tr,r);x=tr.events();lo,hi=seg[slot];x[lo:hi]|=h.admitted_mask
                last=prior.copy()
                for z,frame in enumerate(x):last[frame!=0]=tr.start+z
                age=tr.end-last;oracle=np.stack([(last>=0)&(age>=a)&(age<b) for a,b in ((0,12),(12,36),(36,96))]).astype(np.uint8)
                assert np.array_equal(oracle,h.age);assert differences(before[0],t.c.export_runtime_state())==[] and differences(before[1],t.bank.snapshot())==[];checks+=1
                bs.append(dict(physical=v,qualified=prediction(t,h.age),proposed=h.proposed,admitted=h.admitted,age=h.age.tolist()))
        finally:
            if stage!='cal':t.restore(s)
        padded=np.zeros((96,192),np.uint8);padded[:len(obs['sp'])]=obs['sp'];raw.append((padded,prior,np.stack(qraw),starts))
        rows.append(dict(id=k,stage=stage,target=y,start=tr.start,length=tr.frames,segments=seg,base=base,branches=bs,payload=tr.payload_bytes,codec=tr.codec))
        print(seed,k,stage,base['awake'],flush=True)
    np.savez_compressed(ROOT/'results'/f'qualified32_{seed}.npz',primary=np.stack([r[0] for r in raw]),prior=np.stack([r[1] for r in raw]),repeats=np.stack([r[2] for r in raw]),recall_starts=np.array([r[3] for r in raw]))
    # Store fixed decoder parameters in numeric form for exact independent replay.
    import torch
    # head from I-25 returns tuple of tensors, inspect below; serialize without pickle.
    h=t.head
    np.savez_compressed(ROOT/'results'/f'qualified32_head_{seed}.npz',**{f'v{i}':v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v) for i,v in enumerate(h)})
    return dict(seed=seed,executed=t.executed,committed=committed,virtual=t.executed-committed,sleep=t.sleep,restores=t.restores,oracle_endpoints=t.oracle_frames,checks=checks,cal_pairs=cal.pairs,rows=rows)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as p:runs=list(p.map(capture,SEEDS))
    (ROOT/'results'/'capture_32.json').write_text(json.dumps(dict(runs=runs,cal=CAL,val=VAL,test=TEST),indent=2,allow_nan=False))
