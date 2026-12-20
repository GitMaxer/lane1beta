"""Matched physical repeat branches; virtual feature reconstruction is read-only."""
from capture_selective_30 import Trial,ROOT,np,json,ProcessPoolExecutor,indices
from analyze_order_25 import predict
from ziwago.scco.context_recovery import OriginTrace
from ziwago.scco.state_retention import RecencyBank

FIT=(8903,9001);HELD=(9103,9203);N=12

def prediction(t,age):
    p=predict(age.reshape(1,-1),t.head).softmax(1).numpy()[0]
    return dict(prediction=int(p.argmax()),probabilities=p.tolist())

def primary(t,k,xs,gap):
    prior=t.bank.last.copy();o=t.advance(xs);b=t.evaluate(o);i,j=indices(gap)
    tr=OriginTrace.seal(k,int(o['ticks'][0]),o['sp'],prior,((12*i,12*(i+1)),(12*j,12*(j+1))))
    assert np.array_equal(tr.original(),o['age']);b['features']=b['evidence']+[float(o['sp'][12*u:12*(u+1)].mean()) for u in (i,j)]
    return b,tr,prior

def candidate(t,tr,prior,slot,obs,base):
    q=obs['sp'];ts=int(obs['ticks'][0]);result={}
    for name,dest,repl in [('origin',slot,False),('wrong',1-slot,False),('replace',slot,True)]:
        r=tr.recover(tr.episode,dest,ts,q,replace=repl);x=tr.events().copy();lo,hi=tr.segments[dest];x[lo:hi]=q if repl else x[lo:hi]|q
        # Independent dense reference using prior and explicit sequential updates.
        last=prior.copy()
        for k,f in enumerate(x):last[f!=0]=tr.start+k
        age=tr.end-last;oracle=np.stack([(last>=0)&(age>=a)&(age<b) for a,b in ((0,12),(12,36),(36,96))]).astype(np.uint8)
        assert np.array_equal(r.age,oracle)
        v=prediction(t,r.age);v.update(awake=bool(base['awake'] and obs['awake']),ticks=len(q),added_events=r.added_events,origin_start=r.origin_start,recall_start=r.observed_start,changed_features=int(np.count_nonzero(r.age!=tr.original())),digest=r.source_digest)
        result[name]=v
    return result

def capture(seed):
    t=Trial(seed);t.setup();out=[];committed=t.prefix;checks=0
    for k in range(40,40+N):
        y,gap,noise,gap2,xs=t.rows[k];base,tr,prior=primary(t,k,xs,gap);committed+=base['ticks'];s=t.snapshot();bs={}
        try:
            for slot,idx in enumerate(indices(gap)):
                t.restore(s);o=t.advance([xs[idx]]);v=t.evaluate(o);before=t.snapshot();r=candidate(t,tr,prior,slot,o,base);checks+=3
                from capture_recovery_29 import differences
                assert differences(before[0],t.c.export_runtime_state())==[] and differences(before[1],t.bank.snapshot())==[]
                bs[str(slot)]=dict(physical=v,**r)
            t.restore(s);quiet=t.evaluate(t.advance([],quiet=12))
        finally:t.restore(s)
        out.append(dict(id=k,target=y,gap=gap,base=base,branches=bs,quiet=quiet,payload=tr.payload_bytes));print(seed,k,base['awake'],flush=True)
    return dict(seed=seed,prefix=t.prefix,sleep=t.sleep,executed=t.executed,committed=committed,virtual=t.executed-committed,restores=t.restores,oracle_endpoints=t.oracle_frames,origin_checks=checks,rows=out)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as p:runs=list(p.map(capture,FIT+HELD))
    (ROOT/'results'/'paired_context_31.json').write_text(json.dumps(dict(runs=runs,fit_seeds=FIT,test_seeds=HELD),indent=2,allow_nan=False))
