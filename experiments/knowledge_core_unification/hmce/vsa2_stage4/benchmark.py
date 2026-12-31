"""Predeclared two-seed paired topology benchmark (synthetic independent axes).
Shared sparse base operators, novel learned edge sets, fine-only dependency,
wrong order, M counterfactual and fully counted direct operator comparator.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .topology import W, SparseOp, Theta, Memory, Evidence, sparse_fit,risk

CONTEXTS=('workshop','laboratory','library','observatory')
ROLES=('transform','exchange')
def graph(rng):
    a=np.zeros((W,W))
    for j in range(W):
        lo=(j//256)*256
        inds=rng.choice(np.arange(lo,lo+256),2,replace=False)
        a[j,inds]=rng.choice([-1,1],2)*np.array([.78,.40])
    return a
def residual(rng,c):
    a=np.zeros((W,W));n=36 if c in CONTEXTS[:2] else 128
    for j in rng.choice(256,n,replace=False):
        pool=np.arange(256) if c in CONTEXTS[:2] else np.arange(256,512)
        inds=rng.choice(pool,2,replace=False);a[j,inds]=rng.choice([-1,1],2)*np.array([.65,.42])
    for j in rng.choice(np.arange(256,512),32,replace=False):
        inds=rng.choice(W,2,replace=False);a[j,inds]=rng.choice([-1,1],2)*np.array([.55,.30])
    return a
def errors(a,b):
    if a is None:return None
    return float(np.mean((a-b)**2)/max(1e-10,np.mean(b**2)))
def score(p,y):
    return p is not None and errors(p,y)<.025
def metric(pred,truth):
    e=[errors(p,t) for p,t in zip(pred,truth)];a=[v for v in e if v is not None]
    return dict(n=len(e),accepted=len(a),correct=sum(v<.025 for v in a),wrong=sum(v>=.025 for v in a),
                mean_relative_mse=float(np.mean(a)) if a else None)
def experiment(seed):
    rng=np.random.default_rng(seed)
    prior={r:graph(rng) for r in ROLES};truth={(c,r):prior[r]+residual(rng,c) for c in CONTEXTS for r in ROLES}
    fit={}
    for r in ROLES:
        x=rng.normal(size=(144,W));fit[r]=sparse_fit(x,x@prior[r].T,2)
    theta=Theta(ROLES,tuple(fit[r] for r in ROLES));m=Memory(theta,CONTEXTS)
    def evidence(c,r,t,tag,n=128,v=32):
        x=rng.normal(size=(n+v,W)).astype(np.float32);y=(x@t.T).astype(np.float32)
        return tuple(Evidence(c,r,f'{tag}-{j}',f'{tag}-src-{j}','fit' if j<n else 'validate',a,b) for j,(a,b) in enumerate(zip(x,y)))
    a={k:evidence(*k,t,'A-'+k[0]+'-'+k[1]) for k,t in truth.items()}
    t0=time.perf_counter();assert m.transact(e for rows in a.values() for e in rows);fit_seconds=time.perf_counter()-t0
    known=np.ones(W,bool);coarse_known=np.arange(W)<256
    direct={(c,r,w):SparseOp.from_dense(theta.get(r,w).dense()+l.residual.dense())
            for (c,r,w),l in m.layers.items()}
    # Exact same learned numerical operator flattened per context: equal
    # information. Count all stored CSR arrays (including both widths).
    direct_bytes=sum(len(v.payload) for v in direct.values())
    shared_bytes=m.operator_bytes()
    qualified={k:op for k,op in direct.items() if m.layers[k].qualified}
    live_direct_bytes=sum(len(op.payload) for op in qualified.values())
    live_shared_bytes=sum(len(op.payload) for op in theta.prior+theta.coarse)+sum(len(m.layers[k].residual.payload) for k in qualified)
    theta_bytes=sum(len(p.payload) for p in theta.prior+theta.coarse)
    full_shared=len(m.payload())+theta_bytes
    full_direct=len(m.payload(direct=direct))
    # Comparator metadata includes same event journal and support receipts;
    # its effective operators are directly encoded, no duplicated prior.

    # Same-byte budget for flattened direct operators: globally retain highest
    # absolute edge coefficients, accounting for CSR headers/row pointers.
    fixed=sum(12+4*(v.nout+1) for v in direct.values())
    limit=max(0,(shared_bytes-fixed)//6)
    candidates=sorted([(float(abs(v)),key,int(i),int(j),float(v))
                for key,op in direct.items() for i,j,v in zip(np.repeat(np.arange(op.nout),np.diff(op.ptr)),op.idx,op.val)],
                key=lambda t:(-t[0],t[1],t[2],t[3]))[:limit]
    matrices={k:np.zeros((op.nout,op.nin)) for k,op in direct.items()}
    for _,k,i,j,v in candidates:matrices[k][i,j]=v
    bounded={k:SparseOp.from_dense(v) for k,v in matrices.items()}
    bounded_bytes=sum(len(v.payload) for v in bounded.values())
    # Same input, same desired 256 target coordinates. 24 queries/context/role.
    panel={k:rng.normal(size=(24,W)).astype(np.float32) for k in truth}
    results={k:[] for k in ('adaptive','fixed256','fixed512','coarse_only','direct_same_info','direct_equal_bytes','shared_only','nearest','shuffled_edges','independent_diagonal')}
    labels=[];widths={256:0,512:0,0:0};missing_fine_complex=0
    for (c,r),xs in panel.items():
        rows=a[c,r];train_x=np.stack([q.x for q in rows if q.partition=='fit']);train_y=np.stack([q.y for q in rows if q.partition=='fit'])
        diagonal=np.sum(train_x*train_y,axis=0)/(np.sum(train_x**2,axis=0)+1e-10)
        for x in xs:
            t=(truth[c,r]@x)[:256];labels.append(t)
            rd=m.read(x,known,c,r);widths[rd.width]+=1
            for key,read in [('adaptive',rd),('fixed256',m.read(x,known,c,r,force_width=256)),
                              ('fixed512',m.read(x,known,c,r,force_width=512)),
                              ('coarse_only',m.read(x*coarse_known,coarse_known,c,r))]:
                results[key].append(read.value[:256] if read.status=='inferred' else None)
                if key=='coarse_only' and c in CONTEXTS[2:]:missing_fine_complex+=read.status!='inferred'
            w=rd.width
            results['direct_same_info'].append(direct[c,r,w].apply(x[:w])[0][:256] if w else None)
            results['direct_equal_bytes'].append(bounded[c,r,w].apply(x[:w])[0][:256] if w else None)
            results['shared_only'].append(theta.get(r,512).apply(x)[0][:256])
            q=int(np.argmax(train_x@x/np.maximum(np.linalg.norm(train_x,axis=1),1e-12)))
            results['nearest'].append(train_y[q,:256])
            results['independent_diagonal'].append((x*diagonal)[:256])
            # fixed shuffled coordinates, not target-informed
            results['shuffled_edges'].append(direct[c,r,512].apply(np.roll(x,17))[0][:256])
    # Full 512D unseen two-hop compositions and opposite order.
    chain=[];reverse=[];chain_truth=[]
    for c in CONTEXTS:
        for x in panel[c,ROLES[0]]:
            y=truth[c,ROLES[1]]@truth[c,ROLES[0]]@x;chain_truth.append(y)
            tr=m.compose(x,known,c,ROLES);rev=m.compose(x,known,c,tuple(reversed(ROLES)))
            chain.append(tr[-1].value if len(tr)==2 and tr[-1].status=='inferred' else None)
            reverse.append(rev[-1].value if len(rev)==2 and rev[-1].status=='inferred' else None)
    # exact byte reopening of every stored sparse operator
    assert all(SparseOp.load(op.payload).pin==op.pin for op in theta.prior+theta.coarse+tuple(l.residual for l in m.layers.values()))
    c,r=CONTEXTS[0],ROLES[0];x=panel[c,r][0];prior_pin=theta.pin;mpin=m.pin
    old=m.read(x,known,c,r,full=True)
    protected=m.read(x,known,CONTEXTS[1],ROLES[1],full=True)
    protected_layers={k:l.pin for k,l in m.layers.items() if k[:2]!=(c,r)}
    changed=prior[r]+residual(rng,c)*-1.6
    new=evidence(c,r,changed,'B',128,32)
    # Read-only M control keeps exact current model.
    m.readonly=True;readonly_denied=not m.transact(new);m.readonly=False
    self_denied=not m.transact((Evidence(c,r,'self','self','fit',x,x,'prediction'),))
    assert m.pin==mpin
    b0=len(m.payload());assert m.transact(new)
    conflict=m.read(x,known,c,r,full=True)
    assert m.transact(revokes=tuple(q.pin for q in a[c,r]))
    new_read=m.read(x,known,c,r,full=True)
    kept=m.read(x,known,CONTEXTS[1],ROLES[1],full=True)
    counter=dict(theta_unchanged=theta.pin==prior_pin,changed_m=m.pin!=mpin,old_correct=score(old.value,truth[c,r]@x),
                 conflict_refused=conflict.status!='inferred',new_correct=new_read.status=='inferred' and score(new_read.value,changed@x),
                 new_vs_old_relative_error=errors(new_read.value,old.value),
                 protected_exact=np.array_equal(protected.value,kept.value) and protected_layers=={k:l.pin for k,l in m.layers.items() if k[:2]!=(c,r)},
                 readonly_denied=readonly_denied,self_denied=self_denied,unknown_context=m.read(x,known,'unseen',r).status!='inferred',
                 initial_M_bytes=b0,after_B_M_bytes=len(m.payload()))
    cycles=[]
    for j in range(2):
        restored=evidence(c,r,truth[c,r],f'A-return-{j}')
        assert m.transact(restored,tuple(e.pin for e in new))
        s=m.read(x,known,c,r,full=True)
        new=evidence(c,r,changed,f'B-return-{j}')
        assert m.transact(new,tuple(e.pin for e in restored))
        u=m.read(x,known,c,r,full=True)
        cycles.append(dict(A=s.status=='inferred' and score(s.value,truth[c,r]@x),B=u.status=='inferred' and score(u.value,changed@x),
                           protected=np.array_equal(m.read(x,known,CONTEXTS[1],ROLES[1],full=True).value,protected.value),theta=theta.pin==prior_pin))
    # operator-only latency, excludes evidence/journal hashing; same fixed route.
    timings={}
    base=theta.get(r,512);layer=m.layers[c,r,512].residual;combined=SparseOp.from_dense(base.dense()+layer.dense())
    for arm in ('shared_residual','direct'):
        start=time.perf_counter()
        for z in panel[c,r].tolist()*10:
            z=np.asarray(z)
            if arm=='shared_residual':v=base.apply(z)[0]+layer.apply(z)[0]
            else:v=combined.apply(z)[0]
        timings[arm]=(time.perf_counter()-start)/240*1e6
    start=time.perf_counter();reloaded=Memory.from_payload(theta,m.payload());reload_s=time.perf_counter()-start
    reopened=reloaded.pin==m.pin and np.array_equal(reloaded.read(x,known,c,r,full=True).value,m.read(x,known,c,r,full=True).value)
    assert reopened
    stress=[]
    for frac in (0.,.05,.15,.30,.50,1.):
        sm=Memory(theta,CONTEXTS);rm=Memory(theta,CONTEXTS,robust=True)
        n=128;v=32;u=rng.normal(size=(n+v,W)).astype(np.float32)
        target=truth[c,r];yv=(u@target.T+rng.normal(0,.04,size=u.shape)).astype(np.float32)
        bad=int(n*frac);yv[:bad]=rng.normal(size=(bad,W))
        rows=[Evidence(c,r,f'stress-{j}',f'stress-src-{j}','fit' if j<n else 'validate',a,b) for j,(a,b) in enumerate(zip(u,yv))]
        assert sm.transact(rows) and rm.transact(rows)
        held=rng.normal(size=(24,W)).astype(np.float32);p=[];rp=[];t=[]
        for z in held:
            r0=sm.read(z,known,c,r,full=True);p.append(r0.value if r0.status=='inferred' else None);t.append(target@z)
            r1=rm.read(z,known,c,r,full=True);rp.append(r1.value if r1.status=='inferred' else None)
        l=rm.layers[c,r,512]
        # True corruption membership is only used for retrospective evaluation.
        corrupt_sources={row.pin for row in rows[:bad]}
        bad_weights=[w for pin,w in zip(l.fit_pins,l.fit_weights) if pin in corrupt_sources]
        good_weights=[w for pin,w in zip(l.fit_pins,l.fit_weights) if pin not in corrupt_sources]
        stress.append(dict(corruption_fraction=frac,wrong_fit_pairs=bad,validation_loss=sm.layers[c,r,512].loss,
            metrics=metric(p,t),robust_validation_loss=l.loss,robust_metrics=metric(rp,t),
            robust_corrupt_mean_weight=float(np.mean(bad_weights)) if bad_weights else None,
            robust_valid_mean_weight=float(np.mean(good_weights)) if good_weights else None,robust_min_weight=min(l.fit_weights)))
    robust_conflict=Memory(theta,CONTEXTS,robust=True)
    assert robust_conflict.transact(a[c,r]+new)
    robust_blocked=robust_conflict.read(x,known,c,r,full=True).status!='inferred'
    assert robust_conflict.transact(revokes=tuple(q.pin for q in a[c,r]))
    robust_new=robust_conflict.read(x,known,c,r,full=True)
    robust_restore=robust_new.status=='inferred' and score(robust_new.value,changed@x)
    robust_reopened=Memory.from_payload(theta,robust_conflict.payload()).pin==robust_conflict.pin
    return dict(seed=seed,stress=stress,robust_conflict_refused=robust_blocked,robust_after_revoke_correct=robust_restore,
        robust_cold_reopen_exact=robust_reopened,cold_reopen_exact=reopened,cold_reopen_seconds=reload_s,fit_seconds=fit_seconds,prior_edges={r:len(fit[r].idx) for r in ROLES},
        prior_max_error={r:float(np.max(abs(fit[r].dense()-prior[r]))) for r in ROLES},
        adaptive_widths={str(k):v for k,v in widths.items()},missing_fine_complex_refused=missing_fine_complex,
        results={k:metric(p,labels) for k,p in results.items()},composition=metric(chain,chain_truth),reverse_order=metric(reverse,chain_truth),
        bytes=dict(shared_operator=shared_bytes,direct_same_info=direct_bytes,direct_equal_budget=bounded_bytes,
                   qualified_only_shared=live_shared_bytes,qualified_only_direct=live_direct_bytes,
                   initial_M_and_theta=full_shared,initial_direct_same_info_full=full_direct,
                   final_M_and_theta=len(m.payload())+sum(len(p.payload) for p in theta.prior+theta.coarse)),
        counterfactual=counter,cycles=cycles,operator_latency_us=timings,
        qualification={str(k):dict(loss=v.loss,worst95=v.worst95,edges=len(v.residual.idx),accepted=v.qualified) for k,v in m.layers.items()},
        note='synthetic sparse linear mixing in observed coordinates; true 512 independently generated scalar observations; not native concept knowledge')
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[8311,8317]);a=p.parse_args()
    res=[]
    for s in a.seeds:
        v=experiment(s);res.append(v);a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
        print(s,v['adaptive_widths'],v['results'],v['counterfactual'],v['bytes'],flush=True)
if __name__=='__main__':main()
