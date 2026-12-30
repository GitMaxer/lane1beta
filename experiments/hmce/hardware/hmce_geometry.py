#!/usr/bin/env python3
"""HMCE standalone synthetic 64D block transport benchmark, no project data.
Train-only supervised paired sensory anchors fit orthogonal charts. Same host-generated
arrays and metric on NumPy CPU and explicit JAX TPU. No device fallback.
Fixed layout widths 8/16/32 divide 64; unaffected-subspace check is an arithmetic
locality property of an intervention *at the chart input*, not semantic causality.
"""
import argparse,hashlib,json,math,os,statistics,time
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import numpy as np
D=64; FACTOR=8; CLASSES=16; WIDTHS=(8,16,32); BATCHES=(1,8,64,256)
def emit(x): print(json.dumps(x,sort_keys=True,allow_nan=False),flush=True)
def sha(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def rng(seed,stream): return np.random.default_rng(np.random.SeedSequence([seed,stream]))
def orth(g,n):
    q,r=np.linalg.qr(g.standard_normal((n,n)))
    return (q*np.where(np.diag(r)>=0,1.,-1.)).astype(np.float32)
def rotate(g,block):
    a=np.zeros((D,D),np.float32)
    for i in range(0,D,block):a[i:i+block,i:i+block]=orth(g,block)
    return a
def fit(x,y,b):
    # FP64 only offline CPU calibration; coefficients explicitly rounded FP32
    # once. No test/heldout sensory pairs used in fit.
    out=np.empty((D//b,b,b),np.float32)
    for j in range(D//b):
        z=slice(j*b,(j+1)*b);uv=x[:,z].astype(np.float64).T@y[:,z].astype(np.float64)
        u,_,v=np.linalg.svd(uv,full_matrices=False);out[j]=(u@v).astype(np.float32)
    return out
def packed(a,b):
    return np.stack([a[j:j+b,j:j+b]for j in range(0,D,b)]).copy()
def expanded(a):
    n,b,_=a.shape;out=np.zeros((D,D),np.float32)
    for j in range(n):out[j*b:(j+1)*b,j*b:(j+1)*b]=a[j]
    return out
def bfloat_round(x):
    # Offline binary32 nearest-even to representable BF16 values; arithmetic
    # stays FP32 and is not described as an actual BF16 accelerator run.
    v=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    return ((v+np.uint32(0x7fff)+((v>>16)&1))&np.uint32(0xffff0000)).view(np.float32)
def canonical(g,book,n):
    labels=g.integers(0,CLASSES,size=(n,D//FACTOR),dtype=np.int16)
    z=book[np.arange(D//FACTOR)[None,:],labels].reshape(n,D)
    return z.astype(np.float32),labels
def dataset(seed,nfit,ntest,noise,geometry):
    g=rng(seed,1);book=g.standard_normal((D//FACTOR,CLASSES,FACTOR)).astype(np.float32)
    book/=np.linalg.norm(book,axis=-1,keepdims=True)
    truth=rotate(rng(seed,2),FACTOR if geometry=="local" else D)
    z,lf=canonical(rng(seed,3),book,nfit);y,lt=canonical(rng(seed,4),book,ntest)
    # Disjoint complete combinations; factors themselves recur by design.
    known={q.tobytes()for q in lf}
    if any(q.tobytes()in known for q in lt): raise RuntimeError("train/test combination collision; seed fixed, no screening")
    x=(z@truth+noise*rng(seed,5).standard_normal(z.shape)).astype(np.float32)
    t=(y@truth+noise*rng(seed,6).standard_normal(y.shape)).astype(np.float32)
    return book,truth,x,z,t,y,lt
def classify(v,book,labels):
    logits=np.einsum("ndk,dck->ndc",v.reshape(-1,D//FACTOR,FACTOR),book,optimize=True)
    order=np.argsort(-logits,axis=-1,kind="stable")
    pred=order[...,0]
    score=np.take_along_axis(logits,order[...,:2],axis=-1)
    margin=score[...,0]-score[...,1]
    truth_u=len({r.tobytes()for r in labels});pred_u=len({r.tobytes()for r in pred.astype(np.int16)})
    return dict(axis_accuracy=float(np.mean(pred==labels)),all_axes_accuracy=float(np.mean(np.all(pred==labels,axis=1))),
                truth_unique=truth_u,pred_unique=pred_u,code_collision_excess=max(0,truth_u-pred_u), predicted_duplicate_rows=int(len(pred)-pred_u),
                minimum_margin=float(margin.min()),near_margin_count=int((margin<1e-3).sum()), per_axis_used_labels=[int(len(np.unique(pred[:,j])))for j in range(pred.shape[1])]),pred
def alias_control(book):
    # Observationally identical pairs must never be treated as identity
    # evidence merely because the numerical ranking is reproducible.
    # A directly constructed midpoint pair stresses float representation;
    # unit-labeled gallery top2 is a score relation, not admission authority.
    a=book[0,0];b=book[0,1];m=(a+b)*np.float32(.5);d=(a-b)
    eps=np.array([0.,2**-23,2**-20,2**-17,2**-14,2**-11,2**-8],np.float32)
    rows=np.stack([m+e*d for e in eps]+[m-e*d for e in eps])
    q=bfloat_round(rows)
    def score(p,v):
        v=v.astype(np.float64);return v@p.astype(np.float64).T
    p=np.stack([a,b]);s=score(p,rows);sq=score(bfloat_round(p),q)
    return dict(pairs=len(eps),exact_alias_pairs=int(sum(np.array_equal(rows[j].view(np.uint32),rows[j+len(eps)].view(np.uint32))for j in range(len(eps)))),bf16_alias_pairs=int(sum(np.array_equal(q[j].view(np.uint32),q[j+len(eps)].view(np.uint32))for j in range(len(eps)))),bf16_rank_flips=int(np.count_nonzero(s.argmax(1)!=sq.argmax(1))),fp32_value_reference_max_margin_error=float(np.max(np.abs((s[:,0]-s[:,1])-(sq[:,0]-sq[:,1])))),scope="constructed midpoint pairs; float64 score on stored values, no identity admission")
def metrics(v,y,book,labels):
    r,p=classify(v,book,labels);r["rmse"]=float(np.sqrt(np.mean((v-y)**2,dtype=np.float64)));return r,p
def cpu_op(x,w):
    n,b,_=w.shape
    if n==1:return x@w[0]
    return np.einsum("bgi,gij->bgj",x.reshape(-1,n,b),w,optimize=True).reshape(-1,D)
class Backend:
    def __init__(self,name):
        self.name=name;self.functions={}
        if name=="cpu":
            self.device="NumPy CPU";self.version=np.__version__;return
        import jax,jax.numpy as jnp
        self.jax=jax;self.jnp=jnp
        dev=jax.devices("tpu")
        if not dev or dev[0].platform!="tpu":raise RuntimeError("explicit TPU unavailable; no fallback")
        self.dev=dev[0];self.device=str(self.dev);self.version=jax.__version__
        self.count=len(dev)
    def resident(self,x,w):
        t=time.perf_counter()
        if self.name=="cpu":return (x,w),time.perf_counter()-t
        a=self.jax.device_put(x,self.dev);b=self.jax.device_put(w,self.dev)
        a.block_until_ready();b.block_until_ready()
        return (a,b),time.perf_counter()-t
    def fn(self,w):
        if self.name=="cpu":return cpu_op
        jax=self.jax;jnp=self.jnp;n,b,_=w.shape
        if (n,b) in self.functions:return self.functions[n,b]
        def call(a,z):
            if n==1:return jnp.matmul(a,z[0],precision=jax.lax.Precision.HIGHEST)
            return jnp.einsum("bgi,gij->bgj",a.reshape(-1,n,b),z,precision=jax.lax.Precision.HIGHEST).reshape(-1,D)
        self.functions[n,b]=jax.jit(call)
        return self.functions[n,b]
    def wait(self,x):
        if self.name!="cpu":x.block_until_ready()
        return x
    def array(self,x):return np.asarray(self.wait(x))
def forward(backend,x,w):
    (a,b),tx=backend.resident(x,w);fn=backend.fn(w)
    start=time.perf_counter();v=backend.wait(fn(a,b));first=time.perf_counter()-start
    start=time.perf_counter();out=backend.array(v);rx=time.perf_counter()-start
    return out,dict(h2d_s=tx,first_compile_execute_s=first,d2h_s=rx)
def timing(backend,x,w,batch,steps,repeats):
    (a,b),tx=backend.resident(x[:batch],w);fn=backend.fn(w)
    start=time.perf_counter();backend.wait(fn(a,b));first=time.perf_counter()-start
    values=[]
    for _ in range(repeats):
        start=time.perf_counter()
        for __ in range(steps):backend.wait(fn(a,b))
        values.append((time.perf_counter()-start)/steps*1e6)
    return dict(batch=batch,steps=steps,repeats=repeats,host_to_device_s=tx,first_compile_execute_s=first,
        resident_median_us=statistics.median(values),resident_max_us=max(values),
        us_per_item=statistics.median(values)/batch)
def exact_locality(backend,x,w):
    # Modify only first 8 *physical input* coordinates; compare complement
    # first factor (fine), and complete coarser assigned block (coarse).
    p=x[:64].copy();q=p.copy();q[:,:8]+=np.float32(.125)
    y,_=forward(backend,p,w);z,_=forward(backend,q,w);b=w.shape[-1]
    delta=np.abs(y-z)
    return dict(fine_8_complement_exact=bool(np.array_equal(y[:,8:].view(np.uint32),z[:,8:].view(np.uint32))),
                own_block_complement_exact=bool(np.array_equal(y[:,b:].view(np.uint32),z[:,b:].view(np.uint32))) if b<D else None,
                changed_complement_coordinates=int(np.count_nonzero(delta[:,8:])),fine_complement_l1=float(np.sum(delta[:,8:],dtype=np.float64)))
def main():
    p=argparse.ArgumentParser();p.add_argument("--device",choices=("cpu","tpu","paired"),required=True);p.add_argument("--seed",type=int,action="append");p.add_argument("--fit",type=int,default=4096);p.add_argument("--test",type=int,default=4096);p.add_argument("--steps",type=int,default=20);p.add_argument("--repeats",type=int,default=3);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    if a.smoke:a.fit=512;a.test=512;a.steps=3;a.repeats=2
    if not (256<=a.fit<=50000 and 256<=a.test<=50000 and 1<=a.steps<=500 and 1<=a.repeats<=9):raise ValueError("bounded benchmark")
    backends=[Backend("tpu"),Backend("cpu")] if a.device=="paired" else [Backend(a.device)]
    # Construct explicit TPU first, fail before any CPU substitute. Actual CPU
    # then TPU share the same immutable host generation recipe and hashes.
    for b in reversed(backends):run_backend(a,b)
def run_backend(a,b):
    seeds=a.seed or [4711,4721];emit(dict(type="manifest",device=b.device,backend=b.name,version=b.version,device_count=getattr(b,"count",1),seeds=seeds,fit=a.fit,test=a.test,dimension=D,blocks=WIDTHS,batches=BATCHES,noise=.06,policy="Train-only paired anchors; independent held combinations; no organism/semantic claim",precision="FP32; JAX HIGHEST matmul precision; BF16-storage simulated separately"))
    for seed in seeds:
      for geo in ("local","global"):
        book,truth,x,y,t,z,lab=dataset(seed,a.fit,a.test,.06,geo)
        emit(dict(type="data",device=b.device,backend=b.name,seed=seed,geometry=geo,train_input=sha(x),train_target=sha(y),test_input=sha(t),test_target=sha(z),labels=sha(lab),book=sha(book),truth_sha=sha(truth),alias_control=alias_control(book),bytes=sum(o.nbytes for o in (book,truth,x,y,t,z,lab))))
        for width in (D,)+WIDTHS:
          for mode in ("fixed","learned"):
            start=time.perf_counter()
            w=fit(x,y,width) if mode=="learned"else packed(rotate(rng(seed,100+width),width),width)
            fit_s=time.perf_counter()-start
            out,transfer=forward(b,t,w);oracle=cpu_op(t,w)
            m,pred=metrics(out,z,book,lab);ref,refpred=metrics(oracle,z,book,lab)
            quant=bfloat_round(w);qout,_=forward(b,bfloat_round(t),quant);qm,qp=metrics(qout,z,book,lab)
            # Strong matched exact float64 host oracle: same packed coefficients.
            fp64=t.astype(np.float64)@expanded(w).astype(np.float64)
            native_error=np.abs(out.astype(np.float64)-fp64)
            locality=exact_locality(b,t,w)
            times=[timing(b,t,w,batch,a.steps,a.repeats)for batch in BATCHES] if mode=="learned"else []
            emit(dict(type="candidate",device=b.device,backend=b.name,seed=seed,geometry=geo,block_width=width,block_count=D//width,mode=mode,weights_sha=sha(w),weight_bytes=w.nbytes,input_bytes_per_item=D*4,output_bytes_per_item=D*4,macs_per_item=D*width,bf16_represented_weight_bytes=w.size*2,layout_descriptor_bytes_model=16,fit_cpu_s=fit_s,metrics=m,cpu_reference_metrics=ref,device_cpu_max_abs=float(np.max(np.abs(out-oracle))),device_cpu_axis_flips=int(np.count_nonzero(pred!=refpred)),float64_reference_max_abs=float(native_error.max()),simulated_bf16_metrics=qm,simulated_bf16_axis_flips=int(np.count_nonzero(pred!=qp)),locality=locality,transfer=transfer,timing=times))
    emit(dict(type="terminal",status="complete",device=b.device))
if __name__=="__main__":main()
