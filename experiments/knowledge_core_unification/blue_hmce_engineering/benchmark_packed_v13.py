#!/usr/bin/env python3
"""Actual frozen R11 sparse implementation vs exact packed workspace optimization.
No new native owner: q64 inference 64 archived physical stock q only.
"""
import argparse,base64,gzip,hashlib,json,math,os,platform,resource,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from packed_bridge_v13 import PackedBridge,Shape,byte_sha
from test_packed_bridge_v13 import ref_shape,assert_state,PIN
from typed_geometry import require,sha,canon
HERE=Path(__file__).resolve().parent
SCALES=(Shape(32,8,10),Shape(64,64,10),Shape(256,64,12),Shape(1024,256,16),Shape(2048,512,24))
SEEDS=(8101,8117)
ARCHIVE=HERE.parent/'blue_hmce_native/results/crossed_v4_read_3461.part-000.jsonl.gz'
ARCHIVE_SHA='8f0f5dccb6f166a38a5086a46521c9bcbefc37d39d5e5652e5ada0751aea8400'
def require_env():
    require(os.environ.get('OPENBLAS_NUM_THREADS')=='1'and os.environ.get('OMP_NUM_THREADS')=='1','one BLAS/OMP thread')
def archive_q():
    hh=hashlib.sha256()
    with ARCHIVE.open('rb')as f:
        for chunk in iter(lambda:f.read(1<<20),b''):hh.update(chunk)
    require(hh.hexdigest()==ARCHIVE_SHA,'exact actual archived source file')
    rows=[];seen=set()
    with gzip.open(ARCHIVE,'rt')as f:
        for line_num,line in enumerate(f,1):
            z=json.loads(line)
            if z.get('stage')=='start':require(z['seed']==3461,'actual source seed');continue
            if z.get('stage')!='panel'or z.get('mode')!='stock'or z['key']in seen:continue
            if z['tag'] not in ('pre-first','post-first','pre-second','post-second','pre','post'):continue
            chosen=[e for e in z['events']if e['stage']=='selected_query']
            if len(chosen)!=1:continue
            q=chosen[0]['q'];raw=base64.b64decode(q['b64'])
            require(q['shape']==[64]and q['dtype']=='float32'and sha(raw)==q['sha256'],'exact archived native selected q64')
            rows.append(dict(source=z['key'],tag=z['tag'],split=z['split'],line=line_num,raw_sha=q['sha256'],q_b64=q['b64'],owner_after=z['owner_after']))
            seen.add(z['key'])
            if len(rows)==64:break
    require(len(rows)==64,'64 unique stock actual query sources for inference only')
    return np.stack([np.frombuffer(base64.b64decode(r['q_b64']),dtype='<f4')for r in rows]),rows
def schedule(s,seed,steps):
    rng=np.random.default_rng(seed+1000);X=rng.normal(size=(steps,s.nin));Y=np.empty((steps,s.nout));cols=rng.integers(s.nin,size=(2,s.nout));sign=rng.choice([-1.,1.],size=(2,s.nout))
    for i,x in enumerate(X):
        ph=int(i>=steps//2);Y[i]=sign[ph]*x[cols[ph]]+.01*rng.normal(size=s.nout)
    return X,Y
def sparse_reference_bytes(a):
    fields={k:getattr(a,k).nbytes for k in ('support','val','corr','left','right')}
    return dict(weight_bytes=fields['val'],index_bytes=fields['support'],correlation_bytes=fields['corr'],unused_dense_factor_bytes=fields['left']+fields['right'],
                temporary_workspace_bytes=0,persistent_array_bytes=sum(fields.values()),allocated_array_bytes=sum(fields.values()))
def benchmark_loop(fn,loops,reps=3):
    fn();fn();cp=[];wall=[]
    for _ in range(reps):
        t=time.process_time_ns();w=time.perf_counter_ns()
        for __ in range(loops):fn()
        cp.append((time.process_time_ns()-t)/loops/1e3);wall.append((time.perf_counter_ns()-w)/loops/1e3)
    return dict(cpu_us=statistics.median(cp),wall_us=statistics.median(wall),cpu_reps_us=cp,wall_reps_us=wall,loops=loops)
def profile_train(make,X,Y,interval=8):
    a=make();u=[];v=[];uw=[];vw=[];dig=hashlib.sha256();changes=0
    for i,(x,y) in enumerate(zip(X,Y)):
        t=time.process_time_ns();w=time.perf_counter_ns();r=a.update(x,y);u.append(time.process_time_ns()-t);uw.append(time.perf_counter_ns()-w);dig.update(canon(r))
        if (i+1)%interval==0:
            t=time.process_time_ns();w=time.perf_counter_ns();z=a.adapt(True);v.append(time.process_time_ns()-t);vw.append(time.perf_counter_ns()-w);dig.update(canon(z));changes+=len(z['changes'])
    return dict(update_cpu_us=sum(u)/1e3/len(u),adapt_cpu_us=sum(v)/1e3/len(v),total_cpu_ms=(sum(u)+sum(v))/1e6,
        update_wall_us=sum(uw)/1e3/len(uw),adapt_wall_us=sum(vw)/1e3/len(vw),total_wall_ms=(sum(uw)+sum(vw))/1e6,
        trajectory_sha=dig.hexdigest(),actual_correlation_multiplies=a.total_ops,actual_correlation_adds=a.total_ops,
        replacements=changes,updates=len(u),adapt_calls=len(v),operator_sha=byte_sha(a.matrix()),support_sha=byte_sha(a.support),corr_sha=byte_sha(a.corr))
def memory(make,x,y,packed):
    # Allocations tracked by Python and NumPy tracemalloc domain; not process-wide RSS.
    tracemalloc.start();a=make();base=sparse_reference_bytes(a)if not packed else a.bytes();cold_curr,cold_peak=tracemalloc.get_traced_memory()
    tracemalloc.reset_peak();a.update(x,y);update_curr,update_peak=tracemalloc.get_traced_memory()
    tracemalloc.reset_peak();a.adapt(True);adapt_curr,adapt_peak=tracemalloc.get_traced_memory()
    resident=sparse_reference_bytes(a)if not packed else a.bytes();tracemalloc.stop()
    return dict(cold_arrays=base,warm_arrays=resident,cold_traced_current=cold_curr,cold_traced_peak=cold_peak,
        update_traced_current=update_curr,update_traced_peak=update_peak,adapt_traced_current=adapt_curr,adapt_traced_peak=adapt_peak,
        max_update_adapt_traced_peak=max(update_peak,adapt_peak))
def audit_pair(a,b,X,Y,emit,shape,seed,mode):
    assert_state(a,b);n=0;changes=0
    for i,(x,y)in enumerate(zip(X,Y)):
        p=a.predict(x);q=b.predict(x);require(byte_sha(p)==byte_sha(q),'exact real prediction before update')
        ra=a.update(x,y);rb=b.update(x,y);require(ra==rb,'exact original update receipt')
        assert_state(a,b);n+=1
        emit(dict(stage='equivalence_update',shape=shape,seed=seed,mode=mode,step=i,predict_sha=byte_sha(p),update_receipt=ra,
                  corr_sha=byte_sha(a.corr),val_sha=byte_sha(a.val),support_sha=byte_sha(a.support),operator_sha=byte_sha(a.matrix()),matched=True))
        if (i+1)%8==0:
            sa=a.adapt(True);sb=b.adapt(True);require(sa==sb,'exact original structural decision receipt')
            assert_state(a,b);changes+=len(sa['changes'])
            emit(dict(stage='equivalence_adapt',shape=shape,seed=seed,mode=mode,step=i,receipt=sa,matched=True))
    return dict(updates=n,replacements=changes)
def inference(a,b,X,scale):
    y=np.stack([a.predict(x)for x in X]);z=b.predict_batch(X);require(y.dtype==z.dtype and byte_sha(y)==byte_sha(z),'exact batch64')
    M=a.matrix();dense1=M@X[0];dense64=X@M.T
    one_exact=byte_sha(a.predict(X[0]))==byte_sha(dense1);batch_exact=byte_sha(y)==byte_sha(dense64)
    loops1=3000 if scale.nin<1024 else 1200;loops64=240 if scale.nin<1024 else 80
    fns={'ref_batch1':(lambda:a.predict(X[0]),loops1),'packed_batch1':(lambda:b.predict(X[0]),loops1),
         'ref_loop_batch64':(lambda:np.stack([a.predict(x)for x in X]),loops64),'packed_batch64':(lambda:b.predict_batch(X),loops64),
         'dense_cached_batch1':(lambda:M@X[0],loops1),'dense_cached_batch64':(lambda:X@M.T,loops64),
         'dense_rebuild_batch1':(lambda:a.matrix()@X[0],max(50,loops1//10))}
    # Repeat interleaved by implementation; static model no mutation.
    timings={k:benchmark_loop(fn,l)for k,(fn,l)in fns.items()}
    return dict(source_kind='actual_archived_native_q64_inference_only'if scale.nin==64 else'synthetic_shape_stress',input_sha=byte_sha(X),dtype=str(X.dtype),
        output_sha=byte_sha(y),exact_packed=True,dense_cached_bitwise_single=one_exact,dense_cached_bitwise_batch64=batch_exact,
        dense_cached_batch64_max_abs_error=float(np.max(np.abs(y-dense64))),dense_matrix_bytes=M.nbytes,timings=timings)
def run(out):
    require_env();Q,qq=archive_q();files=out/'receipts.jsonl'
    with files.open('x')as file:
        def emit(z):file.write(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');file.flush()
        emit(dict(stage='start',r11_source_sha=PIN,archive_sha=ARCHIVE_SHA,native_query_sources=qq,numpy=np.__version__,platform=platform.platform(),cpu_affinity=len(os.sched_getaffinity(0)),blas_threads=1,
                  audit_seeds=SEEDS,scales=[s.__dict__ for s in SCALES],adapt_interval=8,training='synthetic planted changing transition law, no native acquisition'))
        allrows=[]
        for scale in SCALES:
            si=scale.__dict__;steps=128 if scale.nin<1024 else 64
            for mode in ('fixed','adaptive'):
                with ref_shape(scale)as ref:
                    verified=[]
                    for seed in SEEDS:
                        X,Y=schedule(scale,seed,steps);a=ref.Bridge(mode,seed);b=PackedBridge(mode,seed,scale)
                        verified.append(audit_pair(a,b,X,Y,emit,si,seed,mode))
                    if mode=='adaptive':require(sum(r['replacements']for r in verified)>0,'actual adaptive edge replacements witnessed')
                    # Identical trained endpoint for inference. Native q64 only query,
                    # never used as target or transition observation.
                    V=Q if scale.nin==64 else np.random.default_rng(4113+scale.nin).normal(size=(64,scale.nin))
                    pred=inference(a,b,V,scale)
                    # Paired interleaved profiling, same inputs and fresh seed each repeat.
                    prof={'reference':[],'packed':[]}
                    makers={'reference':lambda:ref.Bridge(mode,SEEDS[0]),'packed':lambda:PackedBridge(mode,SEEDS[0],scale)}
                    X,Y=schedule(scale,SEEDS[0],steps)
                    for trial in range(3):
                        order=('reference','packed')if trial%2==0 else('packed','reference')
                        for key in order:prof[key].append(profile_train(makers[key],X,Y))
                        rr,pp=prof['reference'][-1],prof['packed'][-1]
                        for k in ('trajectory_sha','actual_correlation_multiplies','actual_correlation_adds','replacements','updates','adapt_calls','operator_sha','support_sha','corr_sha'):
                            require(rr[k]==pp[k],'exact timed trajectory '+k)
                    timing={k:{m:statistics.median(r[m]for r in vv)for m in ('update_cpu_us','adapt_cpu_us','total_cpu_ms','update_wall_us','adapt_wall_us','total_wall_ms')}for k,vv in prof.items()}
                    mem={key:memory(fn,X[0],Y[0],key=='packed')for key,fn in makers.items()}
                    r=dict(stage='profile',shape=si,mode=mode,exact_audit=verified,inference=pred,profile_trials=prof,timings=timing,memory=mem,
                           speedup=dict(update=timing['reference']['update_cpu_us']/timing['packed']['update_cpu_us'],adapt=timing['reference']['adapt_cpu_us']/timing['packed']['adapt_cpu_us'],
                           total=timing['reference']['total_cpu_ms']/timing['packed']['total_cpu_ms'],batch1=pred['timings']['ref_batch1']['cpu_us']/pred['timings']['packed_batch1']['cpu_us'],
                           batch64=pred['timings']['ref_loop_batch64']['cpu_us']/pred['timings']['packed_batch64']['cpu_us']))
                    allrows.append(r);emit(r);print(si,mode,r['speedup'],flush=True)
        end=dict(stage='terminal',status='EXACT_EQUIVALENCE_COMPLETE',verified_updates=sum(sum(x['updates']for x in r['exact_audit'])for r in allrows),
                 verified_replacements=sum(sum(x['replacements']for x in r['exact_audit'])for r in allrows),configs=len(allrows),peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 native_owner=False,native_acquisition_claim=False)
        emit(end)
        (out/'summary.json').write_text(json.dumps(dict(profile=allrows,terminal=end),indent=2,sort_keys=True)+'\n')
        print(end)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);run(a.out)
