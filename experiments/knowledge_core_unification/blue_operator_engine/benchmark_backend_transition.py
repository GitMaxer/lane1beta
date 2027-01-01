"""Mixed source, support, capacity and page-locality workload.
FIT owners independent of held; each timed action executes ONE backend per
batch. Actual detached typed HKB fields, archived C h, physical binary events.
Synthetic capacity/fanout/locality schedule, no native ticks.
"""
from __future__ import annotations
import argparse,base64,json,lzma,collections,statistics,platform
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns
import numpy as np
from .backend_transition import BackendPolicy,BatchGeometry,POLICIES,context,levels
from .tensor_sketch import TensorSketch,_frozen
from .test_hkb_query_lease import typed_fixture
from .hkb_adaptive_path import pack_field
from .engine import KnowledgeFrame

WIDTHS=(32,64,256,512)
KINDS=('typed','native_c','physical_binary')
FIT_STREAMS=((13971,12149,13411),(13973,13411,13721))
HELD_STREAMS=((13979,12157,13417),(13983,13417,13723))
REPS=4

def need(ok,msg):
    if not ok:raise AssertionError(msg)

def sha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read_xz(p):return json.loads(lzma.decompress(p.read_bytes()))
def unpack(d):
    b=base64.b64decode(d['data']);need(sha256(b).hexdigest()==d['sha256'],'exact archived binary bytes')
    return np.frombuffer(b,dtype=np.dtype(d.get('dtype','<f4'))).reshape(d['shape'])

def fields(owner,kind,label,h,source_sha):
    a=np.asarray(h,dtype=np.float64).reshape(64);out=[]
    for i,(l,r)in enumerate(((a[:24],a[24:48]),(a[:24],a[48:]))):
        out.append(dict(kind=kind,owner=owner,source=label,pair=i,source_sha=source_sha,x=_frozen(l,np.float64),y=_frozen(r,np.float64)))
    return out

def inventory(folder):
    """All actual source numeric arrays, never synthesized from counts."""
    out={};source_files={}
    for seed in sorted({s[0]for s in FIT_STREAMS+HELD_STREAMS}):
        b,records,pairs,fit,cal,held,_,_=typed_fixture(seed,counts=(2,2,12));rows=[]
        for p in held:
            h=pack_field(p.before);rows+=fields(seed,'typed',p.ref.event,h,sha(h))
        out['typed',seed]=rows
    src=folder/'query_session_evidence.json.xz';source_files[src.name]=sha256(src.read_bytes()).hexdigest();r=read_xz(src)
    for owner in r['owners']:
        seed=owner['seed'];rows=[];seen=set()
        for seq in owner['sequences']:
            h=np.array(seq['frame_h'],dtype=np.float64);pin=KnowledgeFrame(h).identity;need(pin==seq['analysis']['cases'][0]['frame_identity'],'actual archived C frame hash')
            if pin in seen:continue
            seen.add(pin);rows+=fields(seed,'native_c',f'{seq["sequence"]}:{seq["arm"]}:{seq["stage"]}',h,sha(h))
        out['native_c',seed]=rows
    src=folder/'native_phasor_evidence.xz';source_files[src.name]=sha256(src.read_bytes()).hexdigest();r=read_xz(src)
    for owner in r:
        seed=owner['seed'];fr=[];events=[]
        for j,row in enumerate(owner['rows']):
            h=np.array(row['h'],dtype=np.float64);need(sha(h)==row['h_digest'],'actual phasor C source hash')
            fr+=fields(seed,'native_c',f'phasor:{j}',h,row['h_digest'])
            for k,rec in enumerate(row['actual']['AB']['records']):
                spikes=unpack(rec['spikes']);need(spikes.shape==(2,1,128)and np.all((spikes==0)|(spikes==1)),'actual binary physical events')
                events.append(dict(kind='physical_binary',owner=seed,source=f'phasor:{j}:AB:{k}',pair=0,source_sha=rec['spikes']['sha256'],x=_frozen(spikes[0,0],spikes.dtype),y=_frozen(spikes[1,0],spikes.dtype)))
        out['native_c',seed]=fr;out['physical_binary',seed]=events
    for seed in (13721,13723):
        src=folder/f'native_event_bridge_evidence_{seed}.json.xz';source_files[src.name]=sha256(src.read_bytes()).hexdigest();r=read_xz(src);need(r['status']=='complete','complete physical bridge receipt')
        events=[]
        for rec in r['records']['0:dense_copy']['rows']:
            s=rec['physical']['spikes'];spikes=unpack(s);need(spikes.shape==(2,1,128)and np.all((spikes==0)|(spikes==1)),'actual continuous binary physical events')
            events.append(dict(kind='physical_binary',owner=seed,source=f'continuous:0:{rec["i"]}',pair=0,source_sha=s['sha256'],x=_frozen(spikes[0,0],spikes.dtype),y=_frozen(spikes[1,0],spikes.dtype)))
        out['physical_binary',seed]=events
    need(all(out[k,s]for ss in FIT_STREAMS+HELD_STREAMS for k,s in zip(KINDS,ss)),'all source owners')
    return out,source_files

class Pool:
    def __init__(self,seed):self.seed=seed;self._ops={};self._batches={}
    def geom(self,kind,p,q,w,group,n):
        k=(kind,p,q,w,group);base=self._ops.get(k)
        if base is None:
            # Independently authored fixed signed hash tables; not a learned
            # memory. Same geometry across every policy in this stream.
            s=self.seed+KINDS.index(kind)*10000019+p*100003+q*1009+w*31+group*1000003
            base=tuple(TensorSketch.create(p,q,w,s+j*97)for j in range(8));self._ops[k]=base
        kk=k+(n,);g=self._batches.get(kk)
        if g is None:g=BatchGeometry(kind,base[:n]);self._batches[kk]=g
        return g
    def metadata(self):
        return dict(geometry_seed=self.seed,operator_hash_bytes=sum(sum(x.nbytes for x in v)for v in self._ops.values()),
            gate_zero_static_bytes=sum(sum(x.static_bytes for x in g.gates)for g in self._batches.values()),unique_geometry_groups=len(self._ops),registered_batches=len(self._batches))

def schedule(inventory,owners,seed):
    pool=Pool(seed);by={};pos=collections.Counter()
    for kind,owner in zip(KINDS,owners):
        for s in inventory[kind,owner]:by.setdefault((kind,len(s['x']),len(s['y'])),[]).append(s)
    tasks=[];phase_plan=(('hot_blocks',96),('rotating_pages',144),('support_capacity_shift',144))
    for phase,n in phase_plan:
        for i in range(n):
            if phase=='hot_blocks':
                k=KINDS[(i//8)%3];w=WIDTHS[(i//8)%4];fan=(1,2,4,8)[(i//8+1)%4];group=0;pair=(i//8)%2
            elif phase=='rotating_pages':
                k=KINDS[(i//8)%3];w=WIDTHS[(i+i//8)%4];fan=(1,2,4,8)[(i//3+i)%4];group=1+i%12;pair=(i//4)%2
            else:
                k=KINDS[(i//24+1)%3];w=WIDTHS[(i//12+2)%4];fan=(1,8,2,4)[(i//12)%4];group=0 if i%12<8 else 1+i%12;pair=(i//6)%2
            p,q=(128,128)if k=='physical_binary'else(24,24 if pair==0 else 16)
            kk=(k,p,q);rows=by[kk];s=rows[pos[kk]%len(rows)];pos[kk]+=1
            g=pool.geom(k,p,q,w,group,fan);tasks.append(dict(phase=phase,source=s,geom=g,width=w,group=group,fan=fan))
    return tasks,pool

def reference(task):return tuple(op.bind(task['source']['x'],task['source']['y'],'outer')for op in task['geom'].operators)

def compare(task,values,refs):
    x,y=task['source']['x'],task['source']['y'];scale=max(1.,float(np.sum(abs(x),dtype=np.float64)*np.sum(abs(y),dtype=np.float64)))
    ma=0.;bit=0
    for z,r in zip(values,refs,strict=True):
        err=float(np.max(abs(z-r)));ma=max(ma,err);bit+=z.tobytes()==r.tobytes()
        if task['source']['kind']=='physical_binary':need(np.array_equal(z,r),'binary exact integer parity failed')
        else:need(err<=1e-12*scale,'mathematical tensor backend tolerance failed')
    return dict(max_abs=ma,max_scaled=ma/scale,bitwise=bit,bindings=len(refs))

def project_row(task):
    s=task['source'];return dict(phase=task['phase'],kind=s['kind'],owner=s['owner'],source=s['source'],pair=s['pair'],source_sha=s['source_sha'],left_sha=sha(s['x']),right_sha=sha(s['y']),left_nnz=int(np.count_nonzero(s['x'])),right_nnz=int(np.count_nonzero(s['y'])),p=len(s['x']),q=len(s['y']),width=task['width'],group=task['group'],fan=task['fan'])

def calibrate(tasks,pool,seed):
    rng=np.random.default_rng(seed+301);records=[];sumtimes=collections.defaultdict(collections.Counter);weights=collections.Counter();last=None
    # FIT runs full sequential locality schedule per exact backend (not
    # immediately timing all candidates on the same hot page). For the FFT
    # stream, preserve binary requests with its fixed safe dense mode without
    # admitting them as FFT observations. No unexecuted cost is added.
    refs=[reference(t)for t in tasks]
    raw=[{b:[]for b in t['geom'].modes}for t in tasks];errors=[{}for t in tasks]
    for _ in range(3):
        for candidate in rng.permutation(('dense','event','direct','fft')):
            candidate=str(candidate);observed=[];timing=[]
            for task in tasks:
                g=task['geom'];s=task['source'];b=candidate if candidate in g.modes else'dense'
                t=perf_counter_ns();z=g.bind(s['x'],s['y'],b);timing.append(perf_counter_ns()-t);observed.append((b,z))
            for i,(task,(b,z),ns,ref)in enumerate(zip(tasks,observed,timing,refs,strict=True)):
                if b==candidate:raw[i][b].append(ns);errors[i][b]=compare(task,z,ref)
                else:compare(task,z,ref)
    for i,task in enumerate(tasks):
        g=task['geom'];s=task['source'];x,y=s['x'],s['y'];h=g is last;last=g;k,nx,ny=context(g,x,y,h)
        med={b:statistics.median(v)for b,v in raw[i].items()}
        for key in levels(k):
            for b,t in med.items():sumtimes[key][b]+=t
            weights[key]+=task['fan']
        records.append(dict(row=project_row(task),key=k,hot=h,timings_ns=raw[i],errors=errors[i]))
    return sumtimes,weights,dict(pool=pool.metadata(),records=records)

def choose_profile(calibrations):
    sums=collections.defaultdict(collections.Counter);weights=collections.Counter()
    for ss,ww,_ in calibrations:
        for k,v in ss.items():sums[k].update(v)
        weights.update(ww)
    return {k:{b:v/weights[k]for b,v in a.items()}for k,a in sums.items()}

def ledger(task,b):
    g=task['geom'];x,y=task['source']['x'],task['source']['y'];out=collections.Counter()
    if g.kind=='physical_binary':
        for op in g.gates:
            _,r=op.ledger(x,y,'active'if b=='event'else b)
            out.update(products_known=r['products']or 0,fft_bins=r['fft_bins'],fold_additions=r['fold_additions'],source_hash_terms=r['source_hash_terms'],support_scan_coefficients=r['support_scan_coefficients'],source_validation_coefficients=r['source_validation_coefficients'],zero_shortcuts=int(r['mode']=='zero'))
    else:
        for op in g.operators:
            r=op.receipt(x,y,b)
            out.update(products_known=r.products or 0,fft_bins=r.fft_bins,fold_additions=r.fold_additions,source_hash_terms=r.hash_terms,pair_address_terms=r.pair_address_terms,source_sign_terms=r.source_sign_terms)
    return dict(out)

def held_trial(tasks,pool,profile,seed,reps=REPS):
    rng=np.random.default_rng(seed+199);refs=[reference(t)for t in tasks];records={n:[]for n in POLICIES};ledger_memo={};setup={n:[]for n in POLICIES}
    for rep in range(reps):
        for n in rng.permutation(POLICIES):
            n=str(n);t=perf_counter_ns();policy=BackendPolicy(n,profile,allow_mathematical=True,seed=seed+rep+711);setup[n].append(perf_counter_ns()-t)
            observed=[];timing=[]
            # No reference/backend probe between timed requests. Validation
            # and diagnostic operation ledger replay after whole stream.
            for task in tasks:
                x,y=task['source']['x'],task['source']['y'];t=perf_counter_ns();v=policy.execute(task['geom'],x,y);timing.append(perf_counter_ns()-t);observed.append(v)
            rr=[]
            for i,(task,v,dt,ref)in enumerate(zip(tasks,observed,timing,refs,strict=True)):
                parity=compare(task,v.values,ref);k=(i,v.backend)
                if k not in ledger_memo:ledger_memo[k]=ledger(task,v.backend)
                rr.append(dict(backend=v.backend,total_ns=dt,reader_ns=v.reader_ns,exploratory=v.exploratory,key=v.feature_key,update_key=v.measured_update_key,support=v.support,outputs_sha=[sha(a)for a in v.values],error=parity,work=ledger_memo[k]))
            records[n].append(dict(rows=rr,contexts=policy.contexts,explorations=policy.explorations,updates=policy.updates,evictions=policy.evictions,memory_lower_bound=policy.memory_lower_bound))
    oracle=[]
    for i in range(0,len(tasks),16):
        t=tasks[i];g=t['geom'];s=t['source'];times={b:[]for b in g.modes}
        for _ in range(3):
            for b in rng.permutation(g.modes):
                b=str(b);start=perf_counter_ns();z=g.bind(s['x'],s['y'],b);times[b].append(perf_counter_ns()-start);compare(t,z,refs[i])
        med={b:statistics.median(x)for b,x in times.items()};oracle.append(dict(index=i,best=min(med,key=med.get),timings_ns=times,median_ns=med))
    return dict(pool=pool.metadata(),tasks=[project_row(t)for t in tasks],setup_ns=setup,records=records,sampled_posthoc_oracle=oracle,summary=summarize(records,setup,tasks,oracle))

def summarize(records,setup,tasks,oracle):
    out={}
    for n,runs in records.items():
        nrows=len(tasks);per=[statistics.median(r['rows'][i]['total_ns']for r in runs)/1e3 for i in range(nrows)];kernel=[statistics.median(r['rows'][i]['reader_ns']for r in runs)/1e3 for i in range(nrows)]
        costs=collections.Counter();choices=collections.Counter();bits=bindings=0;maxerr=maxscaled=0
        for run in runs:
            for r in run['rows']:
                costs.update(r['work']);choices[r['backend']]+=1;bits+=r['error']['bitwise'];bindings+=r['error']['bindings'];maxerr=max(maxerr,r['error']['max_abs']);maxscaled=max(maxscaled,r['error']['max_scaled'])
        phases={}
        for phase in sorted({t['phase']for t in tasks}):
            idx=[i for i,t in enumerate(tasks)if t['phase']==phase];phases[phase]=dict(mean_total_us=statistics.mean(per[i]for i in idx),mean_reader_us=statistics.mean(kernel[i]for i in idx))
        sample_delta=[]
        for q in oracle:
            i=q['index'];best=q['median_ns'][q['best']]/1000;sample_delta.append(kernel[i]-best)
        su=statistics.median(setup[n])/1000
        out[n]=dict(batches=nrows,repetitions=len(runs),executed_bindings=bindings,bitwise_bindings=bits,max_abs_error=maxerr,max_scaled_error=maxscaled,
            mean_total_us=statistics.mean(per),mean_reader_us=statistics.mean(kernel),mean_overhead_estimate_us=statistics.mean(per)-statistics.mean(kernel),
            amortized_setup_total_us=(sum(per)+su)/nrows,setup_us=su,median_batch_us=statistics.median(per),
            choices_all=choices,ledger_all=dict(costs),max_contexts=max(r['contexts']for r in runs),max_explorations=max(r['explorations']for r in runs),mean_explorations=statistics.mean(r['explorations']for r in runs),
            max_evictions=max(r['evictions']for r in runs),end_memory_lower_bound={k:max(r['memory_lower_bound'][k]for r in runs)for k in runs[0]['memory_lower_bound']},phases=phases,sampled_posthoc_reader_delta_us=statistics.mean(sample_delta))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,default=Path(__file__).parent);a=p.parse_args();inv,srcfiles=inventory(a.folder)
    cc=[]
    for j,owners in enumerate(FIT_STREAMS):
        seed=14001+j*11;tasks,pool=schedule(inv,owners,seed);cc.append(calibrate(tasks,pool,seed));print('FIT',owners,len(tasks),flush=True)
    profile=choose_profile(cc);held=[]
    for j,owners in enumerate(HELD_STREAMS):
        seed=14031+j*11;tasks,pool=schedule(inv,owners,seed);r=held_trial(tasks,pool,profile,seed);r.update(owners=owners,seed=seed);held.append(r);print('HELD',owners,{k:round(v['amortized_setup_total_us'],2)for k,v in r['summary'].items()},flush=True)
    sources=[dict(**{a:v for a,v in s.items()if a not in ('x','y')},x=s['x'].tolist(),y=s['y'].tolist(),dtype_x=s['x'].dtype.str,dtype_y=s['y'].dtype.str)for rows in inv.values()for s in rows]
    result=dict(scope='detached mixed actual-source replay; controlled capacity/fanout/locality; causal one execution per batch; no native ticks',cpu=platform.processor(),numpy=np.__version__,fit_owner_streams=FIT_STREAMS,held_owner_streams=HELD_STREAMS,source_archive_sha=srcfiles,new_physical_ticks=0,sources=sources,
        fit=[c[2]for c in cc],profile=[dict(key=k,value=v)for k,v in profile.items()],held=held)
    path=a.folder/'backend_transition_evidence.json.xz';path.write_bytes(lzma.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),preset=6))
    summary=dict(new_physical_ticks=0,fit_owner_streams=FIT_STREAMS,held_owner_streams=HELD_STREAMS,profiles=len(profile),source_counts={str(k):len(v)for k,v in inv.items()},held=[dict(owners=h['owners'],seed=h['seed'],pool=h['pool'],summary=h['summary'])for h in held]);(a.folder/'backend_transition_evidence_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));print('done',path.stat().st_size,flush=True)
if __name__=='__main__':main()
