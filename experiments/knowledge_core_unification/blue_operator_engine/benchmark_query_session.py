"""Reconstructed actual native-source prepared weights and observed g traces.

No physical ticks. Replay chronological per-query operator access sequences
as detached logical tick ordinals, not an assertion of physical authority.
"""
from __future__ import annotations
import argparse,json,lzma
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns
from dataclasses import asdict
import numpy as np
from ..blue_zone_activation import native as base
from ..blue_zone_activation.geometry import Geometry
from .native_operator_bank import OperatorKernel,KernelReader
from .engine import KnowledgeFrame
from .query_session import PreparedModelHandle,PreparedSession
from ..blue_wave17_hypergraph.native_candidate import req

FILES={12149:'native_evidence_native_bank_12149.json.xz',12157:'native_evidence_native_bank_12157.json.xz'}
POLICIES={'page96':dict(max_payload_bytes=96,cache_nodes=False),
          'dag4096':dict(max_payload_bytes=4096,cache_nodes=True),
          'tiny48':dict(max_payload_bytes=48,cache_nodes=False),
          'no_cache':dict(max_payload_bytes=0,cache_nodes=False)}


def sha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def build_reader(kernel,stage,plan,rows,frames):
    fit=[r for r in rows if r['split']=='fit' and (stage=='B' or r['stage']=='A')]
    cal=[r for r in rows if r['split']=='cal' and (stage=='B' or r['stage']=='A')]
    gate=[]
    for c in sorted({r['key'][2] for r in cal}):
        rr=sorted([r for r in cal if r['key'][2]==c],key=lambda r:r['key'])
        gate+=rr[::2]
    frame=lambda r:frames[tuple(r['key'])]
    return KernelReader.fit(kernel,plan,[frame(r)for r in fit],np.array([r['y']for r in fit]),
        [frame(r)for r in gate],np.array([r['y']for r in gate]))


def normalized_bridge(record,reader):
    g=np.zeros(len(reader.bridge_pages))
    for i,w in zip(record['pages'],record['g']):
        if i in reader.bridge_pages:g[reader.bridge_pages.index(i)]=w
    total=float(g.sum())
    return (None,total) if total<=0 else (g/total,total)


def bench_cases(prep,handle,cases,rng,reps=5,policy_names=None):
    """Cases list has explicit query segment; new segment opens new session.
    Baseline is strong PreparedResonator.read(trace=False) every access.
    """
    refs=[prep.read(c['frame'],c['g'],trace=False) for c in cases]
    policy_names=list(POLICIES if policy_names is None else policy_names)
    names=['prepared']+policy_names
    timings={p:[[]for c in cases] for p in names}
    metrics={p:[] for p in names}
    setup={p:[] for p in names};cleanup={p:[] for p in names}
    for rep in range(reps):
        for name in rng.permutation(names):
            name=str(name)
            current=None;session=None;owner=object();epoch=None
            stats=[];init_ns=0;close_ns=0
            for i,c in enumerate(cases):
                f,g=c['frame'],c['g']
                if name!='prepared' and c['segment']!=current:
                    if session is not None:
                        t=perf_counter_ns();session.close();close_ns+=perf_counter_ns()-t
                    t=perf_counter_ns();epoch=object()
                    session=PreparedSession(handle,owner,epoch,c['query'],f,c['tick'],**POLICIES[name])
                    init_ns+=perf_counter_ns()-t;current=c['segment']
                t=perf_counter_ns()
                if name=='prepared':out=prep.read(f,g,trace=False)
                else:out=session.read(owner,epoch,c['query'],f,g,c['tick'],handle.generation)
                ns=perf_counter_ns()-t
                req(out.values.tobytes()==refs[i].values.tobytes(),'prepared session output byte parity')
                timings[name][i].append(int(ns))
                if rep==0:
                    m=dict(cost=asdict(out.costs),exact=True)
                    if name!='prepared':
                        m.update(evaluated_pages=list(out.evaluated_pages),reused_pages=list(out.reused_pages),
                          evaluated_nodes=list(out.evaluated_nodes),reused_nodes=list(out.reused_nodes),
                          cached_payload_bytes=out.cached_payload_bytes,cache_entries=out.cache_entries,
                          evictions=out.evictions,local_new_payload_bytes=out.local_new_payload_bytes,
                          cache_metadata_bytes_lower_bound=out.cache_metadata_bytes_lower_bound)
                    stats.append(m)
            if session is not None:
                t=perf_counter_ns();session.close();close_ns+=perf_counter_ns()-t
            if rep==0:metrics[name]=stats
            setup[name].append(int(init_ns));cleanup[name].append(int(close_ns))
    return dict(cases=[{**{k:v for k,v in c.items() if k not in ('frame','g')},'frame_identity':c['frame'].identity,'g':c['g'].tolist(),
        'result_hash':sha(refs[i].values)}for i,c in enumerate(cases)],timing_ns=timings,setup_ns=setup,cleanup_ns=cleanup,metrics=metrics)


def actual_owner(seed,assets,folder):
    raw=(folder/FILES[seed]).read_bytes()
    receipt=json.loads(lzma.decompress(raw))
    req(receipt['status']=='complete','completed native receipt required')
    core=base.make_core(seed,assets);clock=int(core.chemistry.tick)
    try:
        rows,prov=base.corpus(core,seed,'conditional')
        req(prov['input_hash']==receipt['source']['input_hash'],'native source hash reconstruction mismatch')
        geo=Geometry(seed+12150)
        fr={tuple(r['key']):geo.frame(r['roles'],'factorized') for r in rows}
        lookup={base.prompt(r,k):fr[tuple(r['key'])] for r in rows for k in (0,1)}
        req(int(core.chemistry.tick)==clock,'source extraction advanced clock')
    finally:core.close()
    kernel=OperatorKernel(geo,seed+278)
    rng=np.random.default_rng(seed+951)
    models={};handles={};model_meta={};sequences=[];qualification=[];idx=0
    # All actual held eval reads from eligible tensor/hybrid plans; do not
    # select queries based on success or output. Break session on a new
    # query/plan/frame or any missing bridge access position.
    for arm,a in receipt['arms'].items():
        if a.get('status')!='complete':continue
        for stage,st in a['stages'].items():
            current=[];current_key=None
            def flush():
                nonlocal current,idx
                if current:
                    m=current_key
                    prep=models[m].prepared;handle=handles[m]
                    info=bench_cases(prep,handle,current,rng,reps=5,policy_names=('page96','dag4096','tiny48'))
                    sequences.append(dict(sequence=idx,arm=arm,stage=stage,plan=m[1],prompt=current[0]['query'],
                        frame_h=current[0]['frame'].h.tolist(),length=len(current),analysis=info))
                    idx+=1
                current=[]
            for record in st.get('eval_transport',[]):
                if record.get('kind')!='post_read':continue
                plan=record.get('plan');pos=int(record['pos'])
                if plan not in ('tensor','hybrid'):
                    flush();current_key=None;continue
                key=(stage,plan)
                if key not in models:
                    t=perf_counter_ns();r=build_reader(kernel,stage,plan,rows,fr);fit_ns=perf_counter_ns()-t
                    t=perf_counter_ns();h=PreparedModelHandle(r.prepared,0 if stage=='A' else 1);generation_ns=perf_counter_ns()-t
                    models[key]=r;handles[key]=h
                    model_meta[str(key)]=dict(source_fit_ns=fit_ns,generation_registration_ns=generation_ns,
                        generation_digest=h.generation.content_digest,
                        page_weight_hashes=[sha(p.memory)for p in r.prepared._pages],
                        page_weight_bytes=sum(p.memory.nbytes for p in r.prepared._pages),
                        compiled_bytes=r.prepared.compiled_array_bytes)
                reader=models[key]
                frame=lookup[record['prompt']]
                req(frame.digest==record['frame'],'actual observed native frame mismatch')
                val=reader.read_selected(frame,np.asarray(record['pages']),np.asarray(record['g']))[0]
                ref=np.asarray(record['resonance'])
                err=float(np.max(np.abs(val-ref)))
                qualification.append(dict(arm=arm,stage=stage,plan=plan,prompt=record['prompt'],pos=pos,
                    frame_digest=frame.digest,recorded_output_hash=sha(ref),replayed_output_hash=sha(val),
                    byte_equal=val.tobytes()==ref.tobytes(),max_abs_error=err))
                # Exact source reconstruction is evidence here, fail closed
                # rather than silently using different fitted weights.
                req(err<2e-14,'reconstructed observed source response mismatch')
                g,total=normalized_bridge(record,reader)
                if g is None:
                    flush();current_key=None;continue
                if (current and (key!=current_key or pos!=current[-1]['tick']+1 or record['prompt']!=current[-1]['query'])):
                    flush();current_key=None
                current_key=key
                # Actual token component positions are a detached logical
                # access ordinal; not authoritative physical ticks.
                current.append(dict(frame=KnowledgeFrame(frame.h),g=g,query=record['prompt'],tick=pos,
                    segment=0,observed_pages=record['pages'],observed_g=record['g'],bridge_total=total))
            flush()
    req(bool(sequences),'eligible actual query sequences')
    meta=dict(seed=seed,native_receipt=FILES[seed],receipt_sha256=sha256(raw).hexdigest(),
        source_hash=prov['input_hash'],new_physical_ticks=0,qualification=qualification,models=model_meta,sequences=sequences)
    return meta,models,handles


def stress(models,handles,folder):
    # Actual C source frames (recorded h bytes) from other native owners;
    # controlled synthetic changing g ONLY for computation stress. No claim
    # that these g values are measured or semantic acquisition.
    source=folder/'native_phasor_evidence.xz'
    raw=source.read_bytes();doc=json.loads(lzma.decompress(raw))
    plan=('B','hybrid') if ('B','hybrid') in models else next(iter(models))
    prep=models[plan].prepared;handle=handles[plan];rng=np.random.default_rng(123991)
    out=[]
    for owner in doc:
        frames=[]
        for r in owner['rows']:
            a=np.asarray(r['h'],dtype=np.float64)
            req(sha(a)==r['h_digest'],'recorded native C frame hash')
            frames.append(KnowledgeFrame(a))
        for hold in (1,4,16):
            for seq in range(12):
                cases=[];base_index=int(rng.integers(len(frames)))
                for t in range(16):
                    segment=t//hold;f=frames[(base_index+segment)%len(frames)]
                    g=np.zeros(len(prep._pages));k=int(rng.integers(1,len(g)+1))
                    ix=rng.choice(len(g),k,replace=False);a=rng.uniform(.1,1,k);g[ix]=a/a.sum()
                    cases.append(dict(frame=f,g=g,segment=segment,query=f"controlled:{owner['seed']}:{seq}:{segment}",
                        tick=t,source_frame_index=(base_index+segment)%len(frames)))
                out.append(dict(owner=owner['seed'],hold=hold,sequence=seq,plan=plan,
                    analysis=bench_cases(prep,handle,cases,rng,reps=3)))
    return dict(source_sha=sha256(raw).hexdigest(),model_generation_digest=handle.generation.content_digest,
        note='Actual source h; controlled synthetic gates/hold schedule, no physical ticks or semantic claims.',sequences=out)


def aggregate(seqs):
    names=seqs[0]['analysis']['timing_ns']
    out={}
    for name in names:
        times=[];setup=[];close=[];costs=[];payload=[];local=[];metadata=[];hits=0;miss=0;evict=0
        for s in seqs:
            a=s['analysis'];times.extend(float(np.median(v))/1000 for v in a['timing_ns'][name])
            setup.append(float(np.median(a['setup_ns'][name]))/1000);close.append(float(np.median(a['cleanup_ns'][name]))/1000)
            for m in a['metrics'][name]:
                costs.append(m['cost'])
                if name!='prepared':
                    payload.append(m['cached_payload_bytes']);local.append(m['local_new_payload_bytes']);metadata.append(m['cache_metadata_bytes_lower_bound'])
                    hits+=len(m['reused_pages']);miss+=len(m['evaluated_pages']);evict+=m['evictions']
        total=sum(times)+sum(setup)+sum(close)
        out[name]=dict(accesses=len(times),queries=len(seqs),mean_case_medians_us=float(np.mean(times)),
            median_case_medians_us=float(np.median(times)),amortized_with_setup_cleanup_us=total/len(times),
            setup_total_us=sum(setup),cleanup_total_us=sum(close),
            costs={k:sum(c[k] for c in costs)for k in costs[0]},
            page_hits=hits,page_misses=miss,evictions=evict,peak_payload=max(payload,default=0),
            max_local_new_payload=max(local,default=0),max_metadata_lower_bound=max(metadata,default=0))
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--folder',type=Path,default=Path(__file__).parent);args=p.parse_args()
    owners=[]
    for seed in FILES:
        o,models,handles=actual_owner(seed,args.assets,args.folder);owners.append(o)
        print(seed,len(o['qualification']),sum(x['byte_equal'] for x in o['qualification']),len(o['sequences']),flush=True)
    st=stress(models,handles,args.folder)
    data=dict(owners=owners,stress=st,new_physical_ticks=0,numpy=np.__version__,
        summary=dict(actual=[dict(seed=o['seed'],all=aggregate(o['sequences']),
            repeated=aggregate([s for s in o['sequences'] if s['length']>1]) if any(s['length']>1 for s in o['sequences']) else None)for o in owners],
            stress={str(hold):aggregate([s for s in st['sequences'] if s['hold']==hold]) for hold in (1,4,16)}))
    (args.folder/'query_session_evidence.json.xz').write_bytes(lzma.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),preset=6))
    (args.folder/'query_session_evidence_summary.json').write_text(json.dumps(data['summary'],indent=2,allow_nan=False))
    print('stress',len(st['sequences']),flush=True)

if __name__=='__main__':main()
