"""Actual HKB typed report fixture populated with pinned measured descriptors.

Source views are reported external fixture values, NOT authenticated facts.
HKB aggregate disagreement remains untouched. Exact current pair batch vs
equally deduplicated direct reported observation baseline.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from itertools import combinations
from time import perf_counter
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS,EVENT,encode
from .test_cross_space import packet
from .triangle_transport import encode_source
from .benchmark_wisdm_interspace import weights,moments
from .benchmark_relation_orientation import endpoint_sha
from .benchmark_factorized_relation_atlas import availability
from .current_report_relation_atlas import (ReportEndpointRequest,ReportAtlasProof,build_current_report_atlas,project_current_report_relation,direct_current_report_relation,
 project_current_report_relations,direct_current_report_relations,read_report_endpoint,_records,_cost,proof_manifest)
from .factorized_relation_atlas import DenseAtlas
from .relation_atlas_wire import pack_numeric_atlas,restore_numeric_atlas
from .prepare_chain_shards import file_hash

MODES=('actual','random10','complementary')

def fixture(root,meta,mode):
    path=root/meta['source_file'];assert file_hash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    p=root/meta['fit_target'];assert file_hash(p)==meta['fit_sha']
    with np.load(p,allow_pickle=False)as f:Y=f['y'];assert np.array_equal(f['ids'],s['fit_ids'])
    X=s['fit_x'];g=s['fit_g'];a=s['fit_a'];keep=availability(X,g,a,mode,meta['seed']);Y=Y[keep];g=g[keep];a=a[keep];w=weights(g);mu,scale=moments(Y,w);bary,_=encode_source(Y,mu,scale);labels=tuple(LABELS[:Y.shape[1]//2]);contexts=tuple(sorted(set(map(str,a))));scope=f'fixture-{meta["source"]}-{meta["target"]}';namespace=f'report-{meta["seed"]}-{meta["source"]}-{mode}'
    b=KnowledgeBody(namespace,('observer','descriptor','other'),{'loc':('observer','object')});raws=[];t=perf_counter()
    for u,c,y,p in zip(g,a,Y,bary,strict=True):
        u=int(u);c=str(c);source=f'measured:{endpoint_sha(u,c,meta["target"],y)}';raw=encode(dict(version=EVENT,origin='external',source=source,revision=0,group=f'actor:{u}',event=f'event:{c}',scope=scope,context=c,time=1,predicate='loc',left='observer',right='descriptor',present=True,before={},after={k:list(map(float,v))for k,v in zip(labels,p,strict=True)},intervals={}))
        b.write(raw);raws.append(raw)
    writems=1000*(perf_counter()-t);requests=tuple(ReportEndpointRequest(c,packet(c,'observer',scope=scope),f'event:{c}','descriptor',labels)for c in contexts);mg=5 if len(set(g))>=20 else 3
    return b,requests,raws,mg,writems,int(keep.sum()),len(keep)

def dense_baseline(body,requests,mg):
    start=perf_counter();ns=body._owner.namespace;reads=tuple(read_report_endpoint(body,ns,r)for r in requests);assert all(r.status=='reported_endpoint_only'for r in reads)
    groups=tuple(sorted({g.group for r in reads for g in r.receipt.groups}));records=_records(reads,groups);model=DenseAtlas(records,mg);cap=pack_numeric_atlas(model);draft=ReportAtlasProof(ns,requests,tuple(r.receipt for r in reads),groups,mg,cap.wire,cap.sha,'');manifest=proof_manifest(draft)
    return dict(model_bytes=model.model_bytes,capsule_bytes=len(cap.wire),proof_manifest_bytes=len(manifest),setup_ms=1000*(perf_counter()-start),**_cost(reads))

def same(p,q):
    return p.status==q.status and np.asarray(p.displacement,dtype='<f8').tobytes()==np.asarray(q.displacement,dtype='<f8').tobytes() and p.actual_groups==q.actual_groups and p.source_pins==q.source_pins and p.endpoint_bindings==q.endpoint_bindings and p.aggregate_status==q.aggregate_status and p.reported_value_disagreement==q.reported_value_disagreement and p.decision_sha==q.decision_sha

def case(root,meta,mode):
    b,req,raw,mg,write_ms,admitted,original=fixture(root,meta,mode);ns=b._owner.namespace;prior=b.dumps();a=build_current_report_atlas(b,ns,req,min_groups=mg);assert a.status=='reported_atlas_only';dense=dense_baseline(b,req,mg);pairs=tuple(combinations((v.context for v in req),2))
    t=perf_counter();restore_numeric_atlas(a.proof.capsule,a.proof.capsule_sha);cold_numeric_ms=1000*(perf_counter()-t)
    batch=project_current_report_relations(b,a.proof,pairs);direct=direct_current_report_relations(b,ns,req,pairs,min_groups=mg);assert batch.status==direct.status=='reported_pair_batch_only';assert len(batch.results)==len(direct.results)
    assert all((a0,b0)==(a1,b1)and same(x,y)for (a0,b0,x),(a1,b1,y)in zip(batch.results,direct.results,strict=True));assert (batch.hkb_calls,batch.raw_source_reads,batch.raw_source_bytes,batch.frame_bytes)==(direct.hkb_calls,direct.raw_source_reads,direct.raw_source_bytes,direct.frame_bytes)
    # Strong single-pair baseline: fixed three distinct explicit pair indices.
    singles=[]
    for i in np.linspace(0,len(pairs)-1,min(3,len(pairs)),dtype=int):
        c,d=pairs[i];r0=next(q for q in req if q.context==c);r1=next(q for q in req if q.context==d);p=project_current_report_relation(b,a.proof,c,d);q=direct_current_report_relation(b,ns,r0,r1,min_groups=mg);assert same(p,q);assert p.raw_source_reads==q.raw_source_reads
        singles.append(dict(pair=(c,d),status=p.status,atlas_ms=p.elapsed_ms,direct_ms=q.elapsed_ms,atlas_calls=p.hkb_calls,direct_calls=q.hkb_calls,raw_reads=p.raw_source_reads,raw_bytes=p.raw_source_bytes,frame_bytes=p.frame_bytes))
    # Cold strict source requalification independent of originating owner instance.
    cold=KnowledgeBody.loads(prior);cb=project_current_report_relations(cold,a.proof,pairs);assert all(same(v[2],w[2])for v,w in zip(batch.results,cb.results,strict=True));assert b.dumps()==prior
    # Controlled same-value source revision. Not a real fact update;
    # determine exact affected pair scope. No atlas write.
    change=json.loads(raw[0]);ctx=change['context'];change['revision']=1;b.write(encode(change),expected_prior=0);rb=project_current_report_relations(b,a.proof,pairs);unaffected=stale=0
    for (c,d,p),(_,_,z)in zip(batch.results,rb.results,strict=True):
        if ctx in (c,d):assert z.status=='stale_endpoint_receipt';stale+=1
        else:assert same(p,z);unaffected+=1
    # Rebuild current explicit proof; same numeric values, new receipts only
    # on affected context; exact target/direct equality remains.
    rebuilt=build_current_report_atlas(b,ns,req,min_groups=mg);assert rebuilt.status=='reported_atlas_only';nb=project_current_report_relations(b,rebuilt.proof,pairs);nd=direct_current_report_relations(b,ns,req,pairs,min_groups=mg)
    assert all(same(v[2],w[2])for v,w in zip(nb.results,nd.results,strict=True))
    for (_,_,p),(_,_,z)in zip(batch.results,nb.results,strict=True):assert np.asarray(p.displacement,dtype='<f8').tobytes()==np.asarray(z.displacement,dtype='<f8').tobytes()
    def metrics(x):return dict(calls=x.hkb_calls,event_checks=x.event_checks,raw_source_reads=x.raw_source_reads,frame_bytes=x.frame_bytes,raw_source_bytes=x.raw_source_bytes,elapsed_ms=x.elapsed_ms)
    return dict(seed=meta['seed'],source=meta['source'],target=meta['target'],mode=mode,observed_records=admitted,original_records=original,contexts=len(req),pairs=len(pairs),candidate_pairs=sum(p.status=='reported_numeric_candidate_only'for _,_,p in batch.results),insufficient_pairs=sum(p.status=='insufficient_shared_actual_groups'for _,_,p in batch.results),reported_disagreement_contexts=sum(r.reported_value_disagreement for r in a.proof.endpoint_receipts),admitted_group_reports=a.admitted_endpoint_reports,unique_actual_groups=a.admitted_groups,excluded_reports=a.excluded_endpoint_groups,
        atlas_setup=dict(model_bytes=a.model_bytes,capsule_bytes=a.capsule_bytes,proof_manifest_bytes=a.proof_manifest_bytes,setup_ms=a.setup_ms,hkb_calls=a.hkb_calls,event_checks=a.event_checks,raw_source_reads=a.raw_source_reads,frame_bytes=a.frame_bytes,raw_source_bytes=a.raw_source_bytes),dense_setup=dense,
        write_fixture_ms=write_ms,cold_numeric_ms=cold_numeric_ms,batch=metrics(batch),direct=metrics(direct),cold=metrics(cb),single=singles,revision_context=ctx,revision_stale_pairs=stale,revision_unaffected_pairs=unaffected,rebuild_same_value_pairs=len(pairs),exact_pairs=len(pairs),cold_exact_pairs=len(pairs),rebuild_exact_pairs=len(pairs),execution_permitted=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());cases=[];seen=set()
    for c in m['cases']:
        # For WISDM choose one fixed alternating source per seed; MHEALTH
        # already one directed pair per seed. No target-dependent selection.
        if c['seed'] in seen:continue
        if 'outer_sha'in m and c['source']!=('phone'if len(seen)%2==0 else'watch'):continue
        seen.add(c['seed'])
        for mode in MODES:cases.append(case(a.shards,c,mode))
        print(c['seed'],c['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version='goa.current-reported-relation-atlas.v1',manifest=m,cases=cases),sort_keys=True,allow_nan=False))
