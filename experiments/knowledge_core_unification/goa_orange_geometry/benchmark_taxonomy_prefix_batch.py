"""Bitwise parity and bounded batch reconstruction timing, real GTDB source."""
from pathlib import Path
import argparse,json,time
import numpy as np
from .benchmark_taxonomy_lineage_geometry import load,split_lineages,sampled_inventory,pair_stats,rank_stats
from .taxonomy_lineage_geometry import LineageGeometry
from .taxonomy_prefix_batch import encode_prefix_batch


def median(fn,repeats=3):
    out=[]
    for _ in range(repeats):
        t=time.perf_counter();fn();out.append(1000*(time.perf_counter()-t))
    return float(np.median(out))


def run(path,results_path):
    d=json.loads(results_path.read_text())
    if d['quick']:raise ValueError('full primary GTDB results required')
    ar=load(path,'ar53')
    if ar.summary!=d['ar53']:raise ValueError('source replay mismatch')
    rows=[]
    for p in d['panels']:
        t=time.perf_counter();seed=p['seed'];depth=p['group_depth'];width=p['width'];ss=split_lineages(ar.lineages,depth,seed);fit,cal,held=[sampled_inventory(x,ar.source_sha,depth,seed+depth*701+j*19) for j,x in enumerate(ss)]
        if (fit.sha,cal.sha,held.sha)!=(p['fit_sha256'],p['cal_sha256'],p['held_sha256']):raise ValueError('inventory replay mismatch')
        unique=sorted({x for a,b in held.pairs for x in (a,b)}|{x for q,cs,j in held.candidates for x in (q,*cs)});rng=np.random.default_rng(seed+depth*2017);permuted=[unique[int(i)] for i in rng.permutation(len(unique))];rr={}
        for family,k in (('geometry','cal_geometry_selected'),('control','cal_control_selected')):
            mode=p[k];a=p['rows'][mode];m=LineageGeometry(mode,a['variant'],width,seed,np.asarray(a['metadata']),fit.sha)
            if m.state_digest!=a['state_sha256']:raise ValueError('chart state replay mismatch')
            sizes=sorted(set((min(16,len(unique)),min(64,len(unique)),min(256,len(unique)),len(unique))));by={}
            for n in sizes:
                batch=tuple(permuted[:n]);direct=m.encode_many(batch);fast=encode_prefix_batch(m,batch)
                if not np.array_equal(direct,fast.codes):raise AssertionError('direct code bits changed')
                dm=median(lambda:m.encode_many(batch));fm=median(lambda:encode_prefix_batch(m,batch));by[str(n)]=dict(code_count=n,exact_scalar_count=n*width,distinct_literal_slices=fast.unique_literal_slices,direct_hash_calls=fast.direct_hash_calls,prepared_hash_calls=fast.actual_hash_calls,direct_ms=dm,batch_ms=fm,speedup=dm/fm if fm else 0.,intermediate_numeric_bytes=fast.intermediate_numeric_bytes,output_numeric_bytes=fast.output_numeric_bytes)
            # Exact original rank and retrieval receipts from prepared bank.
            enc=encode_prefix_batch(m,unique);bank=enc.codes;ind={p:i for i,p in enumerate(unique)};l=bank[[ind[x] for x,y in held.pairs]];r=bank[[ind[y] for x,y in held.pairs]];ps=pair_stats(m.score_distance(l,r),held)
            qa=[];qb=[];ks=[]
            for q,cs,j in held.candidates:qa.extend([ind[q]]*len(cs));qb.extend(ind[x] for x in cs);ks.append(len(cs))
            rs=rank_stats(m.score_distance(bank[qa],bank[qb]),ks,held)
            if ps!=a['held_pair'] or rs!=a['held_retrieval']:raise AssertionError('original source score replay changed')
            rr[family]=dict(mode=mode,state_sha256=m.state_digest,batches=by,full_code_count=len(unique),exact_pair_count=len(held.pairs),exact_candidate_score_count=sum(ks),exact_pair_rank_receipt=True)
        rows.append(dict(seed=seed,group_depth=depth,width=width,fit_sha256=fit.sha,held_sha256=held.sha,rows=rr));print(f'{seed} {depth} {width} {time.perf_counter()-t:.1f}s',flush=True)
    out={}
    for depth,width in sorted({(x['group_depth'],x['width']) for x in rows}):
        pp=[x for x in rows if (x['group_depth'],x['width'])==(depth,width)];a={}
        for family in ('geometry','control'):
            qq=[x['rows'][family] for x in pp];b={}
            for size in ('16','64','256','full'):
                r=[x['batches'][str(x['full_code_count']) if size=='full' else size] for x in qq];b[size]=dict(median_speedup=float(np.median([x['speedup'] for x in r])),mean_direct_ms=float(np.mean([x['direct_ms'] for x in r])),mean_batch_ms=float(np.mean([x['batch_ms'] for x in r])),mean_hash_ratio=float(np.mean([x['direct_hash_calls']/x['prepared_hash_calls'] for x in r])),mean_intermediate_numeric_bytes=float(np.mean([x['intermediate_numeric_bytes'] for x in r])),mean_output_numeric_bytes=float(np.mean([x['output_numeric_bytes'] for x in r])),faster_panels=sum(x['speedup']>1 for x in r))
            a[family]=b
        out[f'{depth}/{width}D']=a
    return dict(scope='Exact ephemeral direct-prefix code generation on verified source inventory; no retained cache, HKB read, native, graph traversal or authority. Numeric intermediate bytes exclude Python/RSS.',ar53=ar.source_sha,panels=rows,summary=out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archaea',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO12_BATCH_RESULTS.json'));a=p.parse_args();d=run(a.archaea,a.results);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
