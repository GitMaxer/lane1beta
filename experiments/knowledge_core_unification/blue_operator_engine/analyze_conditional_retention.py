"""Byte-accounting audit for conditional unbinding vs retaining source.
Uses existing receipts only; optional small detached ndarray lookup timing.
No solver rerun, no new physical observation.
"""
from __future__ import annotations
import argparse,json,lzma,glob
from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
from time import perf_counter_ns
import numpy as np
from .engine import KnowledgeFrame

MODEL_ID_METADATA_LOWER=128 # 3 compact SHA256 and four uint64 words; illustrative
SOURCE_SNAPSHOT_ID_LOWER=32 # compact digest if not already provided by caller
RECORD_REFERENCE_LOWER=8   # logical record/offset, if not already present


def load(path):
    p=Path(path);raw=p.read_bytes();return json.loads(lzma.decompress(raw)),sha256(raw).hexdigest()

def sha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def threshold(model_bytes,record_bytes,shared_source_bytes=0):
    """Strictly cheaper (not equality), positive record count."""
    if record_bytes<=0:return None
    return max(1,(model_bytes-shared_source_bytes)//record_bytes+1)


def account(d,p,q,r,kind):
    total=d['model_payload_bytes'];op=9*(p+q);known=8*q;cert=8*r if kind in ('external_support','unrestricted')else 8*p*r if kind in ('external_subspace','fit_subspace','derived_range')else 0
    model_extra=total-op;solver=model_extra-known-cert
    if solver<0:raise ValueError('incompatible model accounting')
    rec={'p':p,'q':q,'r':r,'m':d['width'],'kind':kind,'forward_sketch_bytes':8*d['width'],'exact_missing_source_bytes':8*p,'already_available_source_view_extra_bytes':0,
         'known_fp64_bytes':known,'certificate_serialized_bytes':cert,'operator_hash_bytes_common':op,'retained_solver_extra_bytes':solver,'retained_model_total_bytes':total,'retained_model_extra_excluding_existing_forward_operator':model_extra,
         'retained_model_extra_with_illustrative_metadata':model_extra+MODEL_ID_METADATA_LOWER,
         'break_even_records_dense_exact_source':threshold(model_extra,8*p),'break_even_dense_with_model_metadata':threshold(model_extra+MODEL_ID_METADATA_LOWER,8*p),
         'best_case_cold_extra_if_known_and_domain_already_available':0,'cold_extra_if_known_not_available_and_certificate_already_available':known,
         'cold_extra_if_known_and_certificate_not_available':known+cert,'cold_stream_total_sketch_known_cert_if_none_otherwise_needed':8*d['width']+known+cert}
    if kind=='external_support':
        rec.update(exact_active_value_bytes_if_support_already_available=8*r,exact_support_plus_values_if_one_snapshot=16*r,
                   break_even_records_exact_supported_values_given_same_support=threshold(model_extra,8*r),
                   break_even_records_exact_supported_values_plus_shared_support=threshold(model_extra,8*r,8*r))
    if kind in ('external_subspace','fit_subspace','derived_range'):
        rec['conditional_coefficients_retention_bytes']=8*r
        rec['coefficient_retention_caveat']='only if coefficients are original authoritative representation; arbitrary raw x not bitwise reconstructible from fitted projection'
    if kind=='unknown_support':
        # Stored x may be sparse at its original source. Support was unknown
        # to recovery, but an honest producer can preserve the original exact
        # support and values rather than later infer them from its sketch.
        index_bytes=max(1,((p-1).bit_length()+7)//8)
        sparse_compact=min((index_bytes+8)*r, (p+7)//8+8*r)
        rec.update(exact_sparse_snapshot_int64_bytes=16*r,exact_sparse_snapshot_compact_bytes=sparse_compact,
                   sparse_snapshot_metadata='cardinality/layout assumed supplied by record schema; add if not already present',
                   break_even_exact_sparse_snapshot=threshold(model_extra,sparse_compact))
    return rec


def source_microbench(archive):
    d,_=load(archive);f=KnowledgeFrame(d['owners'][0]['sequences'][0]['frame_h']);field=f.h[:24];assert not field.flags.writeable and np.shares_memory(f.h,field)
    key=f.identity;cache={key:field};payload=field.tobytes();fn={'own_immutable_view':lambda:f.h[:24], 'known_snapshot_key_lookup':lambda:cache[key],
        'missing_field_snapshot_byte_view':lambda:np.frombuffer(payload,dtype='<f8'), 'create_independent_exact_snapshot':lambda:np.frombuffer(field.tobytes(),dtype='<f8'), 'compute_frame_identity_fresh':lambda:f.identity}
    times={}
    for name,get in fn.items():
        a=get();runs=[]
        for _ in range(7):
            t=perf_counter_ns()
            for i in range(20000):v=get()
            runs.append((perf_counter_ns()-t)/20000/1000)
        times[name]={'median_us':float(np.median(runs)),'runs_us_per_call':runs}
        if isinstance(a,np.ndarray):assert a.tobytes()==field.tobytes()
    return {'scope':'small detached same archived C immutable source; Python call+NumPy/dict overhead, not instrumented native timing','source_identity':key,'field_bytes':field.nbytes,'view_shares_memory':True,'view_readonly':True,'times':times}


def analyze(folder):
    inputs={};scale,inputs['scale']=load(folder/'conditional_unbinding_evidence_scale.json.xz');actual,inputs['actual_c']=load(folder/'conditional_unbinding_evidence_actual_c.json.xz');binary,inputs['actual_binary']=load(folder/'conditional_unbinding_evidence_actual_binary.json.xz')
    scale_rows=[]
    for s in scale['records']:
        for c in s['conditions']:
            if c['structured']['status']!='qualified':continue
            diag=c['structured']['diagnostics'];kind=diag['domain'];a=account(diag,128,64,c['rank'],kind);N=len(c['reads']);a.update(seed=s['seed'],family=c['family'],observations=N,all_recovered=all(r['structured']['status']=='conditional_recovered'for r in c['reads']),
               direct_dense_retention_this_stream=N*8*128,model_extra_this_stream=a['retained_model_extra_excluding_existing_forward_operator'],direct_supported_retention_this_stream=(N*8*c['rank'] if kind=='external_support'else None),
               model_beats_dense_numeric=a['retained_model_extra_excluding_existing_forward_operator']<N*8*128,
               model_beats_support_values_numeric=(a['retained_model_extra_excluding_existing_forward_operator']<N*8*c['rank'] if kind=='external_support'else None),
               error_exact_source=0.,recovered_error_mean=float(np.mean([r['structured']['error_abs']for r in c['reads']if r['structured']['status']=='conditional_recovered'])))
            scale_rows.append(a)
    syn_rows=[]
    for p in sorted(folder.glob('conditional_unbinding_evidence_139*.json.xz')):
        j,h=load(p);inputs[p.name]=h
        for c in j['conditions']:
            if c['family']=='unknown_sparse':
                fit=c['structured'];kind='unknown_support';r=c['max_support'];readkey='unknown_sparse'
            else:
                fit=c['fit']['prepare']['structured'];kind=fit['diagnostics']['domain'];r=c['rank'];readkey='structured'
            if fit['status']!='qualified':continue
            d=dict(fit['diagnostics']);d['width']=c['m'];a=account(d,c['p'],c['q'],r,kind);N=len(c['rows'])
            rr=[x[readkey]if readkey=='unknown_sparse'else x['results'][readkey]for x in c['rows']];nqualified=sum(x['status']=='conditional_recovered'for x in rr)
            # Three actual hidden x per prepared model, each observed at 3
            # noise fractions. Source snapshot cache can preserve each x once.
            unique=len({sha(np.asarray(x['x'],dtype=np.float64))for x in c['rows']})
            a.update(seed=j['seed'],family=c['family'],observations=N,unique_source_snapshots=unique,qualified_reads=nqualified,
                     direct_dense_retention_per_record=N*8*c['p'],direct_dense_retention_dedup=unique*8*c['p'],
                     model_beats_per_record_dense=a['retained_model_extra_excluding_existing_forward_operator']<N*8*c['p'],model_beats_dedup_dense=a['retained_model_extra_excluding_existing_forward_operator']<unique*8*c['p'])
            if kind=='external_support':
                a['exact_supported_values_per_record_stream']=N*8*r;a['exact_supported_values_dedup_stream']=unique*8*r
                a['model_beats_supported_values_per_record']=a['retained_model_extra_excluding_existing_forward_operator']<N*8*r
                a['model_beats_supported_values_dedup']=a['retained_model_extra_excluding_existing_forward_operator']<unique*8*r
            if kind=='unknown_support':
                a['exact_sparse_snapshot_per_record_stream']=N*a['exact_sparse_snapshot_compact_bytes'];a['exact_sparse_snapshot_dedup_stream']=unique*a['exact_sparse_snapshot_compact_bytes']
                a['model_beats_sparse_snapshot_per_record']=a['retained_model_extra_excluding_existing_forward_operator']<a['exact_sparse_snapshot_per_record_stream']
                a['model_beats_sparse_snapshot_dedup']=a['retained_model_extra_excluding_existing_forward_operator']<a['exact_sparse_snapshot_dedup_stream']
            syn_rows.append(a)
    # Genuine C coverage, unique known factors and source snapshots, by exact
    # content and fixed width/map/certificate, never by approximate hash.
    raw=[(r,c)for r in actual['records']for c in r['conditions']if c['domain']=='raw_unrestricted'];qual=[(r,c)for r,c in raw if c['results']['structured']['status']=='conditional_recovered'];groups=defaultdict(list)
    for r,c in qual:
        d=c['fit']['prepare']['structured']['diagnostics'];key=(c['width'],c['hash_seed'],d['known_sha256'],d['certificate_sha256']);groups[key].append((r,c))
    cg=[]
    for key,rs in groups.items():
        d=rs[0][1]['fit']['prepare']['structured']['diagnostics'];a=account(d,24,24,24,'unrestricted');N=len(rs);U=len({sha(np.asarray(r['x'],dtype=np.float64))for r,_ in rs});a.update(group_key=key,observations=N,unique_source_values=U,direct_per_record_bytes=N*192,direct_group_dedup_bytes=U*192,recovered_max_error=max(c['results']['structured']['error_abs']for _,c in rs));cg.append(a)
    unique_x=len({sha(np.asarray(r['x'],dtype=np.float64))for r,c in qual});unique_y=len({sha(np.asarray(r['known'],dtype=np.float64))for r,c in qual});
    c_summary={'all_raw_width_hash_conditions':len(raw),'qualified_raw_conditions':len(qual),'unique_qualified_source_frames':len({r['frame_identity']for r,c in qual}),
        'unique_raw_x_values':unique_x,'unique_known_y_values':unique_y,'shared_prepared_model_groups':len(cg),'groups':cg,
        'per_record_dense_source_bytes':len(qual)*192,'dedup_dense_source_bytes':unique_x*192,'dedup_known_y_if_cold_missing_bytes':unique_y*192,
        'dedup_known_y_plus_unrestricted_implicit_certificate_if_cold':unique_y*192,
        'prepared_recovery_extra_numeric_bytes_all_groups':sum(x['retained_model_extra_excluding_existing_forward_operator']for x in cg),
        'prepared_recovery_extra_plus_model_metadata_all_groups':sum(x['retained_model_extra_with_illustrative_metadata']for x in cg),
        'independently_required_sketch_stream_bytes':sum(x['forward_sketch_bytes']*x['observations']for x in cg),
        'source_available_extra_numeric_bytes':0,'source_exact_retention_error':0.,'projected_not_raw_source':True}
    b_rows=[]
    for r in binary['records']:
        rr=r['oracle_support'].get('results',{}).get('structured',{});n=r['left_active']
        if rr.get('status')!='conditional_recovered':continue
        d=r['oracle_support']['fit']['prepare']['structured']['diagnostics'];a=account(d,128,128,n,'external_support')
        a.update(seed=r['seed'],record=r['record'],binary_active=n,known_active=r['right_active'],binary_exact_dense_fp64_bytes=1024,binary_exact_bitpack_bytes=16,
                 binary_exact_support_compact_indices_bytes=n,oracle_support_itself_is_exact_binary_source=True,known_binary_bitpack_bytes=16,
                 oracle_support_actual_serialized_bytes=8*n,oracle_recovered_error=rr['error_abs'])
        b_rows.append(a)
    b_summary={'records':len(binary['records']),'known_nonzero_records':sum(r['right_active']>0 for r in binary['records']),
        'unrestricted_qualified':sum(r['unrestricted']['results']['structured']['status']=='conditional_recovered'for r in binary['records']),
        'unknown_support_k4_qualified':sum(r['unknown_k4']['result']['status']=='conditional_recovered'for r in binary['records']),
        'oracle_qualified':len(b_rows),'oracle_accounts':b_rows,'total_oracle_recovery_extra_prepared_model_bytes':sum(r['retained_model_extra_excluding_existing_forward_operator']for r in b_rows),
        'retain_exact_bitpack_all80_bytes':16*len(binary['records']),'retain_exact_bitpack_oracle5_bytes':16*len(b_rows),
        'all80_forward_sketch_stream_bytes':len(binary['records'])*512*8,'retained_bitpack_exact_error':0.}
    return {'scope':'analytical byte accounting on existing immutable receipts; no new native ticks/solver reruns',
        'inputs_sha256':inputs,'metadata_illustrations':{'model_id_lower_bytes':MODEL_ID_METADATA_LOWER,'source_snapshot_digest_bytes_if_not_already_available':SOURCE_SNAPSHOT_ID_LOWER,'record_reference_bytes_if_needed':RECORD_REFERENCE_LOWER,'note':'not measured Python RSS; shared record metadata can cancel; generation and authority pins still required'},
        'scale':scale_rows,'synthetic':syn_rows,'actual_c':c_summary,'actual_binary':b_summary,'direct_source_microbench':source_microbench(folder/'query_session_evidence.json.xz')}


def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();d=analyze(a.folder);a.output.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n')
if __name__=='__main__':main()
