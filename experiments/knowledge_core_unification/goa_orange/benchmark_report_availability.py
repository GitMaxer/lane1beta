"""Actual HKB controlled source availability/group migrations using real descriptors."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from itertools import combinations
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import LABELS,EVENT,encode
from .test_cross_space import packet
from .triangle_transport import encode_source
from .benchmark_wisdm_interspace import weights,moments
from .benchmark_relation_orientation import endpoint_sha
from .benchmark_factorized_relation_atlas import availability
from .benchmark_current_report_relation_atlas import same
from .current_report_relation_atlas import ReportEndpointRequest
from .current_report_availability import (build_available_report_atlas,project_available_report_relations,direct_available_report_relations,migrate_current_report_availability)
from .prepare_chain_shards import file_hash

SCENARIOS=('withdraw','admit','group_migration','withdraw_context')

def fixture(root,meta,scenario):
    path=root/meta['source_file'];assert file_hash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    p=root/meta['fit_target'];assert file_hash(p)==meta['fit_sha']
    with np.load(p,allow_pickle=False)as f:Y=f['y'];assert np.array_equal(f['ids'],s['fit_ids'])
    X=s['fit_x'];g=s['fit_g'];a=s['fit_a'];keep=availability(X,g,a,'random30'if scenario=='admit'else'actual',meta['seed']+700001)
    mu,scale=moments(Y[keep],weights(g[keep]));bary,_=encode_source(Y,mu,scale);labels=tuple(LABELS[:Y.shape[1]//2]);contexts=tuple(sorted(set(map(str,a))));scope=f'availability-{meta["source"]}-{meta["target"]}';namespace=f'avail-{meta["seed"]}-{meta["source"]}-{scenario}'
    b=KnowledgeBody(namespace,('observer','descriptor','other'),{'loc':('observer','object')});raws=[]
    for u,c,y,p in zip(g,a,Y,bary,strict=True):
        u=int(u);c=str(c);source=f'measured:{endpoint_sha(u,c,meta["target"],y)}';raws.append(dict(version=EVENT,origin='external',source=source,revision=0,group=f'actor:{u}',event=f'event:{c}',scope=scope,context=c,time=1,predicate='loc',left='observer',right='descriptor',present=True,before={},after={k:list(map(float,v))for k,v in zip(labels,p,strict=True)},intervals={}))
    if scenario=='admit':
        eligible=[i for i in np.flatnonzero(~keep)if np.any(keep&(g==g[i]))]
        if not eligible:raise ValueError('controlled missing endpoint absent')
        i=int(eligible[0]);chosen=[i];retain=(raws[i]['group'],);ctx=raws[i]['context']
    else:
        i=int(np.flatnonzero(keep)[0]);ctx=raws[i]['context'];chosen=[j for j in np.flatnonzero(keep)if raws[j]['context']==ctx]if scenario=='withdraw_context'else[i];retain=tuple(sorted({raws[j]['group']for j in chosen}))
    for i in np.flatnonzero(keep):b.write(encode(raws[i]))
    requests=tuple(ReportEndpointRequest(c,packet(c,'observer',scope=scope),f'event:{c}','descriptor',labels)for c in contexts);mg=5 if len(set(g))>=20 else 3
    return b,requests,raws,chosen,retain,ctx,mg,int(keep.sum())

def case(root,meta,scenario):
    b,req,raw,ix,retain,context,mg,n=fixture(root,meta,scenario);ns=b._owner.namespace;a=build_available_report_atlas(b,ns,req,min_groups=mg,adaptive=True,retain_groups=retain);assert a.status=='reported_availability_atlas_only';proof=a.proof
    pairs=tuple(combinations((q.context for q in req),2));before=project_available_report_relations(b,proof,pairs);assert before.status=='reported_pair_batch_only'
    if scenario=='admit':b.write(encode(raw[ix[0]]))
    else:
        for i in ix:b.revoke(_receipt(b._active[raw[i]['source']][0]))
        if scenario=='group_migration':
            row=dict(raw[ix[0]]);row['source']='migrated:'+sha256(row['source'].encode()).hexdigest();row['group']='AAA-migrated:'+row['group'];b.write(encode(row))
    current_dump=b.dumps();full=build_available_report_atlas(b,ns,req,min_groups=mg,stable_groups=proof.groups,adaptive=True);assert full.status=='reported_availability_atlas_only';rebuilt=project_available_report_relations(b,full.proof,pairs);direct=direct_available_report_relations(b,ns,req,pairs,min_groups=mg);assert all(same(v[2],w[2])for v,w in zip(rebuilt.results,direct.results,strict=True));rows=[]
    for policy,operands in [('retained_actors',a.retained_operands),('changed_context_only',tuple(v for v in a.retained_operands if v.context==context)),('no_retention',())]:
        z=migrate_current_report_availability(b,proof,context,old_operands=operands,max_context_reads=len(req),adaptive=True)
        status=z.status;exact=unrelated=changed=0;cold=0
        if status=='reported_availability_patch_only':
            patched=project_available_report_relations(b,z.proof,pairs);assert all(same(v[2],w[2])for v,w in zip(patched.results,rebuilt.results,strict=True));exact=len(pairs)
            for (c,d,p),(_,_,q)in zip(before.results,patched.results,strict=True):
                if context not in (c,d):assert same(p,q);unrelated+=1
                if np.asarray(p.displacement,dtype='<f8').tobytes()!=np.asarray(q.displacement,dtype='<f8').tobytes():changed+=1
            if policy=='retained_actors':
                cc=project_available_report_relations(KnowledgeBody.loads(b.dumps()),z.proof,pairs);assert all(same(v[2],w[2])for v,w in zip(patched.results,cc.results,strict=True));cold=len(pairs)
            assert z.proof.groups[:len(proof.groups)]==proof.groups
        # A refused detached patch cannot modify current HKB or original proof.
        assert b.dumps()==current_dump;assert a.proof.capsule_sha==proof.capsule_sha
        rows.append(dict(seed=meta['seed'],source=meta['source'],target=meta['target'],scenario=scenario,policy=policy,status=status,contexts=len(req),initial_records=n,exact_pairs=exact,cold_exact_pairs=cold,unchanged_unrelated_pairs=unrelated,numerically_changed_pairs=changed,initial_storage=proof.storage_kind,new_storage=z.new_storage,storage_candidates=z.storage_candidates,unavailable_storage=z.unavailable_storage,full_storage=full.proof.storage_kind,initial_model_bytes=a.model_bytes,new_model_bytes=z.model_bytes,full_model_bytes=full.model_bytes,initial_capsule_bytes=a.capsule_bytes,new_capsule_bytes=z.capsule_bytes,full_capsule_bytes=full.capsule_bytes,retained_operand_bytes=z.retained_operand_bytes,initial_retention_bytes=a.retained_operand_bytes,retention_acquisition_calls=a.hkb_calls,retention_acquisition_raw_reads=a.raw_source_reads,patch_calls=z.hkb_calls,patch_raw_reads=z.raw_source_reads,patch_raw_bytes=z.raw_source_bytes,patch_frame_bytes=z.frame_bytes,patch_ms=z.elapsed_ms,full_calls=full.hkb_calls,full_raw_reads=full.raw_source_reads,full_raw_bytes=full.raw_source_bytes,full_frame_bytes=full.frame_bytes,full_ms=full.elapsed_ms,acquired_old_contexts=z.acquired_old_contexts,raw_exemplar_operands=z.raw_exemplar_operands,migrating_groups=z.migrating_groups,added_groups=z.added_groups,removed_groups=z.removed_groups,changed_classes=z.changed_classes,changed_pair_slots=z.changed_pair_slots,execution_permitted=False))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());rows=[];seen=set()
    for c in m['cases']:
        if c['seed']in seen:continue
        if 'outer_sha'in m and c['source']!=('phone'if len(seen)%2==0 else'watch'):continue
        seen.add(c['seed'])
        for scenario in SCENARIOS:rows.extend(case(a.shards,c,scenario))
        print(c['seed'],c['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version='goa.report-availability-migration.v1',manifest=m,rows=rows),sort_keys=True,allow_nan=False))
