"""Actual authored HKB batches with pinned real WISDM/MHEALTH descriptors."""
import argparse,json
from pathlib import Path
from itertools import combinations
from hashlib import sha256
from time import perf_counter
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import encode
from .benchmark_report_availability import fixture
from .benchmark_current_report_relation_atlas import same
from .current_report_relation_atlas import read_report_endpoint,_records
from .current_report_availability import build_available_report_atlas,project_available_report_relations,direct_available_report_relations,migrate_current_report_availability
from .current_report_batch_migration import migrate_current_report_batch

def case(root,meta,scenario):
    b,req,raw,ix,_,_,mg,n=fixture(root,meta,'admit'if scenario=='admission'else'withdraw')
    ns=b._owner.namespace;by={x.context:x for x in req};active={r['source']for r in raw if r['source']in b._active};groups=sorted({r['group']for r in raw})
    bygroup={g:{r['context']:r for r in raw if r['group']==g and r['source']in active}for g in groups}
    g=next(g for g in groups if len(bygroup[g])>=3)
    c0,c1,c2=sorted(bygroup[g])[:3];t=next(t for t in groups if t!=g and c1 in bygroup[t]);row0=bygroup[g][c0];row1=bygroup[g][c1];row2=bygroup[g][c2]
    changes=[];newg='AAA-batch:'+g
    if scenario=='overlap':
        changes=[('withdraw',row0),('relabel',row0),('revise',row1),('revise',bygroup[t][c1]),('withdraw',row2)]
    elif scenario=='admission':
        missing=[r for r in raw if r['source']not in active and r['group']==g and r['context']not in (c0,c1)]
        if not missing:
            g=next(g for g in groups if len(bygroup[g])>=2 and any(r['source']not in active and r['group']==g for r in raw))
            c0,c1=sorted(bygroup[g])[:2];row0,row1=bygroup[g][c0],bygroup[g][c1];missing=[r for r in raw if r['source']not in active and r['group']==g]
        changes=[('withdraw',row0),('revise',row1),('admit',missing[0])]
    else:changes=[('withdraw',row0),('conflict',row1),('revise',bygroup[t][c1]),('withdraw',row2)]
    cset=tuple(sorted({r['context']for op,r in changes}));retain=tuple(sorted({r['group']for op,r in changes}))
    a=build_available_report_atlas(b,ns,req,min_groups=mg,adaptive=True,retain_groups=retain)
    assert a.status=='reported_availability_atlas_only'
    pairs=tuple(combinations((q.context for q in req),2));prior=project_available_report_relations(b,a.proof,pairs)
    for op,r in changes:
        x=dict(r)
        if op=='withdraw':b.revoke(_receipt(b._active[r['source']][0]))
        elif op=='relabel':x['source']='relabel:'+sha256(r['source'].encode()).hexdigest();x['group']=newg;b.write(encode(x))
        elif op=='admit':b.write(encode(x))
        elif op=='revise':
            # Controlled numerical correction to authored real-derived fixture;
            # not a new measured source observation.
            x['revision']=1;x['after']={k:[.95*y+.05/3 for y in v]for k,v in x['after'].items()};b.write(encode(x),expected_prior=0)
        else:
            x['source']='conflict:'+sha256(r['source'].encode()).hexdigest()
            x['after']={k:[.1,.2,.7]for k in r['after']};b.write(encode(x))
    snapshot=b.dumps();old=a.retained_operands;rows=[]
    full=build_available_report_atlas(b,ns,req,min_groups=mg,stable_groups=a.proof.groups,adaptive=True)
    direct=direct_available_report_relations(b,ns,req,pairs,min_groups=mg)
    rebuilt=project_available_report_relations(b,full.proof,pairs);assert all(same(v[2],w[2])for v,w in zip(rebuilt.results,direct.results,strict=True))
    for label,operands in [('retained_actors',old),('changed_only',tuple(v for v in old if v.context in cset)),('none',())]:
        z=migrate_current_report_batch(b,a.proof,cset,old_operands=operands,max_context_reads=len(req))
        exact=unchanged=cold=0
        if z.proof:
            assert scenario!='conflict'
            out=project_available_report_relations(b,z.proof,pairs);assert all(same(v[2],w[2])for v,w in zip(out.results,direct.results,strict=True));exact=len(pairs)
            for x,y in zip(prior.results,out.results,strict=True):
                if not set(x[:2])&set(cset):assert same(x[2],y[2]);unchanged+=1
            q=project_available_report_relations(KnowledgeBody.loads(b.dumps()),z.proof,pairs);assert all(same(v[2],w[2])for v,w in zip(out.results,q.results,strict=True));cold=len(pairs)
        else:assert label!='retained_actors'or scenario=='conflict'
        assert b.dumps()==snapshot
        rows.append(dict(scenario=scenario,policy=label,status=z.status,patch_calls=z.hkb_calls,patch_raw=z.raw_source_reads,patch_raw_bytes=z.raw_source_bytes,patch_ms=z.elapsed_ms,retained_bytes=z.retained_operand_bytes,model_bytes=z.model_bytes,exact=exact,unrelated=unchanged,cold=cold))
    # Sequential control on the already-final current body. It may read
    # successfully updated contexts to retain exact current actor operands for
    # the next patch. Show raw patch cost and separately charged retention read.
    si=a.proof;storage={(v.actor,v.context):v for v in old};calls=rawreads=rawbytes=extra=extra_raw=extra_bytes=0;ms=0;status='reported_sequential_patch_only';st=perf_counter()
    for c in cset:
        z=migrate_current_report_availability(b,si,c,old_operands=tuple(storage.values()),max_context_reads=len(req),adaptive=True)
        calls+=z.hkb_calls;rawreads+=z.raw_source_reads;rawbytes+=z.raw_source_bytes;ms+=z.elapsed_ms
        if not z.proof:status=z.status;break
        si=z.proof
        rr=read_report_endpoint(b,ns,by[c],allow_unavailable=True);extra+=rr.hkb_calls;extra_raw+=rr.raw_source_reads;extra_bytes+=rr.raw_source_bytes
        storage={k:v for k,v in storage.items()if k[1]!=c}
        for v in _records((rr,),si.groups):
            if si.groups[v.actor]in (*retain,newg):storage[v.actor,v.context]=v
    seq_total_ms=(perf_counter()-st)*1000
    exact=0
    if status=='reported_sequential_patch_only':
        out=project_available_report_relations(b,si,pairs)
        assert all(same(v[2],w[2])for v,w in zip(out.results,direct.results,strict=True));exact=len(pairs)
    assert b.dumps()==snapshot
    for row in rows:
        row.update(seed=meta['seed'],source=meta['source'],target=meta['target'],contexts=len(req),changed_contexts=len(cset),initial_records=n,
            full_calls=full.hkb_calls,full_raw=full.raw_source_reads,full_raw_bytes=full.raw_source_bytes,full_ms=full.elapsed_ms,full_model_bytes=full.model_bytes,
            sequential_status=status,sequential_calls=calls,sequential_raw=rawreads,sequential_raw_bytes=rawbytes,sequential_extra_retention_calls=extra,sequential_extra_retention_raw=extra_raw,sequential_extra_retention_bytes=extra_bytes,sequential_patch_ms=ms,sequential_total_ms=seq_total_ms,sequential_exact=exact,execution_permitted=False)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());rows=[];seen=set()
    for c in m['cases']:
        if c['seed']in seen:continue
        if 'outer_sha'in m and c['source']!=('phone'if len(seen)%2==0 else'watch'):continue
        seen.add(c['seed'])
        for scenario in ('overlap','admission','conflict'):rows.extend(case(a.shards,c,scenario))
        print(c['seed'],c['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version='goa.report-batch-migration.v1',manifest=m,rows=rows),sort_keys=True,allow_nan=False))
