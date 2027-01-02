"""One-context explicit old report refresh vs strong current full rebuild."""
import argparse,json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from itertools import combinations
import numpy as np
from ..hkb.contract import encode
from .benchmark_current_report_relation_atlas import fixture,same,MODES
from .current_report_relation_atlas import build_current_report_atlas,read_report_endpoint,refresh_current_report_endpoint,project_current_report_relations,direct_current_report_relations

def case(root,meta,mode):
    b,req,raw,mg,_,_,_=fixture(root,meta,mode);ns=b._owner.namespace;a=build_current_report_atlas(b,ns,req,min_groups=mg);assert a.status=='reported_atlas_only';change=json.loads(raw[0]);ctx=change['context'];request=next(q for q in req if q.context==ctx);pairs=tuple(combinations((q.context for q in req),2))
    t=perf_counter();old=read_report_endpoint(b,ns,request);oldms=1000*(perf_counter()-t);assert old.status=='reported_endpoint_only'
    old_bytes=len(encode(asdict(old.receipt)))+sum(len(g.encode())+len(v)*8+32 for g,v,_ in old.values)
    before=project_current_report_relations(b,a.proof,pairs)
    # Controlled authored value change inside observed simplex. This is a
    # fixture revision, not new measured production data.
    label=next(iter(change['after']));w=np.asarray(change['after'][label],float);i=int(np.argmax(w));j=int(np.argmin(w));w[i]-=.01;w[j]+=.01;change['after'][label]=list(map(float,w));change['revision']=1;b.write(encode(change),expected_prior=0)
    z=refresh_current_report_endpoint(b,a.proof,ctx,old);assert z.status=='reported_local_numeric_refresh_only';full=build_current_report_atlas(b,ns,req,min_groups=mg);assert full.status=='reported_atlas_only'
    patched=project_current_report_relations(b,z.proof,pairs);rebuilt=project_current_report_relations(b,full.proof,pairs);direct=direct_current_report_relations(b,ns,req,pairs,min_groups=mg)
    assert all(same(v[2],w[2])and same(v[2],q[2])for v,w,q in zip(patched.results,rebuilt.results,direct.results,strict=True))
    unchanged=changed=0
    for (a0,b0,v),(_,_,w)in zip(before.results,patched.results,strict=True):
        if ctx not in (a0,b0):assert same(v,w);unchanged+=1
        if np.asarray(v.displacement,dtype='<f8').tobytes()!=np.asarray(w.displacement,dtype='<f8').tobytes():changed+=1
    return dict(seed=meta['seed'],source=meta['source'],mode=mode,context=ctx,pairs=len(pairs),exact_pairs=len(pairs),unchanged_unrelated_pairs=unchanged,numerically_changed_pairs=changed,old_report_bytes=old_bytes,old_report_ms=oldms,old_report_calls=old.hkb_calls,old_report_raw_reads=old.raw_source_reads,old_report_raw_bytes=old.raw_source_bytes,old_report_frame_bytes=old.frame_bytes,refresh_ms=z.elapsed_ms,refresh_calls=z.hkb_calls,refresh_raw_reads=z.raw_source_reads,refresh_raw_bytes=z.raw_source_bytes,refresh_frame_bytes=z.frame_bytes,changed_groups=z.changed_groups,changed_sum_slots=z.changed_sum_slots,changed_raw_slots=z.changed_raw_slots,rescaled_coordinates=z.rescaled_coordinates,rescaled_sum_slots=z.rescaled_sum_slots,full_ms=full.setup_ms,full_calls=full.hkb_calls,full_raw_reads=full.raw_source_reads,full_raw_bytes=full.raw_source_bytes,full_frame_bytes=full.frame_bytes,execution_permitted=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());rows=[];seen=set()
    for c in m['cases']:
        if c['seed']in seen:continue
        if 'outer_sha'in m and c['source']!=('phone'if len(seen)%2==0 else'watch'):continue
        seen.add(c['seed'])
        for mode in MODES:rows.append(case(a.shards,c,mode))
    print(json.dumps(dict(version='goa.report-local-numeric-refresh.v1',manifest=m,rows=rows),sort_keys=True,allow_nan=False))
