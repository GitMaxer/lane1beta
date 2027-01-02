"""Optional compact exact source lineage on synthetic and actual metadata.

Compare append-only front-coded source-ID/group dictionaries + immutable
bitsets with raw Python sets. No HKB truth/index changes, no G08/G11 codec use.
Actual HAPT/WISDM metadata only; repeated device/participant groups are not
independent truth votes. Retained encoded bytes, Python allocation deltas and
peak temporary allocation reported separately. Point lookup may be slower;
lineage membership belongs to update/replay qualification, not each read.
"""
from __future__ import annotations
import argparse,gc,hashlib,json,sys,time,tracemalloc
from pathlib import Path
import numpy as np
from .source_lineage import LineageOwner
from .benchmark_hapt import load,HAPT_SHA
from .benchmark_conditional import make_real_batches


def _rows(prefix,n):return (tuple(f'{prefix}:row:{i}' for i in range(n)),tuple(f'{prefix}:source:{i//4}' for i in range(n)))


def synthetic_pages():
    p=29301;world='isotropic-input';pages=[]
    a,b=_rows(f'{world}:{p+1}:fit',1800);c,d=_rows(f'{world}:{p+2}:cal',600);pages.append((a+c,b+d))
    for i in range(3):
        a,b=_rows(f'grow-{p}-{i}-fit',600);c,d=_rows(f'grow-{p}-{i}-cal',600);pages.append((a+c,b+d))
    return pages,dict(scope='GEO05 source-ID/group metadata schema and counts; synthetic intervention identities, no sensor values',source_version='orientation-world-v1')


def hapt_pages(path):
    records,rejects=load(path);fit,pure,mixed,held,groups,_=make_real_batches(records,18701,(24,24,16))
    return [(b.evidence_ids,b.source_groups) for b in (fit,pure,mixed,held)],dict(scope='Actual HAPT paired-event source metadata only; participant-disjoint partitions, paired groups sharing participants are not independent within split.',archive_sha256=HAPT_SHA,source_version=HAPT_SHA,source='https://doi.org/10.24432/C54G7M',participants=[x.tolist() for x in groups],events=len(records),rejected=rejects)


def _sha_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()


def wisdm_pages(descriptor_path,archive_path):
    # Use the exact previously extracted atlas metadata, not raw participant
    # signals or an inferred label. Verify descriptor's referenced archive pin.
    raw=descriptor_path.read_bytes();data=json.loads(raw);archive_sha=_sha_file(archive_path)
    if archive_sha!=data['inner_sha']:raise ValueError('WISDM descriptor archive pin mismatch')
    rows=data['rows'];people=sorted({x['person'] for x in rows});chunks=np.array_split(np.array(people),4);pages=[]
    for chunk in chunks:
        selected=set(int(x) for x in chunk);ids=[];groups=[]
        for row in rows:
            if row['person'] not in selected:continue
            person=row['person'];activity=row['activity'];group=f'WISDM:{archive_sha}:participant:{person}'
            for device in ('phone','watch'):
                start,end=row[f'{device}_times']
                if not isinstance(start,int) or not isinstance(end,int) or end<=start:raise ValueError('invalid actual WISDM time metadata')
                ids.append(f'WISDM:{archive_sha}:participant:{person}:activity:{activity}:device:{device}:from:{start}:to:{end}');groups.append(group)
        pages.append((tuple(ids),tuple(groups)))
    return pages,dict(scope='Actual WISDM descriptor source intervals from atlas extraction metadata, archive hash verified; phone/watch share participant group. No raw sensor values or inferred truth.',archive_sha256=archive_sha,descriptor_sha256=hashlib.sha256(raw).hexdigest(),descriptor_version=data['version'],source_version=archive_sha,source='https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset',participants=len(people),paired_rows=len(rows),groups_per_page=[len(x) for x in chunks])


# Four deliberately distinct consumer trajectories share the same source owner.
# Consumer 0/1 consume every batch, 2 even revisions, 3 odd revisions. All
# begin with the initial page; some have identical handles, so show the cost
# of one and four handles separately (sharing an identical handle is possible).
def consumers(stage):return (0,1,2,3) if stage==0 else ((0,1,2) if stage%2==0 else (0,1,3))


def build_owner(pages,source_version,restart,*,shared=True):
    owner=LineageOwner(source_version,restart=restart);handles=[owner.empty_handle() for _ in range(4)];old=None;times=[]
    for i,(e,g) in enumerate(pages):
        t0=time.perf_counter_ns()
        if shared:
            arms=consumers(i);owner,updated=owner.append_and_consume_many((handles[a] for a in arms),e,g)
            for arm,h in zip(arms,updated):handles[arm]=h
        else:
            owner,handles[0]=owner.append_and_consume(handles[0],e,g)
            for arm in consumers(i)[1:]:handles[arm]=owner.consume(handles[arm],e,g)
        times.append((time.perf_counter_ns()-t0)/1e6)
        if i==0:old=handles[0]
    return owner,tuple(handles),old,times


def build_raw(pages):
    sets=[(set(),set()) for _ in range(4)];times=[]
    for i,(e,g) in enumerate(pages):
        t0=time.perf_counter_ns();eid=set(e);groups=set(g)
        if len(eid)!=len(e):raise ValueError('duplicate evidence ID within batch')
        for arm in consumers(i):
            olde,oldg=sets[arm]
            if olde.intersection(eid) or oldg.intersection(groups):raise ValueError('raw replay')
            olde.update(eid);oldg.update(groups)
        times.append((time.perf_counter_ns()-t0)/1e6)
    return sets,times


def _timing(fn,n=9):
    fn();t=[]
    for _ in range(n):
        start=time.perf_counter_ns();fn();t.append((time.perf_counter_ns()-start)/1e6)
    return float(np.median(t))


def _trace(fn):
    gc.collect();tracemalloc.start();base,_=tracemalloc.get_traced_memory();out=fn();current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    # Input strings preallocated, only allocations made by the builder counted.
    return out,dict(retained_python_alloc_delta_bytes=max(0,current-base),peak_total_python_alloc_delta_bytes=max(0,peak-base),peak_temporary_over_retained_bytes=max(0,peak-current))


def panel(name,pages,meta,restart):
    owner,handles,old,append_ms=build_owner(pages,meta['source_version'],restart);raw,raw_ms=build_raw(pages)
    sequential,seq_handles,seq_old,seq_ms=build_owner(pages,meta['source_version'],restart,shared=False)
    if sequential.digest!=owner.digest or seq_handles!=handles or seq_old!=old:raise AssertionError('shared batch resolve changed owner/handles')
    # All handles exact, including an old prefix after appending new pages.
    exact_e=exact_g=0
    for h,(e,g) in zip(handles,raw):
        x,y=owner.materialize(h)
        if set(x)!=e or set(y)!=g:raise AssertionError('lineage differs from exact raw sets')
        exact_e+=len(e);exact_g+=len(g)
    if set(owner.materialize(old)[0])!=set(pages[0][0]) or set(owner.materialize(old)[1])!=set(pages[0][1]):raise AssertionError('prefix handle changed after append')
    all_e=sorted(raw[0][0]);all_g=sorted(raw[0][1]);rng=np.random.default_rng(53901)
    n=min(1500,len(all_e));positive=[all_e[i] for i in rng.choice(len(all_e),n,replace=False)];negative=[x+'#not-a-real-key' for x in positive];queries=positive+negative;rng.shuffle(queries)
    rawset=raw[0][0]
    def lookup_owner():return [owner.seen_evidence(handles[0],x) for x in queries]
    def lookup_raw():return [x in rawset for x in queries]
    if lookup_owner()!=lookup_raw():raise AssertionError('point membership mismatch')
    tlookup=_timing(lookup_owner,n=5);trawlookup=_timing(lookup_raw,n=5)
    def bulk_owner():return owner._evidence.lookup_many(queries)
    def bulk_raw():return {x for x in queries if x in rawset}
    if set(bulk_owner())!=bulk_raw():raise AssertionError('bulk membership mismatch')
    tbulk=_timing(bulk_owner,n=7);trawbulk=_timing(bulk_raw,n=7)
    gqueries=all_g+['not-group:'+x for x in all_g];rng.shuffle(gqueries)
    raw_groups=raw[0][1]
    def lookup_groups():return [owner.seen_group(handles[0],x) for x in gqueries]
    def raw_lookup_groups():return [x in raw_groups for x in gqueries]
    if lookup_groups()!=raw_lookup_groups():raise AssertionError('source group point lookup mismatch')
    tgroups=_timing(lookup_groups,n=5);trawgroups=_timing(raw_lookup_groups,n=5)
    last_e,last_g=pages[-1]
    def replay_owner():
        try:owner.append_and_consume(handles[0],last_e,last_g)
        except ValueError:return
        raise AssertionError('replay admitted')
    def replay_raw():
        if raw[0][0].intersection(last_e) or raw[0][1].intersection(last_g):return
        raise AssertionError('raw replay admitted')
    def group_replay():
        try:owner.append_and_consume(handles[0],['fresh-id-with-replayed-group'],[last_g[0]])
        except ValueError:return
        raise AssertionError('group replay admitted')
    replay_ms=_timing(replay_owner,n=7);raw_replay_ms=_timing(replay_raw,n=7);group_replay_ms=_timing(group_replay,n=7)
    before=owner.digest;group_replay()
    if owner.digest!=before or owner.evidence_index('fresh-id-with-replayed-group') is not None:raise AssertionError('failed replay changed owner')
    traced_compact,compact_mem=_trace(lambda:build_owner(pages,meta['source_version'],restart));traced_raw,raw_mem=_trace(lambda:build_raw(pages))
    # Both traces keep their returned object alive during the measurement;
    # release after retaining numeric results; input strings are not counted.
    del traced_compact,traced_raw
    owner_bytes=owner.encoded_nbytes;handle_bytes=sum(h.encoded_nbytes for h in handles);distinct_handles={h for h in handles}
    distinct_handle_bytes=sum(h.encoded_nbytes for h in distinct_handles)
    raw_unique_utf8=sum(len(s.encode('utf-8')) for s in all_e+all_g)
    raw_per_arm_utf8=sum(sum(len(s.encode('utf-8')) for s in e)+sum(len(s.encode('utf-8')) for s in g) for e,g in raw)
    raw_shared_string_object_bytes=sum(sys.getsizeof(s) for s in all_e+all_g)
    raw_set_object_bytes=sum(sys.getsizeof(e)+sys.getsizeof(g) for e,g in raw)
    return dict(dataset=name,restart=restart,meta=meta,owner_generations=owner.generation,owner_digest=owner.digest.hex(),old_prefix_digest=old.prefix_digest.hex(),unique_evidence=len(all_e),unique_groups=len(all_g),exact_materialized_evidence_across_handles=exact_e,exact_materialized_groups_across_handles=exact_g,point_membership_exact=len(queries),bulk_membership_exact=len(queries),group_point_membership_exact=len(gqueries),shared_batch_equals_sequential=True,replay_refused=True,group_only_replay_refused=True,old_prefix_exact=True,raw_unique_utf8_bytes=raw_unique_utf8,raw_per_arm_utf8_bytes=raw_per_arm_utf8,raw_shared_string_python_object_bytes=raw_shared_string_object_bytes,raw_four_set_python_object_bytes=raw_set_object_bytes,owner_encoded_bytes=owner_bytes,four_handles_encoded_bytes=handle_bytes,distinct_handles=len(distinct_handles),distinct_handles_encoded_bytes=distinct_handle_bytes,total_compact_four_handles_encoded_bytes=owner_bytes+handle_bytes,total_compact_distinct_handles_encoded_bytes=owner_bytes+distinct_handle_bytes,compact_python_alloc=compact_mem,raw_python_alloc=raw_mem,append_and_four_handle_update_ms=append_ms,sequential_handle_update_ms=seq_ms,shared_update_speedup_vs_sequential=sum(seq_ms)/sum(append_ms),raw_set_update_ms=raw_ms,point_lookup_ms=tlookup,raw_point_lookup_ms=trawlookup,bulk_lookup_ms=tbulk,raw_bulk_lookup_ms=trawbulk,group_point_lookup_ms=tgroups,raw_group_point_lookup_ms=trawgroups,replay_ms=replay_ms,raw_replay_ms=raw_replay_ms,group_only_replay_ms=group_replay_ms)


def run(hapt=None,wisdm_descriptor=None,wisdm_archive=None,restarts=(8,16,32)):
    datasets=[('synthetic',*synthetic_pages())]
    if hapt:datasets.append(('HAPT',*hapt_pages(hapt)))
    if wisdm_descriptor and wisdm_archive:datasets.append(('WISDM',*wisdm_pages(wisdm_descriptor,wisdm_archive)))
    rows=[panel(name,pages,meta,restart) for name,pages,meta in datasets for restart in restarts]
    return dict(scope='Detached exact lineage metadata benchmark. Source owner version/dictionary identity is not source authority; no HKB/native, no G08/G11 codec edits.',memory='Encoded bytes count compressed data, restart tables, cached range, digests, prefix history, bitsets and handle pin fields; Python tracemalloc deltas count new allocations while building, input source strings pre-exist; temporary peak over retained measured separately. Raw sets share pre-existing string objects, logical UTF8 and standalone string object size reported separately.',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path);p.add_argument('--wisdm-descriptor',type=Path);p.add_argument('--wisdm-archive',type=Path);p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO08L_LINEAGE_RESULTS.json'));p.add_argument('--quick',action='store_true');a=p.parse_args()
    r=run(a.hapt,a.wisdm_descriptor,a.wisdm_archive,restarts=(16,) if a.quick else (8,16,32));a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    for x in r['rows']:print(x['dataset'],x['restart'],'raw shared UTF8',x['raw_unique_utf8_bytes'],'compact4',x['total_compact_four_handles_encoded_bytes'],'append total ms',round(sum(x['append_and_four_handle_update_ms']),3),'bulk ms',round(x['bulk_lookup_ms'],3),'point ms',round(x['point_lookup_ms'],3))
