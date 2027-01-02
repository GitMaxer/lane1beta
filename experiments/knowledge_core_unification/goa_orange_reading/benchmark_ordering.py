"""R06 group-held predicate-order comparison; all policies share one CAL read pass."""
from __future__ import annotations
import argparse,gzip,hashlib,json,statistics,time,tracemalloc
from dataclasses import asdict
from collections import Counter
from pathlib import Path
import numpy as np
from .ordering import OrderedConjunctiveSession
from .conjunction import ReadClause
from .conjunction_fixtures import combination_bank,full_clauses
from .reading import LocalPhaseChart
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore,ROLES


def balanced(rows,key):
    groups=Counter(x['group'] for x in rows)
    return sum(x[key]/groups[x['group']] for x in rows)/len(groups)


def evaluate(bank,cal,cal_groups,held,held_groups,label):
    assert not set(cal_groups)&set(held_groups);pin=bank.fingerprint();s=OrderedConjunctiveSession(bank)
    policy=s.fit_order_policy(cal,cal_groups);stats=asdict(policy.stats);methods=dict(policy.method_orders);rows=[];full_rows=[];peaks={}
    for j,(clauses,group) in enumerate(zip(held,held_groups)):
        t=time.perf_counter_ns();full=full_clauses(s,clauses);exact=s.intersection(*full);full_ms=(time.perf_counter_ns()-t)/1e6
        maps=[{h.source:h for h in r.hits} for r in full]
        full_rows.append(dict(group=group,score_ms=full_ms,score_bytes=sum(r.counts.payload_bytes_read for r in full),
                              digest_bytes=sum(r.counts.source_fingerprint_bytes for r in full),hits=len(exact.sources)))
        names=list(methods);names=names[j%len(names):]+names[:j%len(names)]
        for method in names:
            order=methods[method];t=time.perf_counter_ns()
            if method in ('natural','reverse'):ordered=tuple(clauses[i] for i in order)
            else:ordered=s.ordered_clauses(policy,clauses,method=method,held_group=group)
            overhead=(time.perf_counter_ns()-t)/1e6;t=time.perf_counter_ns();r=s.read_conjunction(ordered);read_ms=(time.perf_counter_ns()-t)/1e6
            assert r.complete and r.confirmed_sources==exact.sources
            for h in r.candidates:
                for pos,v in enumerate(h.evidence):
                    a=maps[order[pos]][h.source];assert (v.fields,v.interactions,v.score,v.zap_weight)==(a.fields,a.interactions,a.score,a.zap_weight)
            t=time.perf_counter_ns();s.qualify_conjunction(r,clauses=ordered);qual_ms=(time.perf_counter_ns()-t)/1e6
            qb=sum(h.evidence[0].page.payload.nbytes for h in r.candidates)
            rows.append(dict(method=method,order=order,group=group,query=j,overhead_ms=overhead,read_ms=read_ms,total_ms=overhead+read_ms,qualification_ms=qual_ms,
                             score_bytes=r.counts.payload_bytes_read,digest_bytes=r.counts.source_fingerprint_bytes,qualification_hash_bytes=qb,
                             total_bytes=r.counts.payload_bytes_read+r.counts.source_fingerprint_bytes+qb,metadata_pages=r.counts.metadata_pages,
                             hits=len(r.confirmed_sources),source_set_sha=hashlib.sha256(json.dumps(r.confirmed_sources,separators=(',',':')).encode()).hexdigest()))
            if j==0 and method in ('natural','greedy-score','exhaustive-score','exhaustive-total'):
                tracemalloc.start();probe=s.read_conjunction(ordered);_,peaks[method]=tracemalloc.get_traced_memory();tracemalloc.stop();del probe
    bymethod={}
    for method,order in methods.items():
        z=[x for x in rows if x['method']==method];cal_cost=policy.estimate(order)
        bymethod[method]=dict(order=order,queries=len(z),exact=len(z),cal_score_bytes=cal_cost.score_bytes,cal_total_bytes=cal_cost.total_bytes,
             held_score_bytes=balanced(z,'score_bytes'),held_total_bytes=balanced(z,'total_bytes'),held_metadata_pages=balanced(z,'metadata_pages'),
             median_read_ms=statistics.median(x['read_ms'] for x in z),median_order_overhead_ms=statistics.median(x['overhead_ms'] for x in z),
             median_total_ms=statistics.median(x['total_ms'] for x in z),mean_total_ms=balanced(z,'total_ms'),median_qualification_ms=statistics.median(x['qualification_ms'] for x in z),
             python_query_peak_example=peaks.get(method))
    base=bymethod['natural'];marg=bymethod['marginal'];fit_total=stats['score_payload_bytes']+stats['source_digest_bytes']+stats['qualification_hash_bytes']
    for z in bymethod.values():
        z['held_score_ratio_vs_natural']=z['held_score_bytes']/max(1.,base['held_score_bytes']);z['held_total_ratio_vs_natural']=z['held_total_bytes']/max(1.,base['held_total_bytes'])
        z['held_total_speed_vs_natural']=base['median_total_ms']/z['median_total_ms']
        db=base['held_total_bytes']-z['held_total_bytes'];dt=base['mean_total_ms']-z['mean_total_ms']
        z['calibration_byte_break_even_queries_vs_natural']=fit_total/db if db>0 else None
        z['calibration_time_break_even_queries_vs_natural']=stats['fit_ms']/dt if dt>0 else None
        di=marg['mean_total_ms']-z['mean_total_ms'];z['common_CAL_incremental_search_break_even_vs_marginal']=stats['order_search_ms']/di if di>0 else None
    assert bank.fingerprint()==pin
    estimates=[dict(order=o,score_bytes=v.score_bytes,source_digest_bytes=v.source_digest_bytes,qualification_hash_bytes=v.qualification_hash_bytes,total_bytes=v.total_bytes,metadata_pages=v.metadata_pages) for o,v in policy.estimates]
    policy_bytes=len(json.dumps(dict(method_orders=methods,estimates=estimates,stats=stats),separators=(',',':')).encode())
    return dict(label=label,pages=len(bank.pages),width=bank.layout.width,page_bytes=bank.page_bytes,calibration=stats,calibration_total_source_bytes=fit_total,
                cal_group_count=len(set(cal_groups)),held_group_count=len(set(held_groups)),held_cases=len(held),policy_aggregate_json_bytes=policy_bytes,
                estimates=estimates,methods=bymethod,full_independent=dict(held_score_bytes=balanced(full_rows,'score_bytes'),median_score_ms=statistics.median(x['score_ms'] for x in full_rows)),rows=rows)


def synthetic(seed,width,groups=6,cases_per_group=4):
    bank,codes,rng=combination_bank(seed,n=8,zones=8,width=width)
    def make(split):
        out=[];ids=[]
        for g in range(groups):
            for k in range(cases_per_group):
                i,j,h=map(int,rng.integers(0,8,size=3));cs=(codes[i,0,0],codes[0,j,0],codes[0,0,h],codes[i,j,h]);roles=(0,1,2,0);thresholds=(.2,.2,.2,.15);cl=[]
                for a,(c,role,t) in enumerate(zip(cs,roles,thresholds)):
                    activation=bank.plan(c,[1.]*bank.zones,[.1*a]*bank.zones,[.5]*4,bank.zones,adaptive=False)
                    cl.append(ReadClause(c,activation,active=(role,),threshold=t))
                out.append(tuple(cl));ids.append(f'{split}-{g}')
        return out,ids
    cal,cg=make('CAL');held,hg=make('HELD');out=evaluate(bank,cal,cg,held,hg,f'synthetic_{seed}_four_clauses')
    out.update(seed=seed,scope='controlled role combinations, two correlated object clauses; synthetic CAL/HELD query groups');return out


def hapt(path,seed):
    from .benchmark_hapt import load,HAPT_SHA
    ob=load(path);rng=np.random.default_rng(seed);users=rng.permutation(sorted(set(r[1] for r in ob)))
    fit_users=set(map(int,users[:12]));cal_users=set(map(int,users[12:19]));held_users=set(map(int,users[19:]))
    fit=[r for r in ob if r[1] in fit_users];cal=[r for r in ob if r[1] in cal_users];held=[r for r in ob if r[1] in held_users]
    mean=np.stack([r[3] for r in fit]).mean(0);sd=np.maximum(np.stack([r[3] for r in fit]).std(0),1e-6)
    lay=Layout();chart=LocalPhaseChart.gaussian(lay,8,seed+7,bandwidth=np.sqrt(8.));base=HarmonicCode(lay,tuple(np.tile([1./np.sqrt(d//2),0.],d//2).astype(np.float32) for d in lay.roles))
    def encode(row):
        c=base
        for i,r in enumerate(ROLES):c=chart.orient(c,((row[3]-mean)/sd)[i],(r,))
        return c
    bank=NativeKnowledgeCore(8,lay,capacity=len(fit),seed=seed)
    for i,r in enumerate(fit):
        c=encode(r);z=i%bank.zones;a=bank.plan(c,[float(k==z) for k in range(bank.zones)],[0.]*bank.zones,[.5]*4,1,adaptive=False)
        assert bank.acquire(r[0],c,a,Event(c.fingerprint,i+1,z,1,1,.95,True))
    def clauses(row):
        c=encode(row);return tuple(ReadClause(c,bank.plan(c,[1.]*bank.zones,[.1*i]*bank.zones,[.5]*4,bank.zones,adaptive=False),active=(i,),threshold=.55) for i in range(3))
    out=evaluate(bank,[clauses(r) for r in cal],[r[1] for r in cal],[clauses(r) for r in held],[r[1] for r in held],f'real_HAPT_{seed}')
    out.update(seed=seed,source_sha=HAPT_SHA,fit_participants=sorted(fit_users),cal_participants=sorted(cal_users),held_participants=sorted(held_users),fit_windows=len(fit),cal_windows=len(cal),held_windows=len(held))
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    panels=[synthetic(s,w) for s,w in ((77601,256),(77603,512),(77607,256))]
    if a.hapt:panels.extend(hapt(a.hapt,s) for s in (76411,77611,77617))
    rows=[dict(panel=p['label'],**r) for p in panels for r in p.pop('rows')]
    raw=gzip.compress(json.dumps(rows,sort_keys=True,separators=(',',':')).encode(),mtime=0);archive=a.output.with_suffix('.rows.json.gz');archive.write_bytes(raw)
    out=dict(scope='detached exact exhaustive role-only predicate ordering; source-current CAL masks, no graph search/new knowledge; HELD never fits. Repeated participants across seeds are not new independent witnesses.',
             panels=panels,row_count=len(rows),rows_archive=archive.name,rows_sha256=hashlib.sha256(raw).hexdigest());data=json.dumps(out,indent=2,sort_keys=True);a.output.write_text(data+'\n');print(data)

if __name__=='__main__':main()
