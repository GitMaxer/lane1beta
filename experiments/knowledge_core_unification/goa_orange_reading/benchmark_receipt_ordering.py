"""R07 incremental fit from already issued complete CAL source receipts."""
from __future__ import annotations
import argparse,gzip,hashlib,json,statistics,time
from dataclasses import asdict
from collections import Counter
from pathlib import Path
import numpy as np
from .ordering import OrderedConjunctiveSession
from .conjunction import ReadClause
from .conjunction_fixtures import combination_bank,full_clauses
from .reading import LocalPhaseChart
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore,ROLES


class CountingBank(NativeKnowledgeCore):
    calls=0
    @property
    def pages(self):
        self.calls+=1
        return super().pages


def balanced(rows,key):
    groups=Counter(x['group'] for x in rows)
    return sum(x[key]/groups[x['group']] for x in rows)/len(groups)


def evaluate(bank,cal,groups,observation_ids,held,held_groups,label):
    assert not set(groups)&set(held_groups) and len(set(observation_ids))==len(observation_ids);pin=bank.fingerprint()
    t=time.perf_counter_ns();old=bank.calls;fresh_session=OrderedConjunctiveSession(bank);fresh=fresh_session.fit_order_policy(cal,groups);fresh_wall=(time.perf_counter_ns()-t)/1e6;fresh_calls=bank.calls-old
    fs=asdict(fresh.stats);assert fresh_calls==fresh.stats.authority_enumerations
    # Historical ordinary complete reads already existed. Their underlying
    # physical/source payload costs are recorded but are NOT incremental fit.
    old=bank.calls;t=time.perf_counter_ns();s=OrderedConjunctiveSession(bank);prior=[];historical_qual=0
    for cs in cal:
        full=full_clauses(s,cs);s.qualify_results(*full);prior.append(full)
        historical_qual+=sum(h.page.payload.nbytes for h in {h.source:h for r in full for h in r.hits}.values())
    historical_ms=(time.perf_counter_ns()-t)/1e6;historical_calls=bank.calls-old
    old=bank.calls;t=time.perf_counter_ns();tokens=[s.pin_CAL_receipts(cs,rs,group=g,observation_id=oid) for cs,rs,g,oid in zip(cal,prior,groups,observation_ids)]
    pin_ms=(time.perf_counter_ns()-t)/1e6;pin_calls=bank.calls-old;assert pin_calls==0
    old=bank.calls;t=time.perf_counter_ns();original=s.read
    def forbidden(*args,**kw):raise AssertionError('reuse attempted new C scoring')
    s.read=forbidden
    try:reuse=s.fit_order_from_receipts(tokens)
    finally:s.read=original
    reuse_wall=(time.perf_counter_ns()-t)/1e6;reuse_calls=bank.calls-old;rs=asdict(reuse.stats)
    assert reuse_calls==1 and rs['authority_enumerations']==1 and rs['new_score_payload_bytes']==rs['new_source_digest_bytes']==0
    assert fresh.method_orders==reuse.method_orders and fresh.estimates==reuse.estimates
    expected=sum(h.page.payload.nbytes for h in {h.source:h for row in prior for r in row for h in r.hits}.values())
    assert expected==rs['qualification_hash_bytes']
    methods=('natural','greedy-total','greedy-score');rows=[]
    for i,(clauses,g) in enumerate(zip(held,held_groups)):
        full=full_clauses(s,clauses);exact=s.intersection(*full);maps=[{h.source:h for h in r.hits} for r in full]
        for method in methods if i%2 else tuple(reversed(methods)):
            t=time.perf_counter_ns();order=reuse.order(method)
            if method=='natural':ordered=clauses
            else:ordered=s.ordered_clauses(reuse,clauses,method=method,held_group=g)
            r=s.read_conjunction(ordered);score_ms=(time.perf_counter_ns()-t)/1e6;t=time.perf_counter_ns();s.qualify_conjunction(r,clauses=ordered);qual_ms=(time.perf_counter_ns()-t)/1e6
            assert r.complete and r.confirmed_sources==exact.sources
            for h in r.candidates:
                for pos,v in enumerate(h.evidence):
                    q=maps[order[pos]][h.source];assert (v.fields,v.interactions,v.score,v.zap_weight)==(q.fields,q.interactions,q.score,q.zap_weight)
            qbytes=sum(h.evidence[0].page.payload.nbytes for h in r.candidates)
            rows.append(dict(method=method,group=g,query=i,order=order,score_ms=score_ms,qualification_ms=qual_ms,end_to_end_ms=score_ms+qual_ms,
                             total_bytes=r.counts.payload_bytes_read+r.counts.source_fingerprint_bytes+qbytes,score_bytes=r.counts.payload_bytes_read,
                             source_set_sha=hashlib.sha256(json.dumps(r.confirmed_sources,separators=(',',':')).encode()).hexdigest()))
    out={};fresh_bytes=fs['new_score_payload_bytes']+fs['new_source_digest_bytes']+fs['qualification_hash_bytes'];reuse_bytes=rs['qualification_hash_bytes']
    for method in methods:
        x=[r for r in rows if r['method']==method];out[method]=dict(order=reuse.order(method),held_total_bytes=balanced(x,'total_bytes'),held_score_bytes=balanced(x,'score_bytes'),
                  mean_end_to_end_ms=balanced(x,'end_to_end_ms'),median_end_to_end_ms=statistics.median(r['end_to_end_ms'] for r in x),exact=len(x))
    base=out['natural']
    for v in out.values():
        save=base['held_total_bytes']-v['held_total_bytes'];dt=base['mean_end_to_end_ms']-v['mean_end_to_end_ms']
        v.update(saved_total_bytes_vs_natural=save,fresh_byte_break_even=fresh_bytes/save if save>0 else None,reuse_byte_break_even=reuse_bytes/save if save>0 else None,
                 fresh_time_break_even=fresh_wall/dt if dt>0 else None,reuse_time_break_even=(pin_ms+reuse_wall)/dt if dt>0 else None)
    assert bank.fingerprint()==pin
    return dict(label=label,pages=len(bank.pages),width=bank.layout.width,cal_cases=len(cal),cal_groups=len(set(groups)),held_cases=len(held),held_groups=len(set(held_groups)),
                fresh_stats=fs,reuse_stats=rs,fresh_wall_ms=fresh_wall,reuse_fit_wall_ms=reuse_wall,pin_ms=pin_ms,pin_authority_calls=pin_calls,
                fresh_authority_calls=fresh_calls,reuse_authority_calls=reuse_calls,fresh_incremental_source_bytes=fresh_bytes,reuse_incremental_source_bytes=reuse_bytes,
                historical_prior_score_bytes=rs['score_payload_bytes'],historical_prior_digest_bytes=rs['source_digest_bytes'],historical_prior_qualification_bytes=historical_qual,
                historical_prior_wall_ms=historical_ms,historical_prior_authority_calls=historical_calls,pinned_tokens=len(tokens),existing_receipt_refs=sum(len(x) for x in prior),
                historical_evidence_records=sum(len(r.hits) for x in prior for r in x),policies_exact=True,methods=out,rows=rows)


def synthetic(seed,width,groups=6,cases_per_group=4):
    bank,codes,rng=combination_bank(seed,n=8,zones=8,width=width,bank_type=CountingBank)
    def make(split):
        out=[];ids=[];oids=[]
        choices=rng.choice(512,groups*cases_per_group,replace=False)
        for t,x in enumerate(choices):
            i=int(x)//64;j=(int(x)//8)%8;h=int(x)%8;cs=(codes[i,0,0],codes[0,j,0],codes[0,0,h],codes[i,j,h]);roles=(0,1,2,0);thresholds=(.2,.2,.2,.15);cl=[]
            for k,(c,role,v) in enumerate(zip(cs,roles,thresholds)):
                a=bank.plan(c,[1.]*bank.zones,[.1*k]*bank.zones,[.5]*4,bank.zones,adaptive=False);cl.append(ReadClause(c,a,active=(role,),threshold=v))
            out.append(tuple(cl));ids.append(f'{split}-{t//cases_per_group}');oids.append(f'{split}-{seed}-{t}')
        return out,ids,oids
    cal,cg,oid=make('CAL');held,hg,_=make('HELD');return evaluate(bank,cal,cg,oid,held,hg,f'synthetic_{seed}')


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
    bank=CountingBank(8,lay,capacity=len(fit),seed=seed)
    for i,r in enumerate(fit):
        c=encode(r);z=i%bank.zones;a=bank.plan(c,[float(k==z) for k in range(bank.zones)],[0.]*bank.zones,[.5]*4,1,adaptive=False)
        assert bank.acquire(r[0],c,a,Event(c.fingerprint,i+1,z,1,1,.95,True))
    def clauses(row):
        c=encode(row);return tuple(ReadClause(c,bank.plan(c,[1.]*bank.zones,[.1*i]*bank.zones,[.5]*4,bank.zones,adaptive=False),active=(i,),threshold=.55) for i in range(3))
    out=evaluate(bank,[clauses(r) for r in cal],[r[1] for r in cal],[r[0] for r in cal],[clauses(r) for r in held],[r[1] for r in held],f'real_HAPT_{seed}')
    out.update(source_sha=HAPT_SHA,fit_participants=sorted(fit_users),cal_participants=sorted(cal_users),held_participants=sorted(held_users),fit_windows=len(fit),cal_windows=len(cal),held_windows=len(held))
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    panels=[synthetic(s,w) for s,w in ((77601,256),(77603,512),(77607,256))]
    if a.hapt:panels.extend(hapt(a.hapt,s) for s in (76411,77611,77617))
    rows=[dict(panel=p['label'],**r) for p in panels for r in p.pop('rows')]
    raw=gzip.compress(json.dumps(rows,sort_keys=True,separators=(',',':')).encode(),mtime=0);archive=a.output.with_suffix('.rows.json.gz');archive.write_bytes(raw)
    out=dict(scope='reuse already issued complete CAL source receipts in same current owner session only; historical reads accounted separately; zero new C scoring, one batch live qualification; no network I/O or native authority',
             panels=panels,row_count=len(rows),rows_archive=archive.name,rows_sha256=hashlib.sha256(raw).hexdigest());data=json.dumps(out,indent=2,sort_keys=True);a.output.write_text(data+'\n');print(data)

if __name__=='__main__':main()
