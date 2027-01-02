"""R05 same-budget independent full intersection vs exact restricted readings."""
from __future__ import annotations
import argparse,gzip,hashlib,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from .conjunction import ConjunctiveSession,ReadClause
from .conjunction_fixtures import combination_bank,full_clauses
from .reading import LocalPhaseChart,_activation_pin
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore,ROLES


class CountingBank(NativeKnowledgeCore):
    calls=0
    @property
    def pages(self):
        self.calls+=1
        return super().pages


def measure(bank,clauses,index=0):
    full=None;exact=None;r=None;out={}
    for mode in ('full','restricted') if index%2 else ('restricted','full'):
        start=time.perf_counter_ns();before=bank.calls;s=ConjunctiveSession(bank)
        if mode=='full':
            full=full_clauses(s,clauses);exact=s.intersection(*full)
        else:r=s.read_conjunction(clauses)
        score_ms=(time.perf_counter_ns()-start)/1e6;calls=bank.calls-before
        t=time.perf_counter_ns();old=bank.calls
        if mode=='full':
            assert all(x.activation_pin==_activation_pin(c.activation) for x,c in zip(full,clauses));s.qualify_results(*full)
        else:s.qualify_conjunction(r,clauses=clauses)
        qualify_ms=(time.perf_counter_ns()-t)/1e6;qc=bank.calls-old
        if mode=='full':
            seen={h.source:h for x in full for h in x.hits};qual_bytes=sum(h.page.payload.nbytes for h in seen.values())
            values={k:sum(getattr(x.counts,k) for x in full) for k in ('metadata_pages','eligible_pages','roles_read','interaction_blocks_read','payload_bytes_read','query_interactions','source_fingerprint_bytes')}
            receipts=sum(len(x.hits) for x in full);counts=[len(x.hits) for x in full]
        else:
            qual_bytes=sum(h.evidence[0].page.payload.nbytes for h in r.candidates)
            values={k:getattr(r.counts,k) for k in ('metadata_pages','eligible_pages','roles_read','interaction_blocks_read','payload_bytes_read','query_interactions','source_fingerprint_bytes')}
            receipts=len(r.initial_receipt.hits)+sum(len(h.evidence)-1 for h in r.candidates);counts=[p.candidates_out for p in r.progress]
        assert calls==1 and qc==1
        out[mode]=dict(score_ms=score_ms,qualification_ms=qualify_ms,authority_score_calls=calls,authority_qualification_calls=qc,
                       qualification_source_hash_bytes=qual_bytes,retained_evidence_records=receipts,candidate_counts=counts,**values)
    # Full result comes from a distinct session; compare by source and exact
    # evidence fields without pretending it was issued by the restricted one.
    assert tuple(r.confirmed_sources)==exact.sources and r.complete==exact.complete
    maps=[{h.source:h for h in x.hits} for x in full]
    for h in r.candidates:
        for i,v in enumerate(h.evidence):
            a=maps[i][h.source];assert (v.fields,v.interactions,v.score,v.zap_weight)==(a.fields,a.interactions,a.score,a.zap_weight)
    assert out['restricted']['payload_bytes_read']<=out['full']['payload_bytes_read']
    if index==0:
        for mode in ('full','restricted'):
            tracemalloc.start();probe=ConjunctiveSession(bank)
            if mode=='full':f=full_clauses(probe,clauses);z=probe.intersection(*f)
            else:z=probe.read_conjunction(clauses)
            _,peak=tracemalloc.get_traced_memory();tracemalloc.stop();out[mode]['python_peak_bytes_example']=peak
    source_set_sha=hashlib.sha256(json.dumps(r.confirmed_sources,separators=(',',':')).encode()).hexdigest()
    return dict(arms=out,intersection_size=len(r.confirmed_sources),source_set_sha=source_set_sha,complete=r.complete,empty_certificate=r.empty_certificate)


def summarize(rows):
    def ratio(a,b,k):return statistics.median(x['arms'][a][k]/max(x['arms'][b][k],1e-12) for x in rows)
    return dict(queries=len(rows),exact=len(rows),empty_certificates=sum(x['empty_certificate'] for x in rows),total_hits=sum(x['intersection_size'] for x in rows),
                payload_fraction=ratio('restricted','full','payload_bytes_read'),metadata_fraction=ratio('restricted','full','metadata_pages'),
                score_speed=ratio('full','restricted','score_ms'),qualification_speed=ratio('full','restricted','qualification_ms'),
                receipt_hash_fraction=ratio('restricted','full','source_fingerprint_bytes'),qualification_hash_fraction=ratio('restricted','full','qualification_source_hash_bytes'),
                retained_evidence_fraction=ratio('restricted','full','retained_evidence_records'),
                median_full_ms=statistics.median(x['arms']['full']['score_ms'] for x in rows),median_restricted_ms=statistics.median(x['arms']['restricted']['score_ms'] for x in rows),
                python_peak_examples={m:[x['arms'][m]['python_peak_bytes_example'] for x in rows if 'python_peak_bytes_example' in x['arms'][m]] for m in ('full','restricted')})


def synthetic(seed,width,queries):
    bank,codes,rng=combination_bank(seed,n=8,zones=8,width=width,bank_type=CountingBank);pin=bank.fingerprint();rows=[]
    def act(c,idx,e=None,budget=None):
        return bank.plan(c,np.ones(bank.zones) if e is None else e,[.1*idx]*bank.zones,[.5]*4,bank.zones if budget is None else budget,adaptive=False)
    for j in range(queries):
        i,k,h=map(int,rng.integers(0,8,size=3));cs=(codes[i,0,0],codes[0,k,0],codes[0,0,h]);pairs=(codes[i,k,0],codes[0,0,h],codes[0,k,h])
        u=HarmonicCode.from_fields(bank.layout,[rng.normal(size=d) for d in bank.layout.roles])
        for regime in ('selective','mixed-pair','broad','return-all','empty-first','disjoint-zap'):
            if regime=='mixed-pair':clauses=tuple(ReadClause(c,act(c,a),active=mask,threshold=.8) for a,(c,mask) in enumerate(zip(pairs,((0,1),(2,),(1,2)))))
            elif regime=='empty-first':clauses=(ReadClause(u,act(u,0),active=(0,),threshold=1.),ReadClause(cs[1],act(cs[1],1),active=(1,),threshold=-1),ReadClause(cs[2],act(cs[2],2),active=(2,),threshold=-1))
            elif regime=='disjoint-zap':
                a=act(cs[0],0,[1.,0.,0.,0.,0.,0.,0.,0.],1);d=act(cs[1],1,[0.,1.,0.,0.,0.,0.,0.,0.],1)
                clauses=(ReadClause(cs[0],a,active=(0,),threshold=-1),ReadClause(cs[1],d,active=(1,),threshold=-1),ReadClause(cs[2],act(cs[2],2),active=(2,),threshold=-1))
            else:
                t=.8 if regime=='selective' else .05 if regime=='broad' else -1.
                clauses=tuple(ReadClause(c,act(c,a),active=(a,),threshold=t) for a,c in enumerate(cs))
            r=measure(bank,clauses,j);r.update(seed=seed,width=width,regime=regime,query=j);rows.append(r)
            if regime=='selective':assert r['intersection_size']==1
            if regime=='return-all':assert r['intersection_size']==512
            if regime in ('empty-first','disjoint-zap'):assert not r['intersection_size']
    assert bank.fingerprint()==pin
    return rows


def hapt(path,seed=76411):
    from .benchmark_hapt import load,HAPT_SHA
    ob=load(path);rng=np.random.default_rng(seed);users=rng.permutation(sorted(set(r[1] for r in ob)))
    fit_users=set(map(int,users[:12]));cal_users=set(map(int,users[12:19]));held_users=set(map(int,users[19:]))
    fit=[r for r in ob if r[1] in fit_users];cal=[r for r in ob if r[1] in cal_users];held=[r for r in ob if r[1] in held_users]
    mean=np.stack([r[3] for r in fit]).mean(0);sd=np.maximum(np.stack([r[3] for r in fit]).std(0),1e-6)
    lay=Layout();chart=LocalPhaseChart.gaussian(lay,8,seed+7,bandwidth=np.sqrt(8.))
    base=HarmonicCode(lay,tuple(np.tile([1./np.sqrt(d//2),0.],d//2).astype(np.float32) for d in lay.roles))
    def encode(row):
        c=base
        for i,r in enumerate(ROLES):c=chart.orient(c,((row[3]-mean)/sd)[i],(r,))
        return c
    bank=CountingBank(8,lay,capacity=len(fit),seed=seed)
    for i,r in enumerate(fit):
        c=encode(r);z=i%bank.zones;a=bank.plan(c,[float(k==z) for k in range(bank.zones)],[0.]*bank.zones,[.5]*4,1,adaptive=False)
        assert bank.acquire(r[0],c,a,Event(c.fingerprint,i+1,z,1,1,.95,True))
    pin=bank.fingerprint()
    def clauses(c):return tuple(ReadClause(c,bank.plan(c,[1.]*bank.zones,[.1*i]*bank.zones,[.5]*4,bank.zones,adaptive=False),active=(i,),threshold=.55) for i in range(3))
    # Order is selected solely from observed CAL candidate counts; no labels,
    # no held tuning, no changes to any clause's ZAP or C geometry.
    s=ConjunctiveSession(bank);cal_counts=[[] for _ in range(3)]
    for r in cal:
        x=full_clauses(s,clauses(encode(r)))
        for i,v in enumerate(x):cal_counts[i].append(len(v.hits))
    med=[statistics.median(x) for x in cal_counts];order=tuple(sorted(range(3),key=lambda i:(med[i],i)));rows=[]
    orders=[('hapt-CAL-order',order),('hapt-reverse',tuple(reversed(order)))]
    if order!=(0,1,2):orders.append(('hapt-fixed',(0,1,2)))
    for j,r in enumerate(held):
        orig=clauses(encode(r));measured=[]
        for label,seq in orders:
            v=measure(bank,tuple(orig[i] for i in seq),j);v.update(regime=label,query=j);measured.append(v)
        assert len({x['source_set_sha'] for x in measured})==1;rows.extend(measured)
    assert bank.fingerprint()==pin
    return dict(source_sha=HAPT_SHA,fit_participants=sorted(fit_users),cal_participants=sorted(cal_users),held_participants=sorted(held_users),
                fit_pages=len(fit),cal_windows=len(cal),held_windows=len(held),cal_role_median_counts=med,cal_order=order,rows=rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--queries',type=int,default=16);p.add_argument('--hapt',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=[r for s,w in ((76501,256),(76507,512),(76509,256)) for r in synthetic(s,w,a.queries)]
    q=dict(scope='detached geometric source intersection; same pages/clauses/thresholds/activation, no new facts or physical delivery. Instrumented one setup and one final qualification census per arm.')
    if a.hapt:
        h=hapt(a.hapt);rows.extend(h.pop('rows'));q['hapt']=h
    q['summary']={k:summarize([r for r in rows if r['regime']==k]) for k in sorted({r['regime'] for r in rows})}
    raw=gzip.compress(json.dumps(rows,sort_keys=True,separators=(',',':')).encode(),mtime=0);archive=a.output.with_suffix('.rows.json.gz');archive.write_bytes(raw)
    q.update(row_count=len(rows),rows_archive=archive.name,rows_sha256=hashlib.sha256(raw).hexdigest());a.output.write_text(json.dumps(q,indent=2,sort_keys=True)+'\n');print(json.dumps(q,indent=2,sort_keys=True))

if __name__=='__main__':main()
