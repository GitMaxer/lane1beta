"""R09 one current cue/ZAP plan, three independent exact prepared role reads."""
from __future__ import annotations
import argparse,gzip,hashlib,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from .fixtures import make_bank,records
from .reading import LocalPhaseChart
from .role_screen import PreparedRoleSession,STORAGES
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore,ROLES


class CountingSession(PreparedRoleSession):
    checks=0
    def _check(self,*args,**kw):self.checks+=1;return super()._check(*args,**kw)


class CountingBank(NativeKnowledgeCore):
    calls=0
    @property
    def pages(self):self.calls+=1;return super().pages


def act(bank,c,budget=None):return bank.plan(c,[1.]*bank.zones,[0.]*bank.zones,[.5]*4,bank.zones if budget is None else budget,adaptive=False)


def evaluate(bank,cases,label):
    n=len(bank.pages);budget=n*(64*4+3*4);first=cases[0][1];full=act(bank,first);results={};rows=[]
    for storage in ('fp32','int16'):
        old=bank.calls;t=time.perf_counter_ns();s=CountingSession(bank,max_prepared_bytes=budget);screens=tuple(s.prepare_role(i,first,full,storage=storage) for i in range(3));setup_ms=(time.perf_counter_ns()-t)/1e6
        setup_calls=bank.calls-old;assert setup_calls==1
        results[storage]=dict(prepared_array_bytes=s.prepared_bytes,build_source_bytes=sum(p.build_source_bytes for p in screens),setup_ms=setup_ms,setup_authority_calls=setup_calls)
        seen=set()
        for j,(regime,c,thresholds,limits,kw,budget_zones) in enumerate(cases):
            a=act(bank,c,budget_zones);arms={};rr={};order=('separate','batch') if j%2 else ('batch','separate')
            for m in order:
                before=bank.calls;checks=s.checks;t=time.perf_counter_ns()
                if m=='separate':
                    out=tuple(s.read_screened(p,c,a,threshold=t0,limit=k,**kw) for p,t0,k in zip(screens,thresholds,limits))
                else:
                    batch=s.read_screened_roles(screens,c,a,thresholds=thresholds,limits=limits,**kw);out=batch.results
                ms=(time.perf_counter_ns()-t)/1e6;score_calls=bank.calls-before;chk=s.checks-checks;receipts=tuple(x.receipt for x in out);rr[m]=receipts
                assert score_calls==0 and chk==(3 if m=='separate' else 1)
                old=bank.calls;t=time.perf_counter_ns();s.qualify_results(*receipts,activation=a);qms=(time.perf_counter_ns()-t)/1e6;qual_calls=bank.calls-old
                assert qual_calls==1
                unique={h.source:h for r in receipts for h in r.hits}
                arms[m]=dict(score_ms=ms,qualification_ms=qms,activation_checks=chk,score_authority_calls=score_calls,qualification_authority_calls=qual_calls,
                             scoring_digest_bytes=sum(r.counts.source_fingerprint_bytes for r in receipts),qualification_hash_bytes=sum(h.page.payload.nbytes for h in unique.values()),
                             source_scoring_bytes=sum(r.counts.payload_bytes_read for r in receipts),matrix_bytes=sum(x.stats.matrix_bytes_read for x in out),
                             promotion_bytes=sum(x.stats.promotion_bytes_total for x in out),rows_exact=sum(x.stats.rows_exact for x in out),unique_source_hashes=len(unique),hits=sum(len(r.hits) for r in receipts))
                if m=='batch':assert batch.stats.unique_source_hashes==len(unique) and batch.stats.source_digest_bytes==arms[m]['scoring_digest_bytes']
            assert all(records(x)==records(y) for x,y in zip(rr['separate'],rr['batch']))
            for k in ('qualification_hash_bytes','source_scoring_bytes','matrix_bytes','promotion_bytes','rows_exact','unique_source_hashes','hits'):
                assert arms['separate'][k]==arms['batch'][k]
            assert arms['batch']['scoring_digest_bytes']<=arms['separate']['scoring_digest_bytes']
            if regime not in seen:
                seen.add(regime)
                for m in ('separate','batch'):
                    tracemalloc.start()
                    if m=='separate':v=tuple(s.read_screened(p,c,a,threshold=t0,limit=k,**kw) for p,t0,k in zip(screens,thresholds,limits))
                    else:v=s.read_screened_roles(screens,c,a,thresholds=thresholds,limits=limits,**kw)
                    _,peak=tracemalloc.get_traced_memory();tracemalloc.stop();del v;arms[m]['python_query_peak_example']=peak
            rows.append(dict(storage=storage,regime=regime,query=j,phase=bool(kw),arms=arms,role_receipts=3))
        del screens,s
    summary={}
    for st in results:
        for regime in sorted({x[0] for x in cases}):
            x=[r for r in rows if r['storage']==st and r['regime']==regime]
            def med(m,k):return statistics.median(r['arms'][m][k]for r in x)
            separate=sum(r['arms']['separate']['scoring_digest_bytes'] for r in x);batch=sum(r['arms']['batch']['scoring_digest_bytes'] for r in x)
            summary[f'{st}/{regime}']=dict(queries=len(x),exact_role_receipts=3*len(x),separate_median_ms=med('separate','score_ms'),batch_median_ms=med('batch','score_ms'),
                median_speed=statistics.median(r['arms']['separate']['score_ms']/r['arms']['batch']['score_ms'] for r in x),
                median_qualification_ms_separate=med('separate','qualification_ms'),median_qualification_ms_batch=med('batch','qualification_ms'),
                source_digest_bytes_separate=separate,source_digest_bytes_batch=batch,source_digest_fraction=batch/separate if separate else None,
                source_scoring_bytes=sum(r['arms']['batch']['source_scoring_bytes'] for r in x),matrix_bytes=sum(r['arms']['batch']['matrix_bytes'] for r in x),
                activation_checks_separate=3*len(x),activation_checks_batch=len(x),qualification_authority_calls=len(x),
                python_peak_examples={m:[r['arms'][m]['python_query_peak_example'] for r in x if 'python_query_peak_example' in r['arms'][m]]for m in ('separate','batch')})
    return dict(label=label,pages=n,width=bank.layout.width,page_bytes=bank.page_bytes,same_max_array_budget_bytes=budget,storage_setup=results,summary=summary,rows=rows)


def synthetic(seed,width,n,per_regime):
    b,rng=make_bank(seed,width,n,8,bank_type=CountingBank);pin=b.fingerprint();pages=b.pages;chart=LocalPhaseChart.gaussian(b.layout,2,seed+7);cases=[]
    for j in range(per_regime):
        choice=rng.choice(n,3,replace=False);shared=pages[int(choice[0])].code;recomb=HarmonicCode(b.layout,tuple(pages[int(k)].code.fields[i] for i,k in enumerate(choice)))
        delta=rng.normal(size=2)*.3;shifted=chart.orient(shared,-delta,('object','context'))
        unknown=HarmonicCode.from_fields(b.layout,[rng.normal(size=d) for d in b.layout.roles])
        for regime,c,t,kw in (('shared',shared,.2,{}),('recombined',recomb,.2,{}),('phase-shared',shifted,.2,dict(chart=chart,delta=delta,phase_roles=('object','context'))),('unknown',unknown,.6,{})):
            cases.append((regime,c,(t,)*3,(2,)*3,kw,4 if j%3==0 else None))
    r=evaluate(b,cases,f'synthetic_{seed}');assert b.fingerprint()==pin;r['bank_unchanged']=True;return r


def hapt(path,seed=73321):
    from .benchmark_hapt import load,HAPT_SHA
    ob=load(path);rng=np.random.default_rng(seed);users=rng.permutation(sorted(set(r[1] for r in ob)))
    fit_users=set(map(int,users[:15]));held_users=set(map(int,users[15:]));fit=[x for x in ob if x[1] in fit_users];held=[x for x in ob if x[1] in held_users]
    mean=np.stack([x[3] for x in fit]).mean(0);sd=np.maximum(np.stack([x[3] for x in fit]).std(0),1e-6)
    lay=Layout();chart=LocalPhaseChart.gaussian(lay,8,seed+7,bandwidth=np.sqrt(8.));base=HarmonicCode(lay,tuple(np.tile([1./np.sqrt(d//2),0.],d//2).astype(np.float32) for d in lay.roles))
    def encode(row):
        c=base
        for i,r in enumerate(ROLES):c=chart.orient(c,((row[3]-mean)/sd)[i],(r,))
        return c
    b=CountingBank(8,lay,capacity=len(fit),seed=seed)
    for i,r in enumerate(fit):
        c=encode(r);z=i%b.zones;a=b.plan(c,[float(k==z) for k in range(b.zones)],[0.]*b.zones,[.5]*4,1,adaptive=False)
        assert b.acquire(r[0],c,a,Event(c.fingerprint,i+1,z,1,1,.95,True))
    pin=b.fingerprint();cases=[('HAPT',encode(r),(.2,)*3,(2,)*3,{},None) for r in held];out=evaluate(b,cases,'real_HAPT_actor_held');assert b.fingerprint()==pin
    out.update(bank_unchanged=True,source_sha=HAPT_SHA,fit_participants=sorted(fit_users),held_participants=sorted(held_users),fit_windows=len(fit),held_windows=len(held));return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--per-regime',type=int,default=12);p.add_argument('--hapt',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    panels=[synthetic(s,w,n,a.per_regime) for s,w,n in ((78801,256,512),(78807,512,2048),(78809,256,8192))]
    if a.hapt:panels.append(hapt(a.hapt))
    rows=[dict(panel=p['label'],**r) for p in panels for r in p.pop('rows')];raw=gzip.compress(json.dumps(rows,sort_keys=True,separators=(',',':')).encode(),mtime=0);archive=a.output.with_suffix('.rows.json.gz');archive.write_bytes(raw)
    out=dict(scope='detached prepared role receipt batch; same arrays/authority/independent roles; one current source qualification per batch both arms; no native decoder or physical delivery claim',panels=panels,row_count=len(rows),rows_archive=archive.name,rows_sha256=hashlib.sha256(raw).hexdigest());data=json.dumps(out,indent=2,sort_keys=True);a.output.write_text(data+'\n');print(data)

if __name__=='__main__':main()
