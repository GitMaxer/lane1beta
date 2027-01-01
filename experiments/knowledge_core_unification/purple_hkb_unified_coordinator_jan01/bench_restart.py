"""Fresh matched source checkpoint and explicit independent view restart.
No checkpoint raw artifacts written to results. Strong flat vs compact,
same world/fit/cal/held; actual source transaction and prior refusal preserved.
"""
from pathlib import Path
import json,time,statistics
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import request
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import slot
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.fixture import prefix_ops
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.fixture import revision
from experiments.knowledge_core_unification.purple_hkb_persistent_sole_jan01.checkpoint import capture as body_capture
from fixture import combined
from fixture27 import target_key,new_target
from search27 import panel
from public29 import FactorCue
from bench29 import reachable_numeric
from restart import capture,prepare

def timing(fn):
    t=time.perf_counter();z=fn();return z,(time.perf_counter()-t)*1000

def compare(a,b):
    require(a['source_reads']==b['source_reads']and a['factor_resonances']==b['factor_resonances'],'source/factor checkpoint parity')
    rs=a['domain_hypotheses']['results'];ss=b['domain_hypotheses']['results'];n=0
    for x,y in zip(rs,ss,strict=True):
        require(x['result']==y['result']and x['factual']==y['factual']and x['blue']==y['blue']and x['yellow']==y['yellow'],'law semantic parity')
        if x['status']=='hypothesis':
            require(y['domain_model']['serial']==x['domain_model']['serial']+1 and y['domain_model']['operator_proof']==x['domain_model']['operator_proof']and y['domain_model']['source_proof']==x['domain_model']['source_proof'],'fresh domain reissue')
            n+=1
        else:require(y['domain_model'] is None,'unqualified result gained model')
    return n

def run(seed,rep):
    (w,fw,c,l),boot=timing(lambda:combined(seed,rep=rep));active=c.domains.active();require(active,'fresh actual law domain qualification')
    samples=[next(s for s in w.held if slot(s.cell)==i)for i in active]
    qs=tuple((request(s),8)for s in samples)
    cues={x['kind']:FactorCue.from_panel(x,fw['width'])for x in panel(fw)}
    f=(cues['old'],cues['missing_combo']);reads=(_probe(target_key(fw['tag'],*fw['chosen'])).wire(),)
    c.write(prefix_ops(samples,'held-prefix')+new_target(fw,fw['future']['combo']))
    i=active[0];s=next(s for s in w.fit if slot(s.cell)==i);z=c.write(tuple(revision(s,1,0,.2,restore=True)));require(z['domain']['invalidated_domains']==(i,),'targeted actual stale domain')
    rows=[]
    for phase in ('current_with_refusal','pending_with_refusal'):
        ops=()
        if phase=='pending_with_refusal':
            # new descriptor + target makes an explicit hard-cap pending M.
            from fixture27 import new_descriptor
            key=fw['future']['identity'];ops=new_descriptor(fw,'object',key[2])+new_target(fw,key)
            c.body.combined_budget=c.body.allocation()['combined'];z=c.write(ops);require(z['source_change']=='source_committed_memory_pending','hard cap source committed')
        old=json.loads(c.exchange(reads,f,qs));base,body_ms=timing(lambda:body_capture(c.body,pending_operations=ops))
        cp,cap_ms=timing(lambda:capture(c,pending_operations=ops))
        p,prepare_ms=timing(lambda:prepare(cp.raw,expected_sha256=cp.sha256,theta=c.factor.a.theta))
        require(p.body.owner.dumps()==c.body.owner.dumps() and p.body._state()==c.body._state(),'exact source/sole M restore')
        require(json.loads(p.factual_read(reads[0]))==old['source_reads'][0],'pending/current source factual proof parity')
        if ops:
            try:p.admit()
            except ValueError:pass
            else:raise ValueError('pending issued optional views')
            n=len(p.body.owner._journal);_,resume_ms=timing(lambda:p.resume(budget=100000000));require(len(p.body.owner._journal)==n,'restart repeated source write')
            c.resume(budget=100000000);old=json.loads(c.exchange(reads,f,qs))
        else:resume_ms=None
        q,admit_ms=timing(p.admit);fresh,read_ms=timing(lambda:q.exchange(reads,f,qs));fresh=json.loads(fresh);k=compare(old,fresh)
        require(k==len(samples)-1 and c.domains.active()==q.domains.active() and q.domains.pending==c.domains.pending and q.domains.state.handles[i] is None,'old refusal changed on restart')
        require(reachable_numeric(q)==dict(raw=0,compact=1),'duplicate raw M')
        conf=q.domains.confirm();require(conf['admitted']==(i,),'explicit confirmation after recovery')
        after=json.loads(q.exchange(reads,f,qs));require(all(x['status']=='hypothesis'for x in after['domain_hypotheses']['results']),'actual independently recalled laws fail')
        rows.append(dict(phase=phase,body_bytes=len(base.raw),container_bytes=len(cp.raw),increment_bytes=len(cp.raw)-len(base.raw),source_sha=sha256(q.body.owner.dumps()).hexdigest(),
            prior_hypotheses=k,refused_before=1,explicit_requalified=len(samples),body_capture_ms=body_ms,combined_capture_ms=cap_ms,prepare_ms=prepare_ms,resume_ms=resume_ms,admit_ms=admit_ms,first_read_ms=read_ms,body_state=q.body._state(),model_heap=q.domains.size(),reachable_numeric=reachable_numeric(q)))
        del q,p
    return dict(seed=seed,rep=rep,fit=l.fit_count,cal=l.cal_count,held=len(samples),boot_ms=boot,rows=rows)
if __name__=='__main__':
    out=[]
    for seed,rep in ((286201,'flat'),(286201,'compact')):
        r=run(seed,rep);out.append(r);Path('restart_results.json').write_text(json.dumps(out,indent=2)+'\n');print(seed,rep,r,flush=True)
