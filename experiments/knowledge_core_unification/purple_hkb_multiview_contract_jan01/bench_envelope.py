"""Fresh actual mixed local/nonlocal HKB law interface on one M.
Feature8 domain-local packed TT and optional17 learned rule, absent27/35
never borrow another feature's law. Source mutation and explicit re-fit.
"""
from pathlib import Path
from dataclasses import replace
import json,time,numpy as np
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.histories import request
from experiments.knowledge_core_unification.purple_hkb_packed_domains_jan01.domains import slot
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.fixture import prefix_ops
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.law import train
from experiments.knowledge_core_unification.purple_shared_law_jan01.adversary import full_fit
from experiments.knowledge_core_unification.purple_shared_law_jan01.benchmark import target_ops
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
from fixture import combined
from fixture27 import target_key
from search27 import panel
from public29 import FactorCue
from bench29 import reachable_numeric
from mixed import Mixed
from envelope import issue,receive

def timed(fn):
    t=time.perf_counter();z=fn();return z,(time.perf_counter()-t)*1000

def run(seed,rep):
    (w,fw,c,l),boot=timed(lambda:combined(seed,rep=rep));obs=c.domains.actual
    (_,fit_metrics,chosen,_,_),fit17_ms=timed(lambda:train(obs.tape,seed,features=(17,)))
    prior17=chosen.get(17);require(prior17 is not None,'independent actual feature17 qualification')
    m=Mixed(c,{17:prior17})
    act=c.domains.active();ss=[next(s for s in w.held if slot(s.cell)==i)for i in act]
    extra=[s for s in reversed(w.held)if s not in ss][:2]
    qs=tuple((request(s),8)for s in ss);other=tuple((request(s),f)for s in ss for f in (17,27,35))
    q=tuple(FactorCue.from_panel(x,fw['width'])for x in panel(fw)if x['kind']=='old')
    read=(_probe(target_key(fw['tag'],*fw['chosen'])).wire(),);rows=[];prior=None
    def step(name,exp8,exp17,change=None,partial=None):
        nonlocal prior
        body,body_ms=timed(lambda:m.exchange(read,q,qs,(),other));raw,ms=timed(lambda:issue(m,read,q,qs,(),other));x=json.loads(raw)
        rc,rv=timed(lambda:receive(raw,m,read,q,qs,(),other));require(rc['status']=='verified_separate_evidence_only'and x['body']==json.loads(body),'exact unified actual optional lane')
        if prior is not None:require(prior!=raw,'actual change no frame mutation')
        prior=raw;ls=x['body']['domain_hypotheses']['results'];os=x['body']['optional_law_hypotheses']['results']
        k8=sum(z['status']=='hypothesis'for z in ls);k17=sum(z['result']['feature']==17 and z['result']['status']=='hypothesis'for z in os)
        print('phase',seed,rep,name,'actual',k8,k17,'expected',exp8,exp17,'optional17 current',m.laws[17].current(),flush=True)
        require(k8==exp8 and k17==exp17,'exact held expected feature counts')
        require(all(z['result']['status']!='hypothesis'for z in os if z['result']['feature']in (27,35)),'absent law borrowed another feature')
        if partial is not None:
            require(ls[0]['status']==partial[0] and os[0]['result']['status']==partial[1],'partial actual target barrier')
        require(all(v['probability'] is None for v in x['lanes']['uncertainty'])and reachable_numeric(m)==dict(raw=0,compact=1),'no numeric duplicate or confidence hallucination')
        rows.append(dict(phase=name,state=m.current_source(),law8=[z['status']for z in ls],optional=[(z['result']['feature'],z['result']['status'])for z in os],bytes_body=len(body),bytes_envelope=len(raw),body_issue_ms=body_ms,envelope_issue_ms=ms,verify_ms=rv,cache=m.cache.accounting(),heap=heap(m),change=change))
        Path('partial_'+rep+'.json').write_text(json.dumps(rows,indent=2)+'\n')
        return x
    step('initial',0,0)
    z=m.write(prefix_ops(ss,'held-prefix'));require(prior17.current(),'independent held prefix does not train feature17');step('postfit_prefix',len(ss),len(ss),z)
    z=m.write(tuple(full_fit(replace(extra[0],partition='fit',states=tuple({8:p[8]}for p in extra[0].states)))))
    require(prior17.current() and z['domain']['invalidated_domains']==(slot(extra[0].cell),),'feature8 source locality')
    lost=int(slot(extra[0].cell)in act);step('feature8_only',len(ss)-lost,len(ss),z)
    r=c.domains.confirm();step('local8_confirm',len(ss),len(ss),r)
    keep=c.domains.state.handles
    z=m.write(tuple(full_fit(replace(extra[1],partition='fit',states=tuple({17:p[17]}for p in extra[1].states)))))
    require(not prior17.current()and c.domains.state.handles==keep,'feature17 source locality')
    step('feature17_only',len(ss),0,z)
    qfit=m.fit_law(17,seed+1);require(qfit['admitted'],'actual new feature17 training')
    step('feature17_explicit_refit',len(ss),len(ss),dict(admitted=True,previous_retired=qfit['previous_retired']))
    # Only feature17 physically measured at one target. No fill of absent 8.
    s=ss[0];z=m.write(tuple(target_ops(s,states={17:s.states[3][17]})))
    require(not m.laws[17].current(),'new complete validate chain should retire global feature17 law')
    step('partial_target_global_stale',len(ss)-1,0,z,partial=('revoked_disputed_or_unknown_exception','observed_fact'))
    z=m.write(tuple(Revoke(_receipt(p))for p,r in c.body.owner._active.values() if r.event==s.tag+'-event-2'))
    require(not m.laws[17].current(),'old global model must not auto-revive after revoke')
    step('target_revoke_global_stale',len(ss)-1,0,z,partial=('revoked_disputed_or_unknown_exception','revoked_disputed_or_unknown_exception'))
    m.confirm_law(17);step('explicit_semantic_rebind',len(ss)-1,len(ss)-1,dict(explicit_rebind=True),partial=('revoked_disputed_or_unknown_exception','revoked_disputed_or_unknown_exception'))
    return dict(seed=seed,rep=rep,fit=l.fit_count,cal=l.cal_count,held=len(ss),feature17_family=prior17.spec.family,feature17_fit_ms=fit17_ms,boot_ms=boot,rows=rows)
if __name__=='__main__':
    out=[]
    for seed,rep in ((286501,'flat'),(286501,'compact')):
        r=run(seed,rep);out.append(r);Path('envelope_results.json').write_text(json.dumps(out,indent=2)+'\n');print(seed,rep,[(x['phase'],x['law8'],x['optional'])for x in r['rows']],flush=True)
