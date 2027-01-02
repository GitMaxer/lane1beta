import json,hashlib
from dataclasses import replace
try:
    from .benchmark_source_diversity import *
    from .source_diversity import _Entry,_weights,_weighted_control,_audit,_Meter,_Budget,_Refuse,_pin,ENTRY
    from .view_representation_selector import _from_verified_edges
except ImportError:
    from benchmark_source_diversity import *
    from source_diversity import _Entry,_weights,_weighted_control,_audit,_Meter,_Budget,_Refuse,_pin,ENTRY
    from view_representation_selector import _from_verified_edges
LOCK2='f7b5b94310c1b9c3f401e1562e7a4f38fd054feceab897306e5c140ff40b0bbf'

def graph_sunk_control(w,v,eb,utilities,graph,cap,mode,verify):
    if cap<ENTRY:return False,None,None,False,0
    verified=verify(w,v,replace(eb,max_work_units=min(eb.max_work_units,cap-ENTRY)),owner='owner')
    used=ENTRY+verified.work_units
    if not verified.ok or not v.complete:return False,None,None,False,used
    prep=_Meter(cap-used,len(v.edges))
    try:
        _pin(w,'owner',v.generation,v.context,v.scope_version,prep)
        entries=[]
        for e in v.edges:
            prep.pay(4);prep.need(e.context==v.context and e.version==v.generation and e.scope_version==v.scope_version and e.polarity==1 and e.status=='observation','pin')
            entries.append(_Entry(e.id,(e.subject,e.predicate,e.object),e.source))
        weights=_weights(utilities,entries,prep)
        prep.pay(16)
        n=len(entries);s=len(weights);reserve=40+n*(37+max(1,n.bit_length()))+s*(17+max(1,s.bit_length()))
    except (_Budget,_Refuse):return False,None,None,False,used+prep.work
    used+=prep.work
    if cap-used<reserve:return False,None,None,False,used
    solve=_Meter(cap-used-reserve,n)
    try:witness,score,complete=_weighted_control(graph,entries,weights,solve,mode)
    except (_Budget,_Refuse):return False,None,None,False,used+solve.work
    used+=solve.work
    a=_audit(w,v,utilities,witness,score,'owner',cap-used,mode,False)
    used+=a.work
    assert a.work<=reserve
    if not a.ok:return False,None,None,False,used
    if complete:assert score==a.exact_upper
    return True,score,a.exact_upper,complete,used

def main():
    assert hashlib.sha256((HERE/'SOURCE_DIVERSITY_SUNK_PROTOCOL.md').read_bytes()).hexdigest()==LOCK2
    h,oracle,Request,Budget,extract,verify=load_actual();rows=[]
    for seed in (61101,61109):
        for n in SIZES:
            for f in FAMILIES:
                w,v,eb,utilities=make_fixture(h,Request,Budget,extract,n,f,seed)
                prior=verify(w,v,eb,owner='owner');assert prior.ok and v.complete
                rep,_=_from_verified_edges(w,v,'owner',CAP);assert rep.ok
                truth=call(w,v,eb,utilities,CAP,'sorted_reference',verify);assert truth.ok
                for cap in (n*100,n*400):
                    for mode in MODES:
                        if mode in ('theorem','sorted_reference'):
                            r=call(w,v,eb,utilities,cap,mode,verify)
                            ok,score,upper,complete,work=r.ok,r.objective,r.upper_bound,r.search_complete,r.work
                        else:ok,score,upper,complete,work=graph_sunk_control(w,v,eb,utilities,rep.graph,cap,mode,verify)
                        assert work<=cap
                        if ok:assert upper==truth.objective and score<=upper
                        rows.append(dict(seed=seed,n=n,family=f,cap=cap,mode=mode,ok=ok,score=score,truth=truth.objective,optimal=ok and score==truth.objective,complete=complete,work=work,common_graph=rep.work,common_graph_verification=prior.work_units))
    (HERE/'SOURCE_DIVERSITY_SUNK_BENCHMARK.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':main()
