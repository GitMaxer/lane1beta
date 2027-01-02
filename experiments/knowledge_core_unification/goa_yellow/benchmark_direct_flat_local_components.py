"""Fresh actual normal direct/flat semantic and meter differential."""
import argparse,random,json,hashlib
from collections import Counter
from pathlib import Path
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .cognitive_menu import dispatch,RelationIntent,ObservationIntent,LogicalReuseIntent,Query,FactOnlyQuery,ResourceHint
from .cognitive_types import ObservedSufficientTask,OBSERVED_SUFFICIENT_OBJECTIVE
from .fast_menu import dispatch as fast_dispatch
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .logical_orchestration import LogicalTask
from .benchmark_u16_context_transfer import load_reference

def fixture(c,seed,regime,n):
    rng=random.Random(seed);names=tuple(f'n{j}' for j in range(n));entities={x:'N' for x in names};entities.update(day='F',night='F')
    functional=regime!='multi_nonfunctional';roles=(c.Role('h','N','N',functional),c.Role('p','N','N',regime not in ('multi_nonfunctional','branch')),c.Role('q','N','N'),c.Role('r','N','N'),c.Role('g','N','F'))
    facts=[]
    for j,x in enumerate(names):
        for r in roles:
            if r.name=='h' and regime in ('missing_head','guard_missing','guard_conflict','inactive_guard','repeated_role','no_law') and j==0:continue
            if r.name=='g' and regime=='guard_missing' and j==0:continue
            if r.name=='h' and regime=='body_conflict' and j==0:continue
            degree=1 if r.functional else min(n,2)
            if r.name=='g':target='day' if (j==0 and regime!='inactive_guard') or j%2==0 and j!=0 else 'night';targets=(target,)
            else:targets=tuple(rng.sample(names,degree))
            for k,y in enumerate(targets):
                label='same' if regime=='dependent' else f'g{rng.randrange(4)}'
                facts.append(c.Fact(f'{r.name}-{j}-{k}','scope',x,r.name,y,label))
                if rng.random()<.2:facts.append(c.Fact(f'd-{r.name}-{j}-{k}','scope',x,r.name,y,label if regime=='dependent' else 'duplicate'))
            if j==0 and ((r.name=='h' and regime=='head_conflict') or (r.name=='p' and regime=='body_conflict') or (r.name=='g' and regime=='guard_conflict')):
                y=next(v for v in (('day','night') if r.name=='g' else names) if v not in targets)
                facts.append(c.Fact('clash-'+r.name,'scope',x,r.name,y,'other'))
    facts.append(c.Fact('foreign','foreign',names[0],'h',names[-1],'foreign-g'))
    w=c.Map(entities,roles,tuple(facts));path=('p','p') if regime=='repeated_role' else ('p','q')
    guard=('g','day') if regime in ('guard_missing','guard_conflict','inactive_guard','observed') else None
    laws=() if regime=='no_law' else (c.Law('l1',path,'h',guard),)
    if regime in ('branch','multi_nonfunctional','dependent','same_values'):laws+=(c.Law('l2',('r','q'),'h'),)
    return w,laws,names[0],'scope'

def raw_flat(w,laws,context,subject,head):
    conflicts=set()
    def values(x,r):
        obs=w.lookup(context,x,r);v={f.obj for f in obs}
        if w.schema[r].functional and len(v)>1:conflicts.add((x,r));return set()
        return v
    direct=values(subject,head);derived=set()
    if not conflicts:
        for l in laws:
            if l.guard and l.guard[1] not in values(subject,l.guard[0]):continue
            front={subject}
            for r in l.path:
                nxt=set()
                for x in front:nxt.update(values(x,r))
                front=nxt
                if not front:break
            derived.update(front)
    both=direct|derived
    if w.schema[head].functional and len(both)>1:conflicts.add((subject,head))
    if conflicts:return 'conflict',()
    return ('unknown' if not both else 'fact' if not derived-direct else 'conditional_derived'),tuple((x,'observed' if x in direct else 'conditional') for x in sorted(both))

def run(a):
    c=load_core(a.hkb_core);b=bind_hkb_read(c.read);digest=hashlib.sha256();counts=Counter();versions=set();external_versions=set()
    def process(c,b,w,laws,subject,scope,head):
        pin=caller_catalog_pin(b,w,laws,owner='caller',context=scope)[0];issue=issue_law_catalog(b,w,laws,pin);assert issue.catalog is not None
        cat=issue.catalog;q=Query(subject,head);task=LogicalTask(pin,laws,q)
        arms=[]
        if laws:arms.append(RelationIntent('caller',w.version,scope,q,laws,False,'hkb_visible'))
        arms.extend((RelationIntent('caller',w.version,scope,q,laws,True,'strict_path'),RelationIntent('caller',w.version,scope,q),
            ObservationIntent(pin,cat,FactOnlyQuery(subject,head,'observed_fact_only')),
            ObservationIntent(pin,cat,FactOnlyQuery(subject,head,'observed_fact_only'),True,laws),task,LogicalReuseIntent(task)))
        if w.schema[head].functional:arms.append(ObservedSufficientTask(pin,laws,q,OBSERVED_SUFFICIENT_OBJECTIVE))
        expected=raw_flat(w,laws,scope,subject,head);raw=tuple(w.lookup(scope,subject,head))
        def one(i,cap,resources=None,fast=False):
            r=dispatch(w,i,budget=cap,hkb_binding=b,resources=resources)
            assert 0<=r.charged<=r.effective_budget<=cap and not r.execution_permitted
            if fast:assert r==fast_dispatch(w,i,budget=cap,hkb_binding=b,resources=resources);counts['fast_parity']+=1
            if type(i)is RelationIntent and i.mode=='hkb_visible' and r.result is not None and r.result.answer is not None:
                assert r.result.answer==c.read(w,laws,scope,subject,budget=r.result.branch_state_limit_per_law);counts['actual_visible_answer_oracles']+=1
            if type(i)is ObservationIntent and r.result is not None and r.result.verification is not None and r.result.verification.ok:
                assert tuple((e.id,e.object,e.source) for e in r.result.observations)==tuple((f.key,f.obj,f.source) for f in raw)
                counts['observation_oracles']+=1
            if type(i) in (LogicalTask,LogicalReuseIntent) and r.result is not None and r.result.primary_qualified:
                assert (r.status,r.result.values)==expected,(r.status,r.result.values,expected)
                counts['flat_oracle_qualified']+=1
            # Every returned actual path witness receipt comes from same
            # current exact raw observation identity/schema/source.
            if type(i)is RelationIntent and i.mode=='strict_path' and r.result is not None and r.result.result is not None:
                for wit in r.result.result.witnesses:
                    for hop in wit.hops+wit.guards:
                        for rec in hop.receipts:
                            f=w.records[rec.id];assert (f.subject,f.role,f.obj,f.source,f.scope)==(hop.subject,hop.predicate,hop.object,rec.source,scope)
                            counts['path_raw_receipt_checks']+=1
            digest.update(repr((r.status,r.reason,r.charged,r.result)).encode('utf-8'));counts['public_cap_checks']+=1
            return r
        for i in arms:
            high=one(i,100000,fast=True)
            for cap in sorted(set((0,1,16,64,128,256,512,1024,4096,max(0,high.charged-1),high.charged))):one(i,cap)
            for atp,ado in ((0,255),(10,250),(255,0)):one(i,100000,ResourceHint('caller',w.version,atp,ado))
    for j,regime in enumerate(('observed','missing_head','head_conflict','body_conflict','guard_missing','guard_conflict','inactive_guard','dependent','same_values','multi_nonfunctional','repeated_role','no_law','branch')):
        for k in range(6):
            w,laws,subject,scope=fixture(c,13247000+j*100+k,regime,4+k%3);versions.add(w.version);process(c,b,w,laws,subject,scope,'h')
    # Genuine author chess and original generated visible inputs. For generator
    # paths explicit known declared role names are benchmark rules, not new
    # learned facts/hidden rows; no hidden rows accessed.
    core,tests,bench,worlds,pins=load_reference(a.reference,a.pins);binding=bind_hkb_read(core.read)
    w=tests.W;external_versions.add(w.version)
    for scope in ('А','Б','В'):process(core,binding,w,(tests.RULE,),'конь',scope,tests.RULE.head)
    for size in bench.SIZES:
        for seed in bench.SEEDS:
            split=worlds.generate(size,seed);w=split.visible;external_versions.add(w.version)
            for scope in (tuple(split.vocab)[0],tuple(split.vocab)[2]):
                for subject in split.vocab[scope][:2]:
                    laws=(core.Law('explicit-day',('a','b'),'h',('mode','day')),core.Law('explicit-night',('b','a'),'h',('mode','night')))
                    process(core,binding,w,laws,subject,scope,'h')
    result=dict(core_sha=PINNED_CORE_SHA256,actual_maps=len(versions),authored_actual_maps=len(external_versions),authored_pins=pins,wrong=0,digest=digest.hexdigest(),**counts)
    Path(a.json).write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('hkb-core','reference','pins','json'):p.add_argument('--'+k,required=True)
    run(p.parse_args())
