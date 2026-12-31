"""Actual common ExperienceCore/HKB read-only boundary.
No generated sense prediction is accepted as an external observation.
The proposed field is a diagnostic content query, not observed cue or fact.
The public shared observed-cue API is tested separately with source annotations.
"""
import numpy as np
from hashlib import sha256
from ...hkb.body import KnowledgeBody
from ...hkb.contract import LABELS,decode,encode
from ...hkb.relation_example import event
from ...hkb.superposition import Memory,_probe
from ...hkb.content_search import search,distance
from ...hkb.joint import factual
from ...global_merge.experience_core import ExperienceCore,Experience
from .polysemy import digest
from .corpus import ITEMS
LOCATION=('hmce6-lab','context-sense',11)
def predicate(word):return 'p-'+digest(word)[:16]
def identity(word,sense):return 'a-'+digest((word,sense))[:22]
def packet(word,sense,group,field,partition='fit',revision=0):
    who=identity(word,sense);p=predicate(word)
    after={} if field is None else {LABELS[i]:list(v) for i,l,v in field.rows}
    lev={} if field is None else {LABELS[i]:l for i,l,v in field.rows}
    return event('obs-'+who,group,who,p,'sensor',partition=partition,revision=revision,
                 scope=LOCATION[0],context=LOCATION[1],time=LOCATION[2],
                 after=after,after_levels=lev)
def owner_for(ws):
    identities=['sensor']+[identity(w,s) for w,ss in ITEMS.items() for s,*_ in ss]+[identity(w,None) for w in ITEMS]
    pred={predicate(word):('concept','descriptor') for word in ITEMS}
    body=KnowledgeBody('hmce2-stage6',identities,pred,deep_limit=2048)
    owner=ExperienceCore(body,'hmce6-native-candidate',scope=LOCATION[0])
    parts=([],[],[])
    # External group labels and field supplied by independent fixture annotation,
    # never by model output. Inferred candidates are not written.
    for w in ws:
        word=w.group.split(':')[0];part=0 if w.partition=='fit' else 1 if w.sense is not None else 2
        q=packet(word,w.sense,w.group,w.field,'fit' if part==0 else 'validate')
        parts[part].append(Experience(q,'actual-flat64',tuple(map(float,w.source.stock))))
    r=owner.acquire(LOCATION[1],'actual-flat64',*map(tuple,parts),expected_digest=owner.digest())
    return owner,r
def content(owner,held,model,fp,seed):
    start=owner.digest();_,body=owner.views();predicates=tuple(predicate(w) for w in ITEMS)
    ms={width:Memory.acquire(body,predicates,width=width,seed=seed) for width in (256,512)}
    counts=dict(proposals=0,proposed_correct=0,recovered=0,correct=0,wrong=0,refused=0,parity=0,
                exact_flat_parity=0,shared_observed_reference_status={},shared_observed_correct=0)
    # Strong flat reference using exact source fields rather than HKB vectors.
    fields={}
    for word,ss in ITEMS.items():
        for sense,*_ in ss:
            key=(*LOCATION,predicate(word),'concept',identity(word,sense),'descriptor')
            fact=factual(body,_probe(key)).paired
            assert fact.rows
            fields[key]=fact
            for m in ms.values():
                status,v=m.recover(key);assert status=='recovered' and len(v.rows)==len(fact.rows)
                np.testing.assert_allclose([p for i,l,p in v.rows],[p for i,l,p in fact.rows],atol=1e-8,rtol=0.)
    for r,s in held:
        c=model.read(s,expected_pin=model.pin,expected_source_pin=s.pin)
        if c.field is not None:
            counts['proposals']+=1;counts['proposed_correct']+=c.sense==r.sense
            hits={w:search(m,LOCATION,predicate(r.predicate),'concept','descriptor',c.field,min_coverage=1.,max_score=.01) for w,m in ms.items()}
            a,b=hits.values()
            assert a.candidate==b.candidate and a.status==b.status and not a.execution_permitted and not b.execution_permitted
            counts['parity']+=1
            opts=[]
            for key,field in fields.items():
                if key[3]!=predicate(r.predicate):continue
                score,coverage,n=distance(c.field,field)
                if coverage==1.:opts.append((score,key))
            opts.sort()
            direct=opts[0][1] if opts and opts[0][0]<=.01 and (len(opts)==1 or opts[1][0]-opts[0][0]>.01) else None
            assert direct==a.candidate;counts['exact_flat_parity']+=1
            target=identity(r.predicate,r.sense)
            counts['recovered']+=a.candidate is not None
            counts['correct']+=a.candidate is not None and r.sense is not None and a.candidate[5]==target
            counts['wrong']+=a.candidate is not None and (r.sense is None or a.candidate[5]!=target)
            counts['refused']+=a.candidate is None
            fp.write(__import__('json').dumps(dict(seed=seed,track='hkb_proposal',group=r.group,source_pin=s.pin,
                proposed_sense=c.sense,status=a.status,id=None if a.candidate is None else a.candidate[5],correct=a.candidate is not None and r.sense is not None and a.candidate[5]==target,
                owner=start,proof=None if not a.hits else a.hits[0].proof,authority='candidate_only'))+'\n')
        # Shared public observed-cue route: independent source annotation, not c.field.
        # Evaluate every reference eligible row even if model refused.
        if r.annotation is not None:
            f=owner.search(LOCATION,predicate(r.predicate),'concept','descriptor',r.annotation,s.stock,predicates=predicates,width=256,seed=seed,min_coverage=1.,max_score=.01)
            stats=counts['shared_observed_reference_status'];stats[f.status]=stats.get(f.status,0)+1
            counts['shared_observed_correct']+=bool(f.search and f.search.candidate and f.search.candidate[5]==identity(r.predicate,r.sense))
    assert owner.digest()==start
    # Controlled changed source revision on existing actual owner. Old snapshots
    # retained; no prediction feeds writes. Change all agreeing source groups.
    word,sense='charge','electric';key=(*LOCATION,predicate(word),'concept',identity(word,sense),'descriptor')
    oldfield=fields[key];newfield=fields[(*LOCATION,predicate(word),'concept',identity(word,'financial'),'descriptor')]
    snapshot=ExperienceCore.restore(owner.snapshot())
    # New external revision for exactly original sources from actual Atlas.
    actions=decode(body.dumps(),16<<20)['actions'];patch=[]
    for op,doc in actions:
        if op=='write' and doc['left']==key[5] and doc['predicate']==key[3]:
            doc['revision']+=1;doc['after']={LABELS[i]:list(p) for i,l,p in newfield.rows};doc['after_levels']={LABELS[i]:l for i,l,p in newfield.rows};patch.append(encode(doc))
    owner.revise(tuple(patch),expected_digest=start)
    _,bnew=owner.views();_,bold=snapshot.views()
    newm=Memory.acquire(bnew,predicates,width=256,seed=seed)
    assert newm.recover(key)[0]=='recovered' and factual(bnew,_probe(key)).paired.rows==newfield.rows
    assert factual(bold,_probe(key)).paired.rows==oldfield.rows
    # With identical candidate cue the old address no longer matches; both
    # independent meaning and physical memory content remain separate.
    oldsearch=search(ms[256],LOCATION,key[3],'concept','descriptor',oldfield,min_coverage=1.,max_score=.01)
    newsearch=search(newm,LOCATION,key[3],'concept','descriptor',oldfield,min_coverage=1.,max_score=.01)
    counts.update(memory_unchanged_during_reads=True,old_reference_correct=oldsearch.candidate==key,
                  revision_old_cue_refused=newsearch.candidate!=key,actual_revision_count=len(patch),frozen_old_exact=True,
                  owner_before=start,owner_after=owner.digest(),facts_unchanged_by_predictions=True)
    return counts
