#!/usr/bin/env python3
"""Compare Orange's existing UKC partial fact qualifier with shared stable core.
This comparison is detached source evidence, never a CA3 identity split. The
shared permit is opaque; neither current nor alternative answer reaches key.
"""
from __future__ import annotations
import argparse,json,hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
import panel as rp
from proposal import FactSlotRegistry,FactObservation
from pilot_scope import LiteralOccurrence,Registry
from knowledge_core import KnowledgeCore,Evidence,Cue
from address import AddressAuthority,Request,Span
from bpe_input import BPECodec
from shared_pins import PINNED

def require(v,m):
    if not v:raise ValueError(m)
def h(x):return hashlib.sha256(x).hexdigest()
def scope(q):return f'{rp.SCOPE}:{q.cue.role}:{q.operation}'
def literal(sid,revision,raw,span,cls):return LiteralOccurrence(rp.SCOPE,sid,revision,f'{sid}:{span.role}:{span.start}',raw,span.start,span.end,span.role,cls,span.literal)
def registries(facts,queries):
    rng=np.random.default_rng(7601);k=KnowledgeCore(('cue','context','partner'));shared_sources=Registry();shared=FactSlotRegistry(shared_sources);qreg=Registry();qr={}
    for i in sorted(set(rp.NAMES)|{f.context.literal for f in facts}):k.add_anchor(i,rng.normal(size=64))
    for f in facts:
        f.validate();g=literal(f.source_id,0,f.raw,f.giver,'person');r=literal(f.source_id,0,f.raw,f.receiver,'person');c=literal(f.source_id,0,f.raw,f.context,'place')
        for x in (g,r,c):shared_sources.add(x)
        require(shared.observe(FactObservation(f.source_id,f.group,g,r,c)),'shared fact observation')
        for role,a,b in (('giver',g.identity,r.identity),('receiver',r.identity,g.identity)):
            vals=(a,c.identity,b);occ=h(json.dumps(vals,separators=(',',':')).encode());s=f'{rp.SCOPE}:{role}:partner'
            k.observe(Evidence(s,f'{f.source_id}:{role}',occ,f.source_id,f.group,-1,'append',tuple(zip(k.roles,vals))))
    for q in queries:
        c=literal(q.source_id,q.revision,q.raw,q.cue,'person');x=literal(q.source_id,q.revision,q.raw,q.context,'place');qreg.add(c);qreg.add(x);qr[q.source_id]=(c,x)
        for role,span in (('cue',q.cue),('context',q.context)):
            if span.literal in k.anchors.mapping():
                for i in (0,1):k.observe_cue(scope(q),h(q.raw),role,span.literal,f'cue:{h(q.raw)}:{role}:{i}',f'declared-input-{i}')
    return AddressAuthority(k,('cue','context')),shared,qreg,qr

def qualify(env,q):
    a,f,reg,qr=env;sid=q.source_id;raw=q.raw;spans=[]
    for role,span in (('cue',q.cue),('context',q.context)):
        w=tuple((f'cue:{h(raw)}:{role}:{i}',f'declared-input-{i}')for i in (0,1));spans.append(Span(Cue(role,span.literal,w,h(raw)),span.start,span.end))
    r=Request(scope(q),raw,'cue',tuple(spans));v=a.qualify(r);require(v==a.qualify(r,use_index=False),'Orange indexed vs full evidence')
    if q.source_status!='witnessed':status,permit='NO_SOURCE',None
    else:status,permit=f.qualify(reg,*qr[sid],q.operation)
    if permit is not None:
        require(f.current(permit,reg,*qr[sid],q.operation)and permit.slot==(q.key,q.context.literal,q.operation),'current shared slot')
        evidence=permit.evidence_digest;f.release(permit);require(not f.current(permit,reg,*qr[sid],q.operation),'released shared permit')
    else:evidence=None
    # The shared source-status declarations constrain both approaches equally;
    # Orange literal adapter alone does not implement arbitrary role parsing.
    return v,status,evidence

def main(assets):
    actual={p:h((Path(rp.__file__).parent/p).read_bytes())for p in PINNED};require(actual==PINNED,'shared source pins')
    queries=rp.source_panel();facts=rp.observed_facts();truth=rp.teacher_inventory(queries,facts);codec=BPECodec(assets)
    alt=tuple(rp.observed_fact(w.source_id,w.group,w.giver.literal,w.receiver.literal,rp.CONTEXTS[1-rp.CONTEXTS.index(w.context.literal)],int(w.source_id[-1]))if w.context.literal in rp.CONTEXTS else w for w in facts);alttruth=rp.teacher_inventory(queries,alt)
    base=registries(facts,queries);other=registries(alt,queries);rows=[]
    for q in queries:
        v,shared,proof=qualify(base,q);w,altshared,altproof=qualify(other,q);t=truth[q.source_id];matched=q.operation=='partner'and q.split!='negative'
        require((v.status=='observed'and q.source_status=='witnessed')==matched and (shared=='QUALIFIED')==matched,'proof gate mismatch')
        ids,_=codec.tokens(q.raw);target=t.get('response');teacher_ids=codec.tokens(target.encode())[0]if target else ();bound=[]
        if matched:
            spans=[dict(start=s.start,end=s.end,literal=s.literal,role=s.role,anchor=s.literal)for s in (q.cue,q.context)]
            actual,bpe_spans=codec.receipt(q.raw,spans);require(ids==actual and len(bpe_spans)==2,"exact disjoint observed BPE spans");bound=[asdict(x)for x in bpe_spans]
            require(v.address==w.address and v.proof!=w.proof and shared==altshared and proof!=altproof and target!=alttruth[q.source_id]['response'] and target.encode()not in q.raw,'counterfactual query/slot invariant')
            require(not any(tuple(ids[i:i+len(teacher_ids)])==tuple(teacher_ids)for i in range(len(ids)-len(teacher_ids)+1)),'complete teacher token sequence leaked')
        rows.append(dict(source_id=q.source_id,split=q.split,stable_key=q.key,fact_slot=(q.key,q.context.literal,q.operation),orange_status=v.status,shared_status=shared,orange_fact_digest=v.address.digest if matched else None,shared_proof=proof,alt_shared_proof=altproof,proof_changed=matched and proof!=altproof,counterfactual_same_orange_fact_slot=matched and v.address==w.address,teacher_response_changed=matched and target!=alttruth[q.source_id].get('response'),query_ids=list(ids),bpe_spans=bound))
    # Revoke exactly one independent source of A. Both preissued permits
    # expire on source epoch change; only untouched B may obtain a fresh one.
    a,f,reg,qr=base;qa=next(q for q in queries if q.source_id=='train-0-0-giver-0');qb=next(q for q in queries if q.source_id=='train-1-0-giver-0')
    require(qa.key==qb.key and qa.context.literal!=qb.context.literal,'cross-context stable key')
    _,pa=f.qualify(reg,*qr[qa.source_id],qa.operation);_,pb=f.qualify(reg,*qr[qb.source_id],qb.operation)
    require(pa is not None and pb is not None,'pre-revocation permits')
    w=next(w for w in facts if w.context.literal==qa.context.literal and w.giver.literal==qa.cue.literal)
    f.sources.revoke(literal(w.source_id,0,w.raw,w.context,'place').occurrence_id)
    old_a=f.current(pa,reg,*qr[qa.source_id],qa.operation);old_b=f.current(pb,reg,*qr[qb.source_id],qb.operation)
    require(not old_a and not old_b,'stale proof accepted')
    values=(w.giver.literal,w.context.literal,w.receiver.literal);occ=h(json.dumps(values,separators=(',',':')).encode())
    a.core.observe(Evidence(scope(qa),'orange-revoke-shared-A',occ,w.source_id,w.group,0,'retract'))
    va,sa,_=qualify(base,qa);vb,sb,_=qualify(base,qb)
    require(va.status=='insufficient_evidence'and sa=='INSUFFICIENT'and vb.status=='observed'and sb=='QUALIFIED','independent sibling slot not retained')
    lifecycle=dict(revoked_source=w.source_id,stable_key=qa.key,old_permits_invalidated=2,revoked_slot=dict(orange=va.status,shared=sa),unaffected_slot=dict(orange=vb.status,shared=sb))
    for e in (base,other):e[1].close()
    return dict(lifecycle=lifecycle,schema='orange-shared-source-compat-v1',shared_commit='7f2f63349d0a348148ecf42826e6daf2cab6f6e3',source_pins=actual,panel_sha=rp.audit()['source_sha256'],source_rows=len(rows),qualified_bpe_spans=sum(len(x["bpe_spans"])for x in rows),known_direct=sum(x['shared_status']=='QUALIFIED'for x in rows),refused=sum(x['shared_status']!='QUALIFIED'for x in rows),unchanged_slot_changed_evidence=sum(x['proof_changed']and x['counterfactual_same_orange_fact_slot']and x['teacher_response_changed']for x in rows),rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args();print(json.dumps(main(a.assets),indent=2,ensure_ascii=False))
