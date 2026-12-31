"""Private validated owner-view read, returns only immutable cohort samples.
No mutable cached body escapes. Verify canonical active packet provenance,
including parsed row payload, before trusting typed posterior counts.
"""
import json
from hashlib import sha256
from ..hkb.contract import Observation,Query,encode,require
from ..hkb.body import _receipt
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_hypergraph.hypergraph import _observations_on_body
from ..blue_wave17_hypergraph.benchmark import FACETS

def read(owner,cohorts):
    require(type(owner)is ExperienceCore and type(cohorts)is tuple,'canonical owner')
    gen=owner.digest();blob=owner.snapshot();payload=json.loads(blob)['payload']
    _,body,_,scope,_=owner._active();require(scope==payload['scope'],'cached scope')
    # Reconstruct the active raw-packet index without replaying Atlas geometry.
    raw={}
    for op,data in payload['hkb']['actions']:
        if op=='write':raw[data['source']]=data
        elif op=='revoke':raw.pop(data[0],None)
        else:raise ValueError('unknown journal action')
    require(set(raw)==set(body._active),'canonical active source roster')
    # Verify a derived parsed row and its pin, not merely a journal digest.
    # This rejects a corrupt cached row which kept its original receipt.
    for sid,data in raw.items():
        pin,r=body._active[sid];packet=encode(data)
        require(_receipt(pin)[:4]==(sid,data['revision'],data['group'],sha256(packet).hexdigest()) and r==Observation.parse(packet,body.parameters),'cached source row diverged from canonical packet')
    require(body.dumps()==encode(payload['hkb']),'cached body journal identity')
    parsed=[];ids=set();groups=set();locs=[]
    for fq,tq,gq in cohorts:
        parts=tuple(tuple(_observations_on_body(body,scope,q,FACETS,part))for q,part in ((fq,'fit'),(tq,'validate'),(gq,'validate')))
        require(min(map(len,parts))>=24,'independent minima')
        loc=parts[0][0].location;require(loc not in locs and all(r.location==loc for part in parts for r in part),'unique actual context chart')
        locs.append(loc)
        for part in parts:
            for r in part:
                require(r.entity not in ids and not groups.intersection(r.groups),'independent sources')
                ids.add(r.entity);groups.update(r.groups)
    # No externally visible cached object, no canonical source mutation.
        parsed.append(parts)
    require(owner.digest()==gen and owner.snapshot()==blob and body.dumps()==encode(payload['hkb']),'stable source')
    pin=sha256(encode([(r.entity,r.pins)for p in parsed for part in p for r in part])).hexdigest()
    return tuple(parsed),tuple(locs),pin
