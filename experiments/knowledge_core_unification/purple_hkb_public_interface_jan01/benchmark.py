"""Matched source/query/write lifecycle across the three detached codecs."""
from time import perf_counter
from statistics import median
from hashlib import sha256
import json
import numpy as np
from .test_interface import boot,key,add
from .interface import Revoke
from ..hkb.bound_world import HOME
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..hkb.body import _receipt
from ..hkb.content_search import distance
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route


def flat(owner,route):
    p=(*route.location,route.predicate,route.from_role);hits=[]
    for prefix in sorted(owner._postings):
        if prefix[:5]!=p:continue
        k=prefix+(route.to_role,);f=factual(owner,_probe(k))
        if not f.paired.rows:continue
        v,c,n=distance(route.cue,f.paired)
        if v is not None and c>=.5:hits.append((v,-c,k))
    hits.sort()
    if not hits:return 'unknown',None
    if hits[0][0]>.4:return 'distance_abstain',None
    if len(hits)>1 and hits[1][0]-hits[0][0]<=.01:return 'ambiguous',None
    return 'candidate_only',hits[0][2]


def run():
    out=[]
    for seed in (18713,18717,18719):
      for codec in ('stock','hybrid','budget'):
        t=perf_counter();w,b=boot(codec,seed);cold=(perf_counter()-t)*1e3
        known=tuple(w.states);phases=[];old={};cue=factual(w.body,_probe(key('held-0'))).paired
        for stage in ('initial','add','revoke'):
          write_ms=None
          if stage=='add':t=perf_counter();change=b.write(add(w));write_ms=(perf_counter()-t)*1e3;assert change.status=='source_and_memory_current'
          if stage=='revoke':t=perf_counter();change=b.write((Revoke(_receipt(w.body._active['dup.red'][0])),));write_ms=(perf_counter()-t)*1e3;assert change.status=='source_and_memory_current'
          rows=[];read_ms=[];rr=(*known,'duplicate') if stage=='add' else known
          for who in rr:
            t=perf_counter();x=b.read(_probe(key(who)).wire());read_ms.append((perf_counter()-t)*1e3); assert x.factual['status']=='observed' and x.geometry['status']=='recovered'
            value=(x.geometry['levels'],x.geometry['relations'])
            if who in old:
                a,bv=old[who];c,dv=value;assert a==c and tuple(i for i,_ in bv)==tuple(i for i,_ in dv) and max(abs(np.asarray([p for _,p in bv])-np.asarray([p for _,p in dv])).ravel(),default=0)<=1e-8
            else:old[who]=value
            rows.append(who)
          neg=b.read(_probe((*('lab','nonexistent',7),'sense','agent','held-0','patient')).wire());assert neg.geometry['status']=='missing'
          props=[]
          for r in (Route(HOME,'sense','agent','patient',cue),Route(('lab','nonexistent',7),'sense','agent','patient',cue),Route(HOME,'sense','patient','agent',cue)):
            t=perf_counter();prop=b.propose((r,),top_k=1);ms=(perf_counter()-t)*1e3
            t=perf_counter();exact=flat(w.body,r);fms=(perf_counter()-t)*1e3
            actual=(prop.status,prop.selected[1] if prop.selected else None)
            assert actual==exact
            props.append(dict(status=prop.status,proposal_ms=ms,flat_ms=fms,proofs=len(prop.routes[0]['hits'])))
          phases.append(dict(stage=stage,positives=len(rows),unknown=1,old_preserved=len(known),write_ms=write_ms,read_median_ms=median(read_ms),proposals=props))
        out.append(dict(seed=seed,codec=codec,cold_ms=cold,phases=phases))
    return out

if __name__=='__main__':print(json.dumps(run(),indent=2))
