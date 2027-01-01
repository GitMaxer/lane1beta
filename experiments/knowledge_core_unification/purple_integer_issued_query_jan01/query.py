"""Bound-complete streamed batch query, all hidden scores / finalist source proofs."""
from dataclasses import dataclass,field
from hashlib import sha256
from collections import defaultdict
from time import perf_counter
from ..hkb.contract import encode,require
from ..hkb.content_search import distance
from ..purple_hkb_complete_issuance_jan01.interval import error_bound
from ..purple_hkb_public_interface_jan01.interface import ProposalFrame
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from .certificate import validate_issue,certified_decode,proof
@dataclass(frozen=True)
class Request:
    routes:tuple
    top_k:int=4
    max_pages:int=64
    min_coverage:float=.5
    min_margin:float=.01
    max_score:float=.4
    level_weight:float=.5
    def __post_init__(self):
        require(type(self.routes)is tuple and 1<=len(self.routes)<=16 and all(type(r)is Route for r in self.routes),'typed routes')
        require(type(self.top_k)is int and 1<=self.top_k<=16 and type(self.max_pages)is int and 1<=self.max_pages<=256,'bounded query')
        require(all(type(x)in (int,float)and 0<=x<=1 for x in (self.min_coverage,self.min_margin,self.max_score,self.level_weight)),'bounded metric')
    def wire(self):return (tuple(r.wire()for r in self.routes),self.top_k,self.max_pages,self.min_coverage,self.min_margin,self.max_score,self.level_weight)
@dataclass(frozen=True)
class Batch:
    frames:tuple
    stats:dict
    execution_permitted:bool=field(default=False,init=False)

def frame(x,q,status,routes=(),selected=None,count=0):
    req=sha256(encode([*q.wire(),x.epoch,x.source_seal,x.generation])).hexdigest()
    return ProposalFrame(x.memory.owner._owner.namespace,x.epoch,x.generation,x.source_seal,req,status,tuple(routes),selected,count,error_bound(q.level_weight))
def proposal_batch(x,requests,cache=None,certificate=None,*,work_cap=4<<20):
    require(type(requests)is tuple and 1<=len(requests)<=8 and all(type(q)is Request for q in requests)and sum(len(q.routes)for q in requests)<=32 and type(work_cap)is int and 0<work_cap<=32<<20,'bounded batch')
    t=perf_counter();stats=dict(decoded_pages=0,source_fact_reads=0,eligible_scores=0,peak_work=0,displayed=0,hidden=0,proof_mode='selective'if certificate is not None else'all')
    def done(status):
        stats['ms']=(perf_counter()-t)*1e3
        return Batch(tuple(frame(x,q,status)for q in requests),stats)
    if not x.current():return done('stale_or_pending')
    try:
        inv=validate_issue(x,already_current=True)
        if certificate is not None:require(certificate.matches(x),'stale content certificate')
        # All eligible competitor keys originate in authoritative directory.
        # Page layout cannot hide one; complete descriptor audit above.
        m=x.memory;out={};union=defaultdict(list);counts=defaultdict(int);considered=defaultdict(set);top={};limits={};maxfacets=defaultdict(int);by_prefix=defaultdict(list)
        for k,(mask,_)in inv.items():by_prefix[k[:5]+(k[6],)].append((k,int(mask,16)))
        for i,q in enumerate(requests):
            for j,r in enumerate(q.routes):
                tag=(i,j);roles=m.owner.roles.get(r.predicate)
                if not r.cue.rows or roles is None or (r.from_role,r.to_role)not in (roles,roles[::-1])or r.predicate not in m.predicates:
                    out[tag]=dict(status='unqualified',hits=(),eligible=0,candidate=None);continue
                prefix=(*r.location,r.predicate,r.from_role);top[tag]=[];limits[tag]=max(2,q.top_k)
                for k,mask in by_prefix.get(prefix+(r.to_role,),()):
                    overlap=(mask&r.cue.mask).bit_count()
                    if not overlap:continue
                    pid=m._index[k];considered[i].add(pid)
                    if overlap/len(r.cue.rows)>=q.min_coverage:union[pid].append((tag,k));counts[tag]+=1;maxfacets[tag]=max(maxfacets[tag],mask.bit_count())
        exceed={i for i,q in enumerate(requests)if len(considered[i])>q.max_pages}
        union={pid:[(tag,k)for tag,k in uses if tag[0]not in exceed]for pid,uses in union.items()}
        union={pid:uses for pid,uses in union.items()if uses}
        # Conservative temporary work bound: full descriptor inventory and
        # candidate references, bounded finalists and one decoded page.
        # No retained decoded field cache across calls.
        route_pairs=sum(len(v)for v in union.values())
        maxpage=max((sum(s.mask.bit_count()for s in x.pages[pid].slots)for pid in union),default=0)
        finalrows=sum(min(counts[tag],limits[tag])*maxfacets[tag]for tag in top if tag[0]not in exceed)
        modeled=len(inv)*640+route_pairs*256+(maxpage+finalrows)*320+sum(limits.values())*1024+16384
        stats['peak_work']=modeled
        if modeled>work_cap:return done('budget')
        checked=set();proofs={};scored=defaultdict(int);proofbytes=0
        for pid,uses in sorted(union.items()):
            p=x.pages[pid];fields=certified_decode(x,p,inv,cache,certificate);stats['decoded_pages']+=1
            slots={s.key:s for s in p.slots};score_cache={}
            for tag,k in uses:
                i,j=tag;r=requests[i].routes[j];q=requests[i];s=slots[k];f=fields[k]
                if certificate is None and k not in checked:
                    fact=proof(x,s,f);checked.add(k);stats['source_fact_reads']+=1
                    # Keep no all-competitor evidence packet cache. Only
                    # pins for a currently shortlisted item survive below.
                    pins=fact.evidence.pins
                    proofs[k]=pins;proofbytes+=len(encode(pins))
                    if modeled+proofbytes>work_cap:return done('budget')
                sk=(r.cue.rows,q.level_weight,k)
                if sk not in score_cache:score_cache[sk]=distance(r.cue,f,q.level_weight);stats['unique_metric_evaluations']=stats.get('unique_metric_evaluations',0)+1
                score,cov,n=score_cache[sk]
                require(score is not None and cov>=q.min_coverage and n>0,'candidate score/mask disagreement')
                hit=dict(address=k,distance=score,coverage=cov,support=n,proof=s.proof)
                if certificate is None:hit['pins']=proofs[k]
                top[tag].append((hit,s,f));top[tag].sort(key=lambda z:(z[0]['distance'],-z[0]['coverage'],z[0]['address']))
                del top[tag][limits[tag]:]
                scored[tag]+=1;stats['eligible_scores']+=1
        # Complete counts after scanning all eligible candidates; no score
        # pruning is used. Even hidden candidates influenced runner margin.
        require(all(scored[tag]==counts[tag]for tag in top if tag[0]not in exceed),'hidden competitor omitted')
        # Finalist actual proof after all scores, at top_k or top2 runner
        # even if runner not displayed. Exact same source pin checks.
        finalist={}
        if certificate is not None:
            for tag,items in top.items():
                if tag[0]in exceed:continue
                for hit,s,f in items:
                    k=s.key
                    if k not in finalist:
                        fact=proof(x,s,f);finalist[k]=fact.evidence.pins;stats['source_fact_reads']+=1;proofbytes+=len(encode(fact.evidence.pins))
                        if modeled+proofbytes>work_cap:return done('budget')
                    hit['pins']=finalist[k]
        stats['displayed']=sum(min(len(v),requests[tag[0]].top_k)for tag,v in top.items()if tag[0]not in exceed)
        stats['hidden']=stats['eligible_scores']-stats['displayed']
        require(proofbytes==sum(len(encode(z))for z in (finalist.values()if certificate is not None else proofs.values())),'proof accounting')
        stats['peak_work']+=proofbytes
        if stats['peak_work']>work_cap:return done('budget')
        frames=[]
        for i,q in enumerate(requests):
            if i in exceed:frames.append(frame(x,q,'budget'));continue
            candidates=[];uncertain=False;rr=[];e=error_bound(q.level_weight)
            for j,_ in enumerate(q.routes):
                tag=(i,j)
                if tag in out:rr.append(out[tag]);continue
                items=top[tag];hits=[h for h,_,_ in items];status='unknown';selected=None
                if hits:
                    best=hits[0]['distance'];gap=hits[1]['distance']-best if len(hits)>1 else float('inf')
                    if best-e<=q.max_score<best+e:status='numerical_abstain'
                    elif best>q.max_score:status='distance_abstain'
                    elif gap<=max(q.min_margin,1e-8):status='ambiguous'
                    elif gap<=max(q.min_margin,1e-8)+2*e:status='numerical_abstain'
                    else:status='candidate_only';selected=hits[0]['address'];candidates.append((j,selected))
                if status in ('ambiguous','numerical_abstain'):uncertain=True
                rr.append(dict(status=status,hits=tuple(hits[:q.top_k]),eligible=counts[tag],candidate=selected))
            if any(r['status']=='unqualified'for r in rr):status='unqualified'
            elif uncertain or len(candidates)>1:status='ambiguous'
            elif len(candidates)==1:status='candidate_only'
            elif all(r['status']=='unknown'for r in rr):status='unknown'
            else:status='distance_abstain'
            frames.append(frame(x,q,status,rr,candidates[0]if status=='candidate_only'else None,len(considered[i])))
        if not x.current()or certificate is not None and not certificate.matches(x):return done('stale_or_pending')
        stats['ms']=(perf_counter()-t)*1e3;return Batch(tuple(frames),stats)
    except (ValueError,TypeError,AttributeError,OverflowError):return done('interference')
