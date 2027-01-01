"""Research read/proposal adapter pinned to the existing sole CompactIssued.
No alternate source authority or source mutation API.
"""
from collections import defaultdict
from hashlib import sha256
from ..hkb.contract import encode,require
from ..hkb.affine_capacity import _valid_key
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from ..hkb.content_search import distance
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_complete_issuance_jan01.interval import error_bound
from ..purple_hkb_delta_issuance_jan01.directory import lookup,descriptor,seal
from ..purple_hkb_public_interface_jan01.interface import ProposalFrame
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_compact_sole_jan01.gate import CompactGate,CompactIssued
from ..purple_compact_sole_jan01.carrier import page_valid
from .walsh import WalshCache,walsh_decode

class WalshSession:
    def __init__(self,issued,cache):
        require(type(issued)is CompactIssued and type(issued.gate)is CompactGate and issued.current()and type(cache)is WalshCache,'qualified sole compact issuance')
        self.issued=issued;self.cache=cache
    def current(self):return self.issued.current()and self.issued.gate.issued is self.issued
    def _decode(self,page):
        m=self.issued.memory
        return walsh_decode(page,self.cache)if page_valid(page,m.owner,m.policy)else None
    def read_batch(self,keys):
        require(type(keys)is tuple and 0<len(keys)<=256,'bounded Walsh batch')
        if not self.current():return tuple(('stale_or_pending',None)for _ in keys)
        m=self.issued.memory;owner=m.owner;out=[('missing',None)for _ in keys];groups=defaultdict(list)
        for i,k in enumerate(keys):
            if _valid_key(k):
                pid=m._index.get(k)
                if pid is not None:groups[pid].append((i,k))
        for pid,uses in groups.items():
            p=m.pages[pid];decoded=self._decode(p)
            if decoded is None:
                for i,k in uses:out[i]=('interference',None)
                continue
            slots={s.key:s for s in p.slots};checked={}
            for i,k in uses:
                if k not in checked:
                    f=factual(owner,_probe(k));slot=slots.get(k)
                    ok=slot is not None and f.evidence.status=='observed'and f.paired.rows and descriptor(slot)==lookup(self.issued.root,k)and Slot.from_facts(k,f)==slot and k in decoded and _same_field(decoded[k],f.paired)
                    checked[k]=('recovered',decoded[k])if ok else ('interference',None)
                out[i]=checked[k]
        return tuple(out)if self.current()else tuple(('stale_or_pending',None)for _ in keys)
    def propose(self,routes,*,top_k=4,max_pages=64,min_coverage=.5,min_margin=.01,max_score=.4,level_weight=.5):
        require(type(routes)is tuple and 1<=len(routes)<=16 and all(type(r)is Route for r in routes),'typed routes')
        require(type(top_k)is int and 1<=top_k<=16 and type(max_pages)is int and 1<=max_pages<=256,'bounded query')
        require(all(type(x)in (int,float)and 0<=x<=1 for x in (min_coverage,min_margin,max_score,level_weight)),'bounded metric')
        m=self.issued.memory;owner=m.owner;epoch=self.issued.epoch;gen=self.issued.generation;pin=self.issued.source_seal
        req=sha256(encode([tuple(r.wire()for r in routes),top_k,max_pages,min_coverage,min_margin,max_score,level_weight,epoch,pin,gen])).hexdigest();e=error_bound(level_weight)
        def finish(status,out=(),selected=None,count=0):return ProposalFrame(owner._owner.namespace,epoch,gen,pin,req,status,tuple(out),selected,count,e)
        if not self.current():return finish('stale_or_pending')
        groups={};out=[None]*len(routes);union={}
        for ri,r in enumerate(routes):
            roles=owner.roles.get(r.predicate)
            if not r.cue.rows or roles is None or (r.from_role,r.to_role)not in (roles,roles[::-1])or r.predicate not in m.predicates:
                out[ri]=dict(status='unqualified',hits=(),eligible=0,candidate=None);continue
            groups[ri]=[];prefix=(*r.location,r.predicate,r.from_role)
            for i,p in enumerate(m.pages):
                overlaps=[s for s in p.slots if s.key[:5]==prefix and s.key[6]==r.to_role and s.mask&r.cue.mask]
                if overlaps:
                    union.setdefault(i,{})[ri]=[s for s in overlaps if (s.mask&r.cue.mask).bit_count()/len(r.cue.rows)>=min_coverage]
                    if len(union)>max_pages:return finish('budget')
        for i,rows in sorted(union.items()):
            if not any(rows.values()):continue
            p=m.pages[i];decoded=self._decode(p)
            if decoded is None:return finish('interference')
            checked={}
            for ri,slots in rows.items():
                for slot in slots:
                    if slot.key not in checked:
                        f=factual(owner,_probe(slot.key))
                        if not f.paired.rows or f.evidence.status!='observed'or Slot.from_facts(slot.key,f)!=slot or descriptor(slot)!=lookup(self.issued.root,slot.key)or not _same_field(decoded[slot.key],f.paired):return finish('interference')
                        checked[slot.key]=f
                    score,coverage,n=distance(routes[ri].cue,decoded[slot.key],level_weight)
                    groups[ri].append(dict(address=slot.key,distance=score,coverage=coverage,support=n,pins=checked[slot.key].evidence.pins,proof=slot.proof))
        candidates=[];uncertain=False
        for ri,hits in groups.items():
            hits.sort(key=lambda h:(h['distance'],-h['coverage'],h['address']));status='unknown';selected=None
            if hits:
                best=hits[0]['distance'];gap=hits[1]['distance']-best if len(hits)>1 else float('inf')
                if best-e<=max_score<best+e:status='numerical_abstain'
                elif best>max_score:status='distance_abstain'
                elif gap<=max(min_margin,1e-8):status='ambiguous'
                elif gap<=max(min_margin,1e-8)+2*e:status='numerical_abstain'
                else:status='candidate_only';selected=hits[0]['address'];candidates.append((ri,selected))
            if status in ('ambiguous','numerical_abstain'):uncertain=True
            out[ri]=dict(status=status,hits=tuple(hits[:top_k]),eligible=len(hits),candidate=selected)
        if not self.current():return finish('stale_or_pending')
        if any(o['status']=='unqualified'for o in out):status='unqualified'
        elif uncertain or len(candidates)>1:status='ambiguous'
        elif len(candidates)==1:status='candidate_only'
        elif all(o['status']=='unknown'for o in out):status='unknown'
        else:status='distance_abstain'
        return finish(status,out,candidates[0]if status=='candidate_only'else None,len(union))
