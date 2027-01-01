"""Read only immutable, source-completely issued M; materialize live proof
for displayed candidates, not every discarded competitor.

The caller selects a trusted local concrete Gate. No external cryptographic
proof, arbitrary mutable Python/reflection protection or reduced issuance
validation. Every candidate (including hidden ones) is scored from one exact
issued M generation whose entire source inventory and values were checked at
admission. New source epoch, stale/out-of-band source, altered page pin or
missing directory invalidates the session; no page/field can be omitted by a
caller-supplied result. Displayed source receipts are live-checked each query.
"""
from dataclasses import dataclass
from hashlib import sha256
from ..hkb.contract import encode,require
from ..hkb.content_search import distance
from ..hkb.joint import factual
from ..hkb.superposition import Slot,_probe
from ..hkb.compact_batch import factor_decode
from ..purple_hkb_public_interface_jan01.interface import BodyInterface,ProposalFrame
from ..purple_hkb_complete_issuance_jan01.complete import _blocks,_same_field
from ..purple_hkb_complete_issuance_jan01.interval import error_bound
from ..purple_hkb_delta_issuance_jan01.issuance import Gate,page_seal
from ..purple_hkb_delta_issuance_jan01.directory import lookup,descriptor,seal
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
from ..purple_compact_sole_jan01.carrier import page_valid
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_hkb_unified_carrier_jan01.bridge import state,bounded_policy

@dataclass(frozen=True)
class Metrics:
    eligible_scores:int
    pages_checked:int
    displayed_source_reads:int
    admitted_inventory:int
    retained_top_hits:int

class Session:
    def __init__(self,body):
        require(type(body)in(BodyInterface,CompactGate,PersistentCompactGate),'trusted concrete body');g=body.gate if type(body)is BodyInterface else body
        require(type(g)in(Gate,CompactGate,PersistentCompactGate) and g.issued.current(),'current actual complete issuance')
        self.body=body;self.g=g;self.issued=g.issued;self.m=self.issued.memory;self.owner=g.owner;self.compact=type(g)in(CompactGate,PersistentCompactGate)
        self.pages=self.issued.pages;self.root=self.issued.root;self.pin=state(body);self._pins=tuple((id(p),p,g._page_pins[id(p)][1])for p in self.pages)
        # Every admitted directory record present exactly once; this audit is
        # over immutable source descriptors, not a reconstruction of fields.
        ss=[s for p in self.pages for s in p.slots]
        require(len(ss)==self.issued.count==len({s.key for s in ss}) and all(lookup(self.root,s.key)==descriptor(s)for s in ss),'complete issued source inventory')
        require(self.current(),'changed issued source')
    def current(self):
        try:
            g=self.g;i=self.issued
            if not ((self.body.gate if type(self.body)is BodyInterface else self.body)is g and g.issued is i and i.current() and i.memory is self.m and i.root is self.root and g._source_root is self.root and i.pages is self.pages and state(self.body)==self.pin and len(g._page_pins)==len(self._pins)):return False
            return all(g._page_pins.get(k,(None,None))[0]is p and g._page_pins[k][1]==h and (page_valid(p,self.owner,self.m.policy)and p.seal==h if self.compact else page_seal(p)==h)for k,p,h in self._pins)
        except (ValueError,TypeError,AttributeError,KeyError):return False
    def propose(self,routes,**kwargs):
        require(self.current(),'stale issued search session');p=bounded_policy(kwargs);top_k,max_pages=p['top_k'],p['max_pages'];min_coverage,min_margin,max_score,level_weight=(p[k]for k in ('min_coverage','min_margin','max_score','level_weight'))
        require(type(routes)is tuple and 1<=len(routes)<=16 and all(type(r)is Route for r in routes),'typed routes');epoch,gen,pin=self.pin;m=self.m;owner=self.owner;e=error_bound(level_weight)
        req=sha256(encode([tuple(r.wire()for r in routes),top_k,max_pages,min_coverage,min_margin,max_score,level_weight,epoch,pin,gen])).hexdigest()
        scored=0;reads=0;count=0;groups={};sizes={}
        def finish(status,out=(),selected=None,count=0):
            require(self.current(),'source changed during issued search')
            return ProposalFrame(owner._owner.namespace,epoch,gen,pin,req,status,tuple(out),selected,count,e),Metrics(scored,count,reads,self.issued.count,sum(len(v)for v in groups.values()))
        out=[None]*len(routes);union={}
        for ri,r in enumerate(routes):
            roles=owner.roles.get(r.predicate)
            if not r.cue.rows or roles is None or (r.from_role,r.to_role)not in (roles,roles[::-1])or r.predicate not in m.predicates:
                out[ri]=dict(status='unqualified',hits=(),eligible=0,candidate=None);continue
            groups[ri]=[];sizes[ri]=0;prefix=(*r.location,r.predicate,r.from_role)
            for i,page in enumerate(self.pages):
                overlaps=[s for s in page.slots if s.key[:5]==prefix and s.key[6]==r.to_role and s.mask&r.cue.mask]
                if overlaps:
                    union.setdefault(i,{})[ri]=[s for s in overlaps if (s.mask&r.cue.mask).bit_count()/len(r.cue.rows)>=min_coverage]
                    if len(union)>max_pages:return finish('budget')
        # No source field read here: complete admission checked all competitors,
        # immutable pinned page bytes decode the same values. We retain only
        # numeric field refs for this query, never a new persistent flat M.
        keep=max(top_k,2)
        for i,rs in sorted(union.items()):
            if not any(rs.values()):continue
            page=self.pages[i];decoded=factor_decode(page,None) if self.compact else page.unbind(m.seed)
            if type(decoded)is not dict or set(decoded)!={s.key for s in page.slots}:return finish('interference')
            for ri,slots in rs.items():
                for slot in slots:
                    field=decoded[slot.key]
                    if field.mask!=slot.mask or lookup(self.root,slot.key)!=descriptor(slot):return finish('interference')
                    score,coverage,n=distance(routes[ri].cue,field,level_weight);scored+=1
                    sizes[ri]+=1
                    groups[ri].append((dict(address=slot.key,distance=score,coverage=coverage,support=n,proof=slot.proof),slot,field))
                    groups[ri].sort(key=lambda row:(row[0]['distance'],-row[0]['coverage'],row[0]['address']))
                    if len(groups[ri])>keep:groups[ri].pop()
        candidates=[];uncertain=False;proofs={}
        for ri,hits in groups.items():
            status='unknown';selected=None
            if hits:
                best=hits[0][0]['distance'];gap=hits[1][0]['distance']-best if len(hits)>1 else float('inf')
                if best-e<=max_score<best+e:status='numerical_abstain'
                elif best>max_score:status='distance_abstain'
                elif gap<=max(min_margin,1e-8):status='ambiguous'
                elif gap<=max(min_margin,1e-8)+2*e:status='numerical_abstain'
                else:status='candidate_only';selected=hits[0][0]['address'];candidates.append((ri,selected))
            if status in ('ambiguous','numerical_abstain'):uncertain=True
            shown=[]
            for h,slot,field in hits[:top_k]:
                k=h['address']
                if k not in proofs:
                    f=factual(owner,_probe(k));reads+=1
                    if f.evidence.status!='observed' or not f.paired.rows or Slot.from_facts(k,f)!=slot or not _same_field(field,f.paired):return finish('interference')
                    proofs[k]=f.evidence.pins
                shown.append(h|{'pins':proofs[k]})
            out[ri]=dict(status=status,hits=tuple(shown),eligible=sizes[ri],candidate=selected)
        if any(o['status']=='unqualified'for o in out):status='unqualified'
        elif uncertain or len(candidates)>1:status='ambiguous'
        elif len(candidates)==1:status='candidate_only'
        elif all(o['status']=='unknown'for o in out):status='unknown'
        else:status='distance_abstain'
        return finish(status,out,candidates[0]if status=='candidate_only'else None,len(union))
