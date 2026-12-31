"""Transactional HKB/Atlas + distributed concept law memory, research only.
Theta stores fixed unitary facet keys; M learns elementwise role binding
from actual HKB external witness packets, separate from Atlas authority.
"""
from dataclasses import dataclass
from itertools import combinations,product
from hashlib import sha256
import json
import numpy as np
from ..vsa2_stage3.distributed import freeze,hashparts
from ..schema import LABELS,INDEX

HKB_PIN='2bdd5ce40b32da921e18af34a8faabc1713b65fd'
ROOTS=np.exp(2j*np.pi*np.arange(3)/3)
def phase(w):return complex(np.dot(w,ROOTS))
def bary(z):
    p=(1+2*np.real(z*np.conjugate(ROOTS)))/3
    if np.min(p)<-2e-5 or not np.isfinite(p).all():return None
    p=np.maximum(p,0);return tuple(map(float,p/p.sum()))
@dataclass(frozen=True)
class Basis:
    width:int
    keys:np.ndarray
    def __post_init__(self):
        a=np.asarray(self.keys)
        if self.width not in (256,512) or a.shape!=(64,self.width//2) or not np.isfinite(a).all() or not np.allclose(abs(a),1,atol=2e-6):
            raise ValueError('unitary keys and real width')
        object.__setattr__(self,'keys',freeze(a,'<c8'))
    @classmethod
    def create(cls,seed,width=256):
        if width not in (256,512):raise ValueError('real width')
        k=np.exp(1j*np.random.default_rng(seed).uniform(-np.pi,np.pi,(64,width//2)))
        return cls(width,freeze(k,'<c8'))
    @property
    def pin(self):return hashparts('hmce2.stage4.vsa',self.width,self.keys)
    def code(self,axis,w):return self.keys[axis]*phase(w)
    def bind(self,field,terms):
        out=np.ones(self.width//2,np.complex128)
        for i,s in terms:
            if i not in field:return None
            x=self.code(i,field[i]);out*=x if s==1 else x.conj()
        return out
    def decode(self,axis,h):
        return bary(np.mean(h*self.keys[axis].conj()))
@dataclass(frozen=True)
class Law:
    target:int
    factors:tuple
    operator:np.ndarray
    loss:float
    validation_loss:float
    pins:tuple
    @property
    def pin(self):return hashparts(self.target,self.factors,self.operator,self.loss,self.validation_loss,self.pins)

class JointMemory:
    """One exact pinned HKB owner. Stage both ledgers on a clone and only
    publish the new in-memory snapshot once receipts and all fits complete.
    Source groups/labels are declared controlled observations, not proof.
    No direct HMCE prediction is written to Atlas.
    """
    def __init__(self,body,basis):
        from ...hkb.body import KnowledgeBody
        if type(body) is not KnowledgeBody or json.loads(body.dumps())["actions"] or body.dumps()!=KnowledgeBody.loads(body.dumps()).dumps():
            raise ValueError('exact HKB body required')
        self.body=body;self.basis=basis;self.active={};self.laws={};self.blocked=()
        self._body_pin=sha256(body.dumps()).hexdigest()
        self.readonly=False
    @property
    def pin(self):
        return hashparts('hmce2.s4.joint',self.basis.pin,sha256(self.body.dumps()).hexdigest(),
                         tuple((k,tuple(l.pin for l in v)) for k,v in sorted(self.laws.items())),self.blocked)
    def _compile(self,active):
        from ...hkb.contract import Observation
        groups={}
        for raw,receipt in active.values():
            r=Observation.parse(raw,self.body.parameters)
            if r.present and r.partition is not None:
                key=r.chart_key
                groups.setdefault(key,{}).setdefault((r.event,r.partition),[]).append((r,receipt))
        result={};blocked=[]
        for key,events in sorted(groups.items()):
            # Preserve entire correlated before/after event; duplicate sources
            # or different groups witnessing same event are not new samples.
            rows=[];bad=False
            for event,rs in sorted(events.items()):
                variants={(r.left,r.right,r.before,r.after,r.before_levels,r.after_levels) for r,_ in rs}
                if len(variants)!=1:bad=True;break
                if len({r.group for r,_ in rs})<2:continue
                r=rs[0][0];rows.append((r.partition,dict(r.before),dict(r.after),tuple(sorted(p for _,p in rs))))
            if bad:blocked.append(key);continue
            f=[r for r in rows if r[0]=='fit'];v=[r for r in rows if r[0]=='validate']
            # No shared source group across learning and validation.
            if len(f)<6 or len(v)<6 or set(p[2] for r in f for p in r[3])&set(p[2] for r in v for p in r[3]):continue
            axes=sorted(set.intersection(*(set(r[1]) for r in f+v)))
            targets=sorted(set.intersection(*(set(r[2]) for r in f+v)))
            if len(axes)>16 or len(targets)>64:continue
            terms=[()]+[((i,s),) for i in axes for s in (-1,1)]
            terms.extend(tuple(zip(ij,ss)) for ij in combinations(axes,2) for ss in product((-1,1),repeat=2))
            laws=[]
            for target in targets:
                fy=np.stack([self.basis.code(target,row[2][target]) for row in f])
                vy=np.stack([self.basis.code(target,row[2][target]) for row in v])
                choices=[]
                for term in terms:
                    fx=np.stack([self.basis.bind(row[1],term) for row in f])
                    vx=np.stack([self.basis.bind(row[1],term) for row in v])
                    op=np.sum(fy*fx.conj(),axis=0)/(np.sum(abs(fx)**2,axis=0)+1e-8)
                    # Complexity-limited exact spherical binding hypothesis.
                    loss=float(np.mean(abs(fy-fx*op)**2));vloss=float(np.mean(abs(vy-vx*op)**2))
                    choices.append((loss,len(term),term,op,vloss))
                choices.sort(key=lambda t:(t[0],t[1],t[2]))
                loss,_,term,op,vloss=choices[0]
                # Refuse competing indistinguishable hypotheses; don't silently
                # select using held targets or validation here.
                if len(choices)>1 and choices[1][0]-loss<1e-6:continue
                if loss<=.015 and vloss<=.015:
                    laws.append(Law(target,term,freeze(op,'<c8'),loss,vloss,tuple(sorted(p for r in f+v for p in r[3]))))
            if laws:result[key]=tuple(laws)
        return result,tuple(blocked)
    def transact(self,adds=(),revokes=()):
        """All actual source events verified by HKB, revision CAS/receipt.
        If exception occurs, original body and M remain unchanged.
        """
        if self.readonly or sha256(self.body.dumps()).hexdigest()!=self._body_pin:return False
        from ...hkb.body import KnowledgeBody
        from ...hkb.contract import Observation
        staged=KnowledgeBody.loads(self.body.dumps());active=dict(self.active)
        try:
            for receipt in revokes:
                if type(receipt) is not tuple or receipt[0] not in active or active[receipt[0]][1]!=receipt:
                    raise ValueError('stale revocation')
                staged.revoke(receipt);del active[receipt[0]]
            for raw in adds:
                r=Observation.parse(raw,staged.parameters)
                prior=active.get(r.source)
                change=staged.write(raw,expected_prior=None if prior is None else prior[1][1])
                if change.operation!='write':raise ValueError('replay is not an acquisition')
                active[r.source]=(raw,change.receipt)
            laws,blocked=self._compile(active)
        except (ValueError,TypeError,KeyError):
            return False
        self.body,self.active,self.laws,self.blocked=staged,active,laws,blocked
        self._body_pin=sha256(staged.dumps()).hexdigest()
        return True
    def read(self,packet):
        if sha256(self.body.dumps()).hexdigest()!=self._body_pin:raise RuntimeError("HKB modified outside joint transaction")
        from ...hkb.alternatives import _parse
        from ...hkb.contract import Query,decode
        # The real HKB consumes the SAME source packet. It retains factual
        # authority, while HMCE2 reads its own distributed M.
        hkb=self.body.spatial_alternatives(packet)
        authority={b.identity:b.read.evidence.status for b in hkb.branches}
        parsed=_parse(packet);branches=[]
        for ident,(mass,dep,raw) in sorted(parsed.items()):
            q=Query.parse(raw);key=(q.scope,q.context,q.time,q.orientations[0].predicate)
            src=dict(q.micro);pred={};pins={}
            # Current shared fixture qualifies forward role direction only.
            role=q.orientations[0]
            supported=(self.body._direction(q,role) is None and (role.from_role,role.to_role)==tuple(self.body.roles.get(role.predicate,()))
                       and authority[ident] in ('unknown','observed'))
            # Unknown joint dependence => no product of two marginal soft cells.
            for law in self.laws.get(key,()) if supported and key not in self.blocked else ():
                if dep=='unknown' and sum(i in src and sum(w>0 for w in src[i])>1 for i,_ in law.factors)>1:continue
                z=self.basis.bind(src,law.factors)
                if z is None:continue
                p=self.basis.decode(law.target,z*law.operator)
                if p is not None:pred[law.target]=p;pins[law.target]=law.pins
            branches.append((ident,mass,pred,pins))
        common=set.intersection(*(set(b[2]) for b in branches))
        inf={LABELS[i]:tuple(sum(b[1]*b[2][i][j] for b in branches) for j in range(3)) for i in sorted(common)}
        # Keep actual HKB witnessed facts, separate from inference and masks.
        facts=tuple(dict(branch=b.identity,status=b.read.evidence.status,identity=b.read.evidence.identity,
                         facets=b.read.evidence.facets,pins=b.read.evidence.pins,intervals=b.read.evidence.intervals) for b in hkb.branches)
        return dict(memory=self.pin,theta=self.basis.pin,hmce_status='inferred' if inf else 'withheld',
                    hmce_inferred=inf,hmce_mask=sum(1<<INDEX[x] for x in inf),hmce_pins=tuple(sorted({p for b in branches for i in common for p in b[3][i]})),
                    hkb_status=hkb.status,hkb_inferred={r.facet:r.weights for r in hkb.predictions},facts=facts,
                    branch_masses=tuple((b[0],b[1]) for b in branches),execution_permitted=False)
    def bytes(self):
        return dict(hkb_journal=len(self.body.dumps()),hmce_operators=sum(l.operator.nbytes for v in self.laws.values() for l in v),
                    hmce_receipt_index=sum(len(json.dumps(l.pins,separators=(',',':')).encode()) for v in self.laws.values() for l in v),
                    theta_keys=self.basis.keys.nbytes)
