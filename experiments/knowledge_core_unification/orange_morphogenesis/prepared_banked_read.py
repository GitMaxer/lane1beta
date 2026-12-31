"""M34 detached immutable compiled batch snapshot of a banked read.
Verify full source/Theta generation at issue, once per batch reverify snapshot.
Caller must supply independently trusted CURRENT owner and cue pins on each
read; a snapshot is not a revocation channel. Preserve exact ordered terms,
source receipts, gate/margin/veto decisions. No approximate vector search.
"""
from dataclasses import dataclass,field
import numpy as np
from .intervention_geometry import _pin,Prediction
from .cue_intervention import _supported,_cue
from .banked_cue import BankedCue
from .orthogonal_revision import OrthogonalOwner

@dataclass(frozen=True)
class PreparedRead:
    owner_pin:str
    cue_pin:str
    width:int
    banks:tuple
    vetoes:tuple
    atoms:tuple
    aliases:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('prepared-banked-read.v1',self.owner_pin,self.cue_pin,self.width,self.banks,self.vetoes,self.atoms,self.aliases))
    def current(self):return self._seal==self.digest()
    def read_many(self,queries,*,expected_owner,expected_cue,expected_plan):
        if type(queries)is not tuple or not 1<=len(queries)<=4096:raise ValueError('bounded read batch')
        actual=self.digest()
        if self._seal!=actual or actual!=expected_plan or expected_owner!=self.owner_pin or expected_cue!=self.cue_pin:return tuple(Prediction('foreign_generation',None) for _ in queries)
        banks=[]
        for anchors,gates,evidence in self.banks:
            keys=tuple(k for k,v in anchors);mat=np.asarray([v for k,v in anchors]);banks.append((keys,mat,dict(gates),evidence))
        vetoes=tuple(np.asarray(v) for v in self.vetoes);atoms={i:np.asarray(v) for i,v in self.atoms};aliases={k:(terms,pins) for k,terms,pins in self.aliases};out=[]
        def choice(p):
            q=_cue(p)
            if any(float(v@q)>=.99 for v in vetoes):return None
            choices=[]
            for keys,mat,gates,evidence in banks:
                if not keys:continue
                scores=mat@q;order=np.argsort(-scores,kind='stable');i=int(order[0]);k=keys[i]
                if len(order)>1 and scores[i]-scores[order[1]]<.08:continue
                t=gates.get(k)
                if t is not None and scores[i]>=t:choices.append((k,evidence))
            return choices[0] if len(choices)==1 else None
        for points in queries:
            if type(points)is not tuple or not 1<=len(points)<=8:raise ValueError('bounded numeric cue matrix')
            choices=[choice(p) for p in points]
            if any(c is None for c in choices) or any(c[0] not in aliases for c in choices if c is not None):out.append(Prediction('unknown',None));continue
            v=np.zeros(self.width);pins=set()
            for key,bank_evidence in choices:
                terms,evidence=aliases[key];pins.update(bank_evidence);pins.update(evidence)
                for atom,sign,mag in terms:v+=atoms[atom]*sign*mag
            out.append(Prediction('candidate',tuple(map(float,v)),tuple(sorted(pins))))
        return tuple(out)


def prepare(owner,stack,*,expected_owner,expected_cue):
    if not _supported(owner) or not owner.current() or owner.digest()!=expected_owner or type(stack)is not BankedCue or not stack.current() or stack.digest()!=expected_cue or stack.owner_pin!=expected_owner:raise ValueError('trusted current owner and cue')
    banks=tuple((b.anchors,b.gates,b.evidence) for b in stack.banks);vetoes=tuple(v for v,p in stack.vetoes)
    if type(owner)is OrthogonalOwner:
        atoms={a.identity:a for a in owner.active_atoms()};data=tuple((i,a.vector) for i,a in atoms.items());aliases=[]
        for b in owner.active_aliases():
            terms=tuple((i,c,1.) for i,c in b.terms);pins=set(b.evidence);todo=[i for i,c in b.terms];seen=set()
            while todo:
                i=todo.pop()
                if i in seen:continue
                seen.add(i);a=atoms[i];pins.update(a.evidence);todo.extend(a.parents)
            aliases.append((b.key,terms,tuple(sorted(pins))))
    else:
        atoms={a.identity:a for a in owner.active_axes()};data=tuple((i,a.direction) for i,a in atoms.items());aliases=[]
        for b in owner.active_aliases():aliases.append((b.key,((b.axis,b.sign,b.magnitude),),tuple(sorted(set(b.evidence+atoms[b.axis].evidence)))))
    plan=PreparedRead(expected_owner,expected_cue,owner.width,banks,vetoes,data,tuple(aliases));object.__setattr__(plan,'_seal',plan.digest());return plan
