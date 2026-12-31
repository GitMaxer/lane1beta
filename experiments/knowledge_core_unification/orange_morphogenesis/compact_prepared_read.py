"""M36 intern proof receipt strings once and represent each proof by a hex
bitset. Union exact, sorted receipt reconstruction identical to M34. Snapshot
seal binds full table and masks; current owner/cue receipts still mandatory.
"""
from dataclasses import dataclass,field
import numpy as np
from .intervention_geometry import _pin,Prediction
from .cue_intervention import _cue
from .prepared_banked_read import PreparedRead,prepare

@dataclass(frozen=True)
class CompactRead:
    owner_pin:str
    cue_pin:str
    width:int
    pins:tuple
    banks:tuple
    vetoes:tuple
    atoms:tuple
    aliases:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('compact-prepared-banked-read.v1',self.owner_pin,self.cue_pin,self.width,self.pins,self.banks,self.vetoes,self.atoms,self.aliases))
    def current(self):return self._seal==self.digest()
    def read_many(self,queries,*,expected_owner,expected_cue,expected_plan):
        if type(queries)is not tuple or not 1<=len(queries)<=4096:raise ValueError('bounded read batch')
        actual=self.digest()
        if self._seal!=actual or actual!=expected_plan or expected_owner!=self.owner_pin or expected_cue!=self.cue_pin:return tuple(Prediction('foreign_generation',None) for _ in queries)
        banks=[]
        for anchors,gates,bits in self.banks:
            keys=tuple(k for k,v in anchors);mat=np.asarray([v for k,v in anchors]);banks.append((keys,mat,dict(gates),int(bits,16)))
        vetoes=tuple(np.asarray(v) for v in self.vetoes);atoms={i:np.asarray(v) for i,v in self.atoms};aliases={k:(terms,int(bits,16)) for k,terms,bits in self.aliases};out=[]
        def choice(p):
            q=_cue(p)
            if any(float(v@q)>=.99 for v in vetoes):return None
            choices=[]
            for keys,mat,gates,bits in banks:
                if not keys:continue
                scores=mat@q;order=np.argsort(-scores,kind='stable');i=int(order[0]);k=keys[i]
                if len(order)>1 and scores[i]-scores[order[1]]<.08:continue
                t=gates.get(k)
                if t is not None and scores[i]>=t:choices.append((k,bits))
            return choices[0] if len(choices)==1 else None
        def decode(mask):
            # Enumerate selected bits in sorted receipt-index order. No
            # probabilistic membership or digest-only proof replacement.
            result=[]
            while mask:
                low=mask&-mask;i=low.bit_length()-1;result.append(self.pins[i]);mask^=low
            return tuple(result)
        for points in queries:
            if type(points)is not tuple or not 1<=len(points)<=8:raise ValueError('bounded numeric cue matrix')
            choices=[choice(p) for p in points]
            if any(c is None for c in choices) or any(c[0] not in aliases for c in choices if c is not None):out.append(Prediction('unknown',None));continue
            v=np.zeros(self.width);mask=0
            for key,bank_mask in choices:
                terms,alias_mask=aliases[key];mask|=bank_mask|alias_mask
                for atom,sign,mag in terms:v+=atoms[atom]*sign*mag
            out.append(Prediction('candidate',tuple(map(float,v)),decode(mask)))
        return tuple(out)


def compact(prepared,*,expected_plan,expected_owner,expected_cue):
    if type(prepared)is not PreparedRead or not prepared.current() or prepared.digest()!=expected_plan or prepared.owner_pin!=expected_owner or prepared.cue_pin!=expected_cue:raise ValueError('trusted prepared plan')
    pins=tuple(sorted({p for a,g,e in prepared.banks for p in e}|{p for k,t,e in prepared.aliases for p in e}));index={p:i for i,p in enumerate(pins)}
    def mask(values):
        bits=0
        for p in values:bits|=1<<index[p]
        return format(bits,'x')
    banks=tuple((a,g,mask(e)) for a,g,e in prepared.banks);aliases=tuple((k,t,mask(e)) for k,t,e in prepared.aliases);plan=CompactRead(expected_owner,expected_cue,prepared.width,pins,banks,prepared.vetoes,prepared.atoms,aliases)
    object.__setattr__(plan,'_seal',plan.digest());return plan


def prepare_compact(owner,stack,*,expected_owner,expected_cue):
    p=prepare(owner,stack,expected_owner=expected_owner,expected_cue=expected_cue)
    return compact(p,expected_plan=p.digest(),expected_owner=expected_owner,expected_cue=expected_cue)
