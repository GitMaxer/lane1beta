"""M133 process-owned prepared source-cue candidate authority."""
from dataclasses import dataclass
from copy import deepcopy
import math
import numpy as np
from .cue_domain_ledger import CandidateSet,check,refresh,attach,_cue,_seal
from .physical_domain_inventory import revoke,_point
from .intervention_geometry import _pin
@dataclass(frozen=True)
class Pin:
    geometry:str
    inventory:str
    ledger:str
    generation:int
class CueAuthority:
    __slots__=('__geometry','__owner','__ledger','__pin','__matrix','__domains','__proofs','__blocked')
    def __init__(self,g,o,l,*,expected_geometry,expected_owner,expected_ledger):
        check(g,o,l,expected_geometry,expected_owner,expected_ledger)
        self.__geometry=deepcopy(g);self.__owner=deepcopy(o);self.__ledger=deepcopy(l);self.__pin=Pin(expected_geometry,expected_owner,expected_ledger,0);self.__blocked=False;self.__prepare()
    def pin(self):return self.__pin
    def __prepare(self):
        p=self.__pin;l=self.__ledger;o=self.__owner
        check(self.__geometry,o,l,p.geometry,p.inventory,p.ledger)
        self.__proofs={}
        for d in set(v.domain for v in l.rows):
            f=o.field(d)
            if f is not None:self.__proofs[d]=(f,o.proof(d),tuple(v.digest() for v in l.rows if v.domain==d))
        rows=tuple(v for v in l.rows if v.domain in self.__proofs)
        self.__matrix=np.stack([v.cue for v in rows]) if rows else np.empty((0,64))
        self.__domains=tuple(v.domain for v in rows)
    def query(self,cue,*,expected_pin,min_support,temp,max_candidates):
        p=self.__pin
        if expected_pin!=p or self.__blocked:return None
        if not math.isfinite(min_support) or not -1<=min_support<=1 or not math.isfinite(temp) or not .001<=temp<=1 or type(max_candidates)is not int or not 1<=max_candidates<=8:raise ValueError('bounded calibrated candidate policy')
        if not self.__domains:return None
        x=np.asarray(_cue(cue));s=self.__matrix@x;top=float(np.max(s))
        if top<min_support:return None
        weights=np.exp((s-top)/temp);mass={}
        for d,w in zip(self.__domains,weights):mass[d]=mass.get(d,0.)+float(w)
        total=sum(mass.values());out=[]
        for d,m in sorted(mass.items(),key=lambda z:(-z[1],z[0])):
            if d not in self.__proofs:continue
            f,proof,lex=self.__proofs[d];out.append((d,m/total,f,proof,lex))
            if len(out)==max_candidates:break
        return _seal(CandidateSet(p.geometry,p.inventory,p.ledger,_pin(tuple(x)),top,(float(min_support),float(temp),max_candidates),tuple(out))) if out else None
    def requalify(self,candidate,cue,*,expected_pin,expected_candidate,min_support,temp,max_candidates):
        p=self.__pin
        if expected_pin!=p or self.__blocked or type(candidate)is not CandidateSet or candidate._seal!=candidate.digest() or candidate.digest()!=expected_candidate or candidate.geometry_pin!=p.geometry or candidate.inventory_pin!=p.inventory or candidate.ledger_pin!=p.ledger:return None
        q=self.query(cue,expected_pin=p,min_support=min_support,temp=temp,max_candidates=max_candidates)
        return candidate.candidates if candidate==q else None
    def observe_batch(self,observations,*,expected_pin):
        """Atomically acquire externally witnessed cue/physical cooccurrences.

        Caller supplies paired current source frames, not a domain label or
        candidate. Exact equality with the source record is required.
        The observation boundary is trusted: this cannot determine whether
        an externally supplied cue truthfully describes those frames.
        No physical inventory or geometry changes; old candidate seals stale.
        """
        p=self.__pin
        if expected_pin!=p or self.__blocked:raise ValueError('stale or blocked cue authority')
        if type(observations) not in (tuple,list) or not 1<=len(observations)<=256:raise ValueError('bounded witnessed cooccurrence batch')
        current={z.source:z for z in self.__owner.observations};l=self.__ledger
        for row in observations:
            if type(row) not in (tuple,list) or len(row)!=4:raise ValueError('source, paired raw frames and observed cue required')
            source,x,y,cue=row
            v=current.get(source)
            if v is None or v.before!=_point(x,len(self.__geometry.center)) or v.after!=_point(y,len(self.__geometry.center)):
                raise ValueError('source observation frames do not match')
            l=attach(self.__geometry,self.__owner,l,source,cue,expected_geometry=p.geometry,expected_owner=p.inventory,expected_ledger=l.digest())
        # Stage a fully validated, privately owned prepared snapshot before
        # publishing any part of the batch.
        staged=CueAuthority(self.__geometry,self.__owner,l,expected_geometry=p.geometry,expected_owner=p.inventory,expected_ledger=l.digest())
        if self.__pin!=p:raise ValueError('cue generation changed during staging')
        self.__ledger=staged.__ledger;self.__matrix=staged.__matrix;self.__domains=staged.__domains;self.__proofs=staged.__proofs
        self.__pin=Pin(p.geometry,p.inventory,l.digest(),p.generation+1)
        return self.__pin
    def revoke(self,source,*,expected_pin):
        p=self.__pin
        if expected_pin!=p or self.__blocked:raise ValueError('stale or blocked cue authority')
        new=revoke(self.__geometry,self.__owner,source,expected_geometry=p.geometry,expected_owner=p.inventory)
        if new.blocked:
            self.__owner=new;self.__blocked=True;self.__pin=Pin(p.geometry,new.digest(),'blocked',p.generation+1);self.__matrix=np.empty((0,64));self.__domains=();self.__proofs={};return self.__pin
        l=refresh(self.__geometry,self.__owner,new,self.__ledger,expected_geometry=p.geometry,expected_old=p.inventory,expected_new=new.digest(),expected_ledger=p.ledger)
        self.__owner=new;self.__ledger=l;self.__pin=Pin(p.geometry,new.digest(),l.digest(),p.generation+1);self.__prepare();return self.__pin
