"""Finite bounded equality filter in exact orthogonal/bent role code fields."""
import hashlib
import numpy as np
from bent_walsh import multiplication_table
from hadamard_pointer import fwht
from osc_recognition import require,rng

class PredicateField:
    def __init__(self,seed,roles,dim=4096,groups=1,card=64):
        require(type(roles)is tuple and 0<len(roles)<=64 and len(set(roles))==len(roles),'fixed unique semantic role roster')
        require(type(groups)is int and 1<=groups<=len(roles) and len(roles)%groups==0 and dim%groups==0,'equal fixed partition')
        self.roles=roles;self.groups=groups;self.width=dim//groups;self.per=len(roles)//groups;self.card=card
        require(type(card)is int and 1<card<=self.width,'fixed finite value alphabet')
        m=(self.width.bit_length()-1)//2;q=1<<m
        require(self.width==q*q and self.per<=q,'bounded exact bent field')
        table=multiplication_table(m);x=np.repeat(np.arange(q),q);y=np.tile(np.arange(q),q)
        atoms=[];all_masks=[];self.packed_basis_bytes=groups*self.per*self.width//8
        values=np.bitwise_and(np.arange(card)[:,None],np.arange(self.width)[None,:]);parity=np.zeros(values.shape,np.int8)
        while np.any(values):parity^=(values&1).astype(np.int8);values>>=1
        walsh=1-2*parity
        for g in range(groups):
            r=rng(seed+1013*g,'bent-predicate-field-v1',[self.width,self.per,card]);a=r.choice(q,self.per,replace=False)
            shared=r.choice(np.array([-1,1],np.int8),self.width);masks=[]
            for coef in a:
                t=x&table[int(coef),y];p=np.zeros(self.width,np.int8)
                for j in range(m):p^=((t>>j)&1).astype(np.int8)
                mask=(1-2*p)*shared
                for other in masks:
                    spectrum=fwht((mask*other).astype(np.int32))
                    require(np.all(np.abs(spectrum)==q),'exact independent cross spectra')
                masks.append(mask);all_masks.append(np.frombuffer(mask.tobytes(),dtype=np.int8));raw=(walsh*mask).astype(np.int8)
                atoms.append(np.frombuffer(raw.tobytes(),dtype=np.int8).reshape(card,self.width))
        self.atoms=tuple(atoms);self.masks=tuple(all_masks)
        self.code_sha=hashlib.sha256(b''.join(a.tobytes()for a in self.atoms)).hexdigest()
    def encode(self,rows):
        x=np.asarray(rows)
        require(x.ndim==2 and x.shape[1]==len(self.roles) and np.issubdtype(x.dtype,np.integer) and np.all((0<=x)&(x<self.card)),'complete typed observed fields')
        out=np.zeros((len(x),self.groups,self.width),np.int16)
        for i,a in enumerate(self.atoms):out[:,i//self.per]+=a[x[:,i]]
        return out
    def filter(self,rows,predicates,damage_l1=0):
        x=np.asarray(rows)
        require(x.ndim==3 and x.dtype==np.int16 and x.shape[1:]==(self.groups,self.width),'exact field extent')
        require(type(damage_l1)is int and damage_l1>=0,'declared nonnegative perturbation bound')
        require(type(predicates)is tuple and predicates,'nonempty explicit conjunction')
        e=(self.per-1)*int(np.sqrt(self.width))+damage_l1
        require(2*e<self.width,'uncertified equality margin')
        out=np.ones(len(x),bool)
        for role,value,neg in predicates:
            require(type(role)is str and role in self.roles and type(value)is int and 0<=value<self.card and type(neg)is bool,'known role/value and explicit negation')
            i=self.roles.index(role)
            score=x[:,i//self.per].astype(np.int32)@self.atoms[i][value].astype(np.int32)
            bit=score>self.width//2
            # A legal score must fall inside one of the two allowed intervals.
            require(np.all(np.minimum(np.abs(score),np.abs(score-self.width))<=e),'observed score outside certified support')
            out&=~bit if neg else bit
        return out
