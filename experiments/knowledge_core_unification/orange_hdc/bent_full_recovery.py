"""Decode exact finite field IDs from an already qualified encoded-only vector."""
import numpy as np
from hadamard_pointer import fwht
from osc_recognition import require
from bent_predicate_field import PredicateField

def recover(book,rows,damage_l1=0,mode='walsh'):
    require(type(book)is PredicateField and mode in ('walsh','dense'),'declared exact field code')
    x=np.asarray(rows)
    require(x.ndim==3 and x.dtype==np.int16 and x.shape[1:]==(book.groups,book.width),'current encoded field extent')
    require(type(damage_l1)is int and damage_l1>=0,'external bounded damage')
    e=(book.per-1)*int(np.sqrt(book.width))+damage_l1
    require(2*e<book.width,'uncertified full field recovery margin')
    out=np.empty((len(x),len(book.roles)),np.int32)
    for i,atoms in enumerate(book.atoms):
        a=x[:,i//book.per].astype(np.int32)
        score=fwht(a*book.masks[i])[:,:book.card]if mode=='walsh' else a@atoms.astype(np.int32).T
        candidate=score>book.width//2
        require(np.all(candidate.sum(1)==1)and np.all(np.minimum(np.abs(score),np.abs(score-book.width))<=e),'missing/ambiguous/outside certified spectrum')
        out[:,i]=candidate.argmax(1)
    return out
