"""Call-local issued phase expressions; identity correlation is not source authority."""
from dataclasses import dataclass,field
import numpy as np
from .phase_arc_geometry import PhaseArcs,exact_phase,resonance_bounds,TURN_PAD

@dataclass(frozen=True,eq=False)
class PhaseAtom:
    index:int
    label:str
    basis:str
    logical_bits:int
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True,eq=False)
class PhaseExpression:
    terms:tuple
    basis:str
    execution_permitted:bool=field(default=False,init=False)

class PhaseBindingScope:
    def __init__(self,basis,planes,*,max_atoms=128,max_expressions=4096):
        if type(basis)is not str or not 1<=len(basis)<=128 or type(planes)is not int or not 1<=planes<=256 or type(max_atoms)is not int or not 1<=max_atoms<=256 or type(max_expressions)is not int or not 1<=max_expressions<=4096:raise ValueError('bounded local phase scope')
        self._basis=basis;self._planes=planes;self._max_atoms=max_atoms;self._max_expressions=max_expressions;self._atoms=[];self._expressions={}
    @property
    def basis(self):return self._basis
    @property
    def planes(self):return self._planes
    @property
    def max_atoms(self):return self._max_atoms
    @property
    def max_expressions(self):return self._max_expressions
    def observe(self,arcs,label):
        if type(arcs)is not PhaseArcs or len(arcs.center)!=self.planes or type(label)is not str or not 1<=len(label)<=128 or len(self._atoms)>=self.max_atoms:raise ValueError('bounded observed phase atom')
        # Copy into immutable cell. Re-observing identical values creates
        # a distinct atom. Only deliberately reused local token correlates.
        a=PhaseAtom(len(self._atoms),label,self.basis,arcs.logical_bits)
        self._atoms.append((a,PhaseArcs(arcs.center,arcs.radius,arcs.logical_bits)))
        return a
    def _issue(self,terms):
        if len(self._expressions)>=self.max_expressions:raise ValueError('phase expression inventory cap')
        if len(terms)>32 or sum(abs(k)for _,k in terms)>32 or any(abs(k)>16 for _,k in terms):raise ValueError('bounded phase expression multiplicity')
        e=PhaseExpression(tuple(terms),self.basis);self._expressions[id(e)]=e;return e
    def atom(self,a):
        if type(a)is not PhaseAtom or a.basis!=self.basis or not 0<=a.index<len(self._atoms)or self._atoms[a.index][0]is not a:raise ValueError('foreign or detached phase atom')
        return self._issue(((a.index,1),))
    def identity(self):return self._issue(())
    def _check(self,e):
        if type(e)is not PhaseExpression or e.basis!=self.basis or self._expressions.get(id(e))is not e:raise ValueError('foreign or detached phase expression')
        return e.terms
    def _combine(self,a,b,sign):
        values=dict(self._check(a))
        for i,k in self._check(b):values[i]=values.get(i,0)+sign*k
        return tuple(sorted((i,k)for i,k in values.items()if k))
    def bind(self,a,b,*,inverse=False):
        if type(inverse)is not bool:raise ValueError('explicit inverse')
        return self._issue(self._combine(a,b,-1 if inverse else 1))
    def _evaluate(self,terms):
        if len(terms)>32 or sum(abs(k)for _,k in terms)>32 or any(abs(k)>16 for _,k in terms):raise ValueError('bounded phase difference')
        center=np.zeros(self.planes);radius=np.zeros(self.planes);bits=0
        for i,k in terms:
            arc=self._atoms[i][1]
            center+=k*arc.center;radius+=abs(k)*arc.radius;bits+=arc.logical_bits
        if terms:radius+=TURN_PAD*(len(terms)+sum(abs(k)for _,k in terms))
        return PhaseArcs(center,np.minimum(.5,radius),bits)
    def evaluate(self,e):return self._evaluate(self._check(e))
    def resonance(self,a,b,*,weights=None):
        # Difference expression before marginalization; shared observed
        # context cancels without pretending different sources independent.
        delta=self._evaluate(self._combine(a,b,-1))
        return resonance_bounds(exact_phase(np.zeros(self.planes)),delta,weights=weights)
