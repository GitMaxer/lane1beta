"""Exact triangle-free proof by auditing monochromatic positive edges.

Every triangle in any two-color assignment has a monochromatic edge. Keep
arbitrary deterministic BFS labels even on odd clashes; independently verify
full disjoint partition and test all monochromatic positive edges for common
positive neighbors. No semantics beyond already qualified compatibility.
"""
from dataclasses import dataclass
try:
 from .operators import CompatibilityGraph,MAX_OUTPUT
 from .hybrid_clique import _Work,_Cutoff
except ImportError:
 from operators import CompatibilityGraph,MAX_OUTPUT
 from hybrid_clique import _Work,_Cutoff


class _Output(Exception):pass
class _Invalid(Exception):pass


def _propose(g,m):
 m.pay(2,1);uncolored=g.all_vertices;classes=[0,0];pending=[0,0]
 while uncolored:
  m.pay(2,5);bit=uncolored&-uncolored;uncolored^=bit;classes[0]|=bit;pending[0]|=bit
  while pending[0]or pending[1]:
   m.pay(3,3);side=0 if pending[0]else 1;bit=pending[side]&-pending[side];pending[side]^=bit;v=bit.bit_length()-1
   # Clash is not a failure of this proposal; labels are merely a cover.
   m.pay(1,4);fresh=g.rows[v]&uncolored;uncolored&=~fresh;classes[1-side]|=fresh;pending[1-side]|=fresh
 return tuple(classes)


def _audit(g,classes,m):
 m.pay(4,4)
 if type(classes) is not tuple or len(classes)!=2:return False,0
 a,b=classes
 if type(a) is not int or type(b) is not int or a<0 or b<0 or a&b or (a|b)!=g.all_vertices:return False,0
 checked=0
 for i,row in enumerate(g.rows):
  # The independent loop covers every actual vertex/row, then each upper
  # triangular same-color positive edge exactly once. No edge list trusted.
  m.pay(2,5);same=a if a&(1<<i)else b;later=row&same&~((1<<(i+1))-1)
  while later:
   m.pay(3,5);bit=later&-later;later^=bit;j=bit.bit_length()-1;checked+=1
   if row&g.rows[j]:return False,checked
 return True,checked


@dataclass(frozen=True)
class MonoDirectResult:
 status:str
 classes:tuple[int,...]
 qualified:bool
 independently_complete:bool
 witness:tuple[str,...]
 witnesses:tuple[tuple[str,...],...]
 maximum:int|None
 work:int
 budget:int
 proposal_work:int
 certificate_work:int
 output_work:int
 monochromatic_edges_checked:int
 @property
 def complete(self):return self.status=='complete' and self.qualified


def solve_mono_direct(g,budget,*,objective='maximum',output_limit=MAX_OUTPUT):
 if not isinstance(g,CompatibilityGraph) or objective not in ('maximum','maximal')or type(output_limit)is not int or not 1<=output_limit<=MAX_OUTPUT:raise ValueError('explicit qualified graph and bounded direct clique objective required')
 m=_Work(budget,g.size);classes=();qualified=False;witness=();out=[];maximum=None;pw=cw=ow=checked=0;phase='proposal';origin=0;status='complete'
 def emit(i,j=None):
  m.pay(1)
  if objective=='maximal'and len(out)>=output_limit:raise _Output
  if i is None:
   m.pay(1)
   if g.size:raise _Invalid
   ws=()
  elif j is None:
   m.pay(2,1)
   if objective=='maximal'and g.rows[i]:raise _Invalid
   ws=(g.ids[i],)
  else:
   m.pay(3,6)
   if not(g.rows[i]>>j&1 and g.rows[j]>>i&1)or g.forbidden[i]>>j&1 or g.forbidden[j]>>i&1 or not i<j:raise _Invalid
   ws=(g.ids[i],g.ids[j])
  m.pay(len(ws)+1)
  if objective=='maximal':out.append(ws)
  return ws
 try:
  plan=_propose(g,m);pw=m.used;phase='certificate';origin=m.used
  ok,checked=_audit(g,plan,m);cw=m.used-origin
  if ok:qualified=True;classes=plan
  if not qualified:status='not_qualified'
  else:
   phase='output';origin=m.used
   if objective=='maximum':
    chosen=None
    for i,row in enumerate(g.rows):
     m.pay(1,1)
     if row:
      m.pay(1,3);j=(row&-row).bit_length()-1
      if j<=i:raise _Invalid
      chosen=(i,j);break
    if chosen is not None:witness=emit(*chosen);maximum=2
    elif g.size:witness=emit(0);maximum=1
    else:witness=emit(None);maximum=0
   else:
    if not g.size:emit(None)
    for i,row in enumerate(g.rows):
     m.pay(2,3)
     if not row:emit(i);continue
     later=row&~((1<<(i+1))-1)
     while later:
      m.pay(1,4);bit=later&-later;later^=bit;j=bit.bit_length()-1;emit(i,j)
   ow=m.used-origin
 except _Cutoff:
  status='budget_exhausted'
  if phase=='proposal':pw=m.used
  elif phase=='certificate':cw=m.used-origin
  else:ow=m.used-origin
 except _Output:status='output_limit';ow=m.used-origin
 except _Invalid:status='refused';qualified=False;classes=();witness=();out=[];maximum=None;ow=m.used-origin
 return MonoDirectResult(status,classes,qualified,status=='complete'and qualified,witness,tuple(out),maximum,m.used,budget,pw,cw,ow,checked)


def verify_mono_direct(g,classes,budget):
 if not isinstance(g,CompatibilityGraph):raise ValueError('qualified immutable graph required')
 m=_Work(budget,g.size)
 try:
  ok,_=_audit(g,classes,m);return ok,m.used
 except _Cutoff:return False,m.used
