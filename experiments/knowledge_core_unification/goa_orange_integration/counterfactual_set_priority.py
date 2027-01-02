"""Source-blind local prefix lookahead; hypothetical children never facts."""
import numpy as np
from .triangular_facet_geometry import TriangleEnvelope
from .fast_directed_score_bounds import fast_bounds

def hypothetical_children(cell,facet):
    if type(cell)is not TriangleEnvelope or type(facet)is not int or not 0<=facet<len(cell.depths)or cell.depths[facet]>=16:
        raise ValueError('bounded dyadic child facet')
    depth=list(cell.depths);depth[facet]+=1;codes=list(cell.codes);prefix=codes[facet]*4
    out=[]
    for child in range(4):
        codes[facet]=prefix+child
        out.append(TriangleEnvelope(tuple(depth),tuple(codes),engine='vectorized'))
    return tuple(out)

def choose_counterfactual_set_priority(prepared,calibration,*,candidates,cells,lower,upper,shortlist,round_width,lift):
    """Only prefix cells, known eligible indices, and current score intervals enter."""
    if (type(cells)is not tuple or not cells or len(candidates)!=len(cells)or type(shortlist)is not tuple or not 1<=len(shortlist)<=64 or
        type(round_width)is not int or not 1<=round_width<=len(shortlist)or len(set(shortlist))!=len(shortlist)):
        raise ValueError('bounded explicit lookahead shortlist')
    n=len(cells);d=len(cells[0].depths);L=tuple(map(float,lower));H=tuple(map(float,upper))
    if len(L)!=n or len(H)!=n or any(type(i)is not int or not 0<=i<n*d for i in shortlist):raise ValueError('bounded candidate facet index')
    children=tuple(child for v in shortlist for child in hypothetical_children(cells[v//d],v%d))
    b=fast_bounds(prepared,children);ranks=[]
    for pos,v in enumerate(shortlist):
        i=v//d;ambiguity=[];contraction=[]
        for k in range(4):
            q=4*pos+k;l=list(L);h=list(H);l[i]=b.lower[q];h[i]=b.upper[q]
            s=lift(calibration,candidates=candidates,lower=tuple(l),upper=tuple(h))
            ambiguity.append(len(s.possible)-len(s.guaranteed_numeric_inclusion))
            contraction.append((H[i]-L[i])-(h[i]-l[i]))
        # Mean over equal-area legal children is a scheduling heuristic, not
        # a claim about missing/unknown actual source distribution.
        ranks.append((sum(ambiguity),max(ambiguity),-sum(contraction),pos,v))
    return tuple(z[-1]for z in sorted(ranks)[:round_width]),len(children)
