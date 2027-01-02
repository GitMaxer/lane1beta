"""Call-local exact missing-completion math cache; no source or fact cache."""
from .directed_score_bounds import PreparedDirectedScore
from .triangular_facet_geometry import TriangleEnvelope
from .missing_calibrated_witness import triangle_extremizers

def _signature(p):
    return (p.D,p.mode,p.x,p.theta,p.mean,p.scale,p.a,p.l,p.constant,p.simplex,p.slack,p.raw_bound,p.yerr)

class MissingWitnessMemo:
    """Bound to the same exact prepared object; keep only current prefix cells."""
    def __init__(self,prepared):
        if type(prepared)is not PreparedDirectedScore:raise ValueError('explicit prepared score required')
        self._owner=prepared
        self._signature=_signature(prepared)
        self._full_vertices=prepared.facet_vertices(TriangleEnvelope((0,)*(prepared.D//2),(0,)*(prepared.D//2)))
        self._extrema={}
        self._bounds={}
        self.extrema_calls=0
        self.bound_calls=0
        self.rounds=0

    def begin(self,prepared,cells):
        if prepared is not self._owner or _signature(prepared)!=self._signature:
            raise ValueError('stale prepared witness memo')
        if type(cells)is not tuple or not 1<=len(cells)<=32 or any(type(c)is not TriangleEnvelope or len(c.depths)*2!=prepared.D for c in cells):
            raise ValueError('bounded current prefix inventory')
        keys={(c.depths,c.codes)for c in cells}
        self._bounds={k:v for k,v in self._bounds.items()if k in keys}
        self._keys=keys
        self.rounds+=1

    def extrema(self,i):
        if type(i)is not int or not 0<=i<len(self._full_vertices):raise ValueError('bounded full facet index')
        if i not in self._extrema:
            p=self._owner
            self._extrema[i]=triangle_extremizers(self._full_vertices[i],p.a[2*i:2*i+2],p.l[2*i:2*i+2])
            self.extrema_calls+=1
        return self._extrema[i]

    def bounds(self,c):
        if type(c)is not TriangleEnvelope:raise ValueError('explicit current prefix cell')
        key=(c.depths,c.codes)
        if key not in self._keys:raise ValueError('unregistered current prefix cell')
        if key not in self._bounds:
            self._bounds[key]=self._owner.bounds(c)
            self.bound_calls+=1
        return self._bounds[key]

    @property
    def retained_cells(self):return len(self._bounds)
