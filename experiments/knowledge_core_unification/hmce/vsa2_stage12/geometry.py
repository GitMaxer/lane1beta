"""Per-typed-field transport charts. The HKB address and canonical 64D never move."""
import numpy as np
from ...hkb.lattice import Field
from ...global_merge.native_memory_response import code,interact

def unit(v):
    v=np.asarray(v,dtype=np.float64)
    return v/max(float(np.linalg.norm(v)),1e-12)

class TypedCharts:
    """A local tangent per canonical category, learned only from fit observations.
    Native stock 64D projections are deliberately separate from HMT coordinates.
    A chart alters only the read-only HKB->cortex transport, not memory ownership.
    """
    def __init__(self,rows):
        groups={}
        for fields,views in rows:
            for i,f in enumerate(fields):
                if f is None:continue
                idx=f.rows[0][0];groups.setdefault(idx,[]).append(views[('head','third','tail','second')[i]][0])
        self.centers={k:unit(np.mean(a,axis=0)) for k,a in groups.items() if len(a)>=2}

    def transport(self,f,angle):
        if not np.isfinite(angle) or abs(angle)>.35:raise ValueError('bounded angle in radians')
        z=code(f)
        if not angle:return z
        # Each active address contributes its own observed local tangent;
        # orthogonalize the combined displacement so the original norm persists.
        tangents=[]
        for row in f.rows:
            if row[0] not in self.centers:continue
            u=code(Field((row,)));p=self.centers[row[0]];v=p-float(p@u)*u
            if np.linalg.norm(v)>1e-10:tangents.append(unit(v))
        if not tangents:return z
        v=np.sum(tangents,axis=0);v-=float(v@z)*z
        if np.linalg.norm(v)<1e-10:return z
        return np.cos(angle)*z+np.sin(angle)*unit(v)

    def stimulus(self,q,f,angle,g=.55):
        if f is None:return np.array(q,copy=True)
        return interact(q,self.transport(f,angle),g)

def choose_angle(metrics):
    """Only independent CAL with >=1 more correct and no more wrong can move."""
    base=metrics[0.]
    qualified=[a for a,r in metrics.items() if a and r['correct']>base['correct'] and r['wrong']<=base['wrong'] and r['physical_delta']>1e-7]
    return max(qualified,key=lambda a:(metrics[a]['correct'],-metrics[a]['wrong'],-abs(a),a)) if qualified else 0.
