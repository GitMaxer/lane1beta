import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .triangular_facet_geometry import triangular_envelope
from .partition_local_metric import PartitionLocalMetric
from .partition_triangle_bounds import partition_triangle_bounds

def test_joint_actual_triangle_point_and_partial_draw_cert_enclosure():
    r=np.random.default_rng(27901);D=6;d=3;n=7;w=r.uniform(-2,2,D);P=r.uniform(0,3,(D,D));model=PartitionLocalMetric('a','b',D,tuple(np.r_[w,P.ravel()]),.01,1,True)
    qb=r.dirichlet([1,1,1],size=d);tb=r.dirichlet([1,1,1],size=(n,d));qm=r.normal(0,.1,D);tm=r.normal(0,.1,D);qs=r.uniform(.2,1.5,D);ts=r.uniform(.2,1.5,D)
    for depth in (0,2,4,8):
        qc=triangular_envelope(qb,np.full(d,depth,dtype=int));tc=tuple(triangular_envelope(v,np.full(d,depth,dtype=int))for v in tb)
        z=partition_triangle_bounds(model,qc,tc,qm,qs,tm,ts)
        for j in range(40):
            if j==0:x=(qb@_SIMPLEX).ravel();y=(tb@_SIMPLEX).reshape(n,D)
            else:
                x=(np.einsum('fi,fij->fj',r.dirichlet([1,1,1],size=d),qc.vertices)@_SIMPLEX).ravel()
                y=np.stack([(np.einsum('fi,fij->fj',r.dirichlet([1,1,1],size=d),cell.vertices)@_SIMPLEX).ravel()for cell in tc])
            x=(x-qm)/qs;y=(y-tm)/ts;s=model.score(x[None],y,source_view='a',target_view='b')[0];g=s[:,None]-s[None,:]
            assert np.all(s>=z.triangle_lower)and np.all(s<=z.triangle_upper)
            assert np.all(g>=z.triangle_pair_lower)and np.all(g<=z.triangle_pair_upper)
            win=int(np.argmin(s));assert win in z.triangle_pair_possible
            if z.triangle_pair_winner is not None:assert z.triangle_pair_winner==win
        assert z.logical_bits==2*d*depth*(n+1) and not z.execution_permitted
