import numpy as np
from experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_lazy_typed_atlas import phases
from experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_nested_typed_atlas import layout,build,repair

def test_nested_typed_geometry_prefix_and_local_repair():
    g={0:{1,2,3},3:{4},7:{5,6}}
    P=phases(19,np.arange(7),0,256)
    for mode in ('nested_equal','nested_sqrt','nested_base_equal'):
        a=layout(g,32,mode);b=layout(g,128,mode);c=layout(g,256,mode)
        x=build(g,32,P,a);y=build(g,128,P,b);z=build(g,256,P,c)
        assert x.tobytes()==y[:32].tobytes() and y.tobytes()==z[:128].tobytes()
        assert all(c[k][:1]==a[k] and c[k][:2]==b[k]for k in g)
        edit={k:set(v)for k,v in g.items()};edit[0].remove(3)
        w=repair(g,P,c,z,0,edit[0]);assert w.tobytes()==build(edit,256,P,c).tobytes()
        for k in (3,7):
            for i,j in c[k]:assert w[i:j].tobytes()==z[i:j].tobytes()
        assert repair(edit,P,c,w,0,g[0]).tobytes()==z.tobytes()
