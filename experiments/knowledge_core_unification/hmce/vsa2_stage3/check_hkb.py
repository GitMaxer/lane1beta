"""Reproduce the detached interop against the exact upstream HKB code, not a mock.
Fetch f414096 strictly for reading: no merge or changes to Stream B.
"""
import argparse,json,subprocess,tempfile
from pathlib import Path
import numpy as np
from .adapter import HKB_PIN,to_hkb,from_hkb,read_hkb
from ..vsa2_microzones.geometry import Geometry,Typed64,encode,decode
from ..schema import INDEX
import experiments.knowledge_core_unification as parent

def check(seed):
    from ...hkb.example import new_body,packet,witness,vertex
    from ...hkb.lattice import Field
    from ...hkb.contract import SPATIAL_EVENT,SPATIAL_QUERY
    from ...hkb.spatial_example import populate,query
    rng=np.random.default_rng(seed)
    k=rng.random(64)>.3;l=np.full(64,-1,dtype=np.int16);l[k]=rng.integers(0,64,k.sum())
    w=np.zeros((64,3));w[k]=rng.dirichlet(np.ones(3),k.sum());rel=np.zeros(64);rel[k]=rng.random(k.sum())
    t=Typed64(Geometry(3,'ordinal'),l,w,rel,k);p=encode(t,256);a=to_hkb(p)
    decoded=decode(p)
    field=Field(tuple((int(i),int(decoded.level[i]),tuple(decoded.occupancy[i])) for i in np.flatnonzero(k)))
    assert np.array_equal(a.blocks.ravel(),field.vector())
    back=decode(from_hkb(a,t.spec));assert np.array_equal(back.level,t.level) and np.array_equal(back.known,t.known)
    err=float(np.max(abs(back.occupancy-t.occupancy)));assert err<2e-6
    body=new_body()
    query_a=packet('alice',version=SPATIAL_QUERY,levels={'agent':12},micro={'agent':vertex(2)})
    # Same event, two declared groups, real Atlas-backed HKB writes.
    row=lambda g,**kw:witness('src-'+g,g,version=SPATIAL_EVENT,partition='fit',before_levels={'agent':12},after_levels={'agent':50},**kw)
    first=body.write(row('g1'));second=body.write(row('g2'))
    r=read_hkb(body,query_a,hkb_pin=HKB_PIN)
    assert r.factual_status=='observed' and r.factual_identity=='david' and r.factual_mask&(1<<INDEX['agent'])
    assert r.factual_level_mask&(1<<INDEX['agent']) and len(r.factual_pins)==2 and not r.execution_permitted
    # Conflict must not be resolved by a predicted completion.
    conflict=body.write(row('g3',right='eva'))
    c=read_hkb(body,query_a,hkb_pin=HKB_PIN)
    assert c.factual_status=='conflict' and c.factual_identity is None and c.factual_mask==0 and c.inferred_mask==0
    body.revoke(conflict.receipt)
    restored=read_hkb(body,query_a,hkb_pin=HKB_PIN)
    assert restored.factual_identity=='david'
    body.revoke(first.receipt);body.revoke(second.receipt)
    gone=read_hkb(body,query_a,hkb_pin=HKB_PIN);assert gone.factual_identity is None and gone.factual_mask==0
    # Real HKB held composition fixture: prediction cannot fill factual lane.
    b=new_body();populate(b)
    held=read_hkb(b,query(2,1),hkb_pin=HKB_PIN)
    assert held.factual_status=='unknown' and held.factual_mask==0 and held.inferred_mask&(1<<INDEX['goal'])
    return dict(seed=seed,pin=HKB_PIN,known=int(k.sum()),actual_Field_vector_exact=True,roundtrip_max_abs=err,
        observed=r.factual_status,observed_identity=r.factual_identity,conflict=c.factual_status,revoked=gone.factual_status,
        held_fact=held.factual_status,held_inferred_mask=held.inferred_mask,held_inferred_pins=len(held.inferred_pins))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    base='experiments/knowledge_core_unification/hkb/'
    names=('__init__.py','body.py','contract.py','geometry.py','conditional.py','lattice.py','spatial.py','example.py','spatial_example.py','query.json')
    with tempfile.TemporaryDirectory(prefix='hmce2-hkb-pinned-') as tmp:
        d=Path(tmp)/'hkb';d.mkdir()
        for name in names:
            (d/name).write_bytes(subprocess.check_output(['git','show',HKB_PIN+':'+base+name]))
        parent.__path__.append(tmp)
        results=[check(s) for s in (8311,8317)]
        a.out.write_text(json.dumps(results,indent=2)+'\n');print(results)
if __name__=='__main__':main()
