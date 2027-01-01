"""Contract compatibility with the actual immutable Blue implementation.

Fixture from Blue's own tests is synthetic; zero new physiological ticks.
No copy of the Blue implementation is published in NKB3.
"""
import argparse,json,sys
from pathlib import Path
from hashlib import sha1
from ziwago.memory.native_geometric_cognition import blue_readout

PINS={
 'role_prefix_bridge.py':'55f2d456fa5eedb1bbeb587502796779776fd01a',
 'test_role_prefix_bridge.py':'1d5cdd343acc9df3f00aaeee9962c0eabb19bb97',
 'physical_window_extension.py':'cafebbfc481a32581ed2c550002a743b910a20ab',
 'role_window.py':'8bf24ecfa59892176d7ba24ee2d8eff2f655ce77',
 'test_role_window.py':'d5a601a0a7bb8595c9c143e367d6122b90331a05',
 'temporal_readout.py':'0c25e899182a14ff1627846963675369c90d6427',
}

def main():
    p=argparse.ArgumentParser();p.add_argument('blue_source',type=Path);a=p.parse_args()
    for name,pin in PINS.items():
        b=(a.blue_source/name).read_bytes()
        assert sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==pin
    sys.path.insert(0,str(a.blue_source.resolve()))
    from test_role_prefix_bridge import Contract
    from role_prefix_bridge import observe
    admission,prefix=Contract().make()
    result=blue_readout(observe,admission,prefix)
    assert result['action'] is None and not result['native_utility_qualified']
    assert result['direct_positive_deliveries']==1 and result['compact_temporal_diagnostics']['width']==64
    print(json.dumps(dict(blue_commit='4249c53230af3f932771e55227c2cc49b40412db',exact_pins=len(PINS),
                         bridge_compatible=True,physical_ticks=0,scope='synthetic Blue contract fixture')))
if __name__=='__main__':main()
