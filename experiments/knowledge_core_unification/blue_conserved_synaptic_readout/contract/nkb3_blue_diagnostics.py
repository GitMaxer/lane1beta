"""Pinned direct NKB3 → Blue diagnostic handoff, never native execution.
No alternate memory, activation, lease, decoder, or learn operation.
Reject source drift instead of silently adopting a different boundary.
"""
from hashlib import sha1
from pathlib import Path
import inspect
from ziwago.memory import native_geometric_cognition as nkb3
import role_prefix_bridge as bridge
NKB3_COMMIT='3cc645e23753860629d31004186017ea1bd9859e'
BLUE_COMMIT='4249c53230af3f932771e55227c2cc49b40412db'
PINS={'native_geometric_cognition.py':'08c9ce7d20f18f20272ee3eea2ef05066d00c931','role_prefix_bridge.py':'55f2d456fa5eedb1bbeb587502796779776fd01a','physical_window_extension.py':'cafebbfc481a32581ed2c550002a743b910a20ab','role_window.py':'8bf24ecfa59892176d7ba24ee2d8eff2f655ce77','temporal_readout.py':'0c25e899182a14ff1627846963675369c90d6427'}

def git_blob(path):
    p=Path(path).read_bytes();return sha1(f'blob {len(p)}\0'.encode()+p).hexdigest()

def verify_pins():
    import role_window,physical_window_extension,temporal_readout
    for m in (nkb3,bridge,role_window,physical_window_extension,temporal_readout):
        path=Path(inspect.getfile(m));name=path.name
        if git_blob(path)!=PINS.get(name):raise ValueError('reviewed source pin mismatch: '+name)
    return len(PINS)

def observe(admission,prefix,**options):
    verify_pins()
    # Fix the actual Blue handler, never accept a caller-supplied callback
    # or positive claim as authority to dispatch. No receiver yet qualified.
    result=nkb3.blue_readout(bridge.observe,admission,prefix,**options)
    if result.get('schema')!='blue.role_prefix.no_native_utility.v1' or result.get('native_utility_qualified') is not False or result.get('action') is not None:raise ValueError('diagnostic boundary is not an actuator')
    return result
