"""A16: signed smallest-three quaternion packing, bounded geometric error.

7 bytes per rotor (index+sign byte and 3 int16); 16 uint16 counts.
Checksum integrity of wire format is separate from source authority.
"""
from hashlib import sha256
import struct
import numpy as np
from .local_rotors import _q
from .temporal_rotor_path import TemporalRotorPath

_SCALE=32767*np.sqrt(2.)
MAGIC=b"ARP1"

def pack_rotor(q):
    z=_q(q)
    if z.shape!=(4,):raise ValueError("one unit rotor")
    k=int(np.argmax(abs(z)));sgn=int(z[k]<0)
    v=np.rint(np.delete(z,k)*_SCALE).astype(np.int64)
    if np.any(abs(v)>32767):raise ValueError("smallest-three range")
    return struct.pack("<Bhhh",k|(sgn<<2),*map(int,v))

def unpack_rotor(blob):
    if type(blob)is not bytes or len(blob)!=7:raise ValueError("canonical rotor bytes")
    flag,*v=struct.unpack("<Bhhh",blob)
    if flag>=8 or any(abs(x)>32767 for x in v):raise ValueError("invalid rotor index/sign or count")
    z=np.asarray(v,dtype=float)/_SCALE;remaining=1-z@z
    if remaining<0:raise ValueError("invalid residual")
    q=np.insert(z,flag&3,np.sqrt(remaining)*(-1 if flag&4 else 1))
    # A true smallest-three code has dropped coord >= others up to one LSB.
    if abs(q[flag&3])+3/_SCALE<np.max(abs(q)):raise ValueError("not smallest-three")
    return q

def pack_path(path):
    if type(path)is not TemporalRotorPath:raise ValueError("exact path type")
    data=MAGIC+struct.pack("<16H",*path.counts)+b"".join(pack_rotor(q)for q in path.segments)
    return data+sha256(data).digest()

def unpack_path(blob):
    if type(blob)is not bytes or len(blob)!=4+32+112+32 or blob[:4]!=MAGIC or sha256(blob[:-32]).digest()!=blob[-32:]:
        raise ValueError("path format or checksum")
    counts=struct.unpack("<16H",blob[4:36]);z=np.stack([unpack_rotor(blob[i:i+7])for i in range(36,148,7)])
    return TemporalRotorPath(z,counts)

def angle_bound(q,p):
    a,b=_q(q),_q(p)
    # Stable SO(3) geodesic distance; opposite signs equivalent physically.
    d=np.minimum(np.linalg.norm(a-b,axis=-1),np.linalg.norm(a+b,axis=-1))
    return 4*np.arcsin(np.minimum(d/2,1.))

def path_bound(original,decoded):
    if type(original)is not TemporalRotorPath or type(decoded)is not TemporalRotorPath or original.counts!=decoded.counts:
        raise ValueError("matching observed segment topology")
    return float(np.sum(angle_bound(original.segments,decoded.segments)))
