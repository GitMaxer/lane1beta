"""Pure typed receipt codec; no native runtime imports or execution."""
import base64
from hashlib import sha256
import math
import numpy as np


def pack(a, dtype='<f4'):
    x = np.ascontiguousarray(a, dtype=dtype)
    b = x.tobytes()
    return dict(shape=list(x.shape), dtype=x.dtype.str,
                sha256=sha256(b).hexdigest(),
                base64=base64.b64encode(b).decode())


def unpack(o):
    try:
        shape = o['shape']
        dtype = o['dtype']
        if dtype not in ('<f4', '<i4') or type(shape) is not list:
            raise ValueError('receipt type')
        if not 1 <= len(shape) <= 2 or any(type(n) is not int or not 1 <= n <= 256 for n in shape):
            raise ValueError('receipt shape')
        size = math.prod(shape) * 4
        encoded = o['base64']
        if type(encoded) is not str or len(encoded) != ((size + 2) // 3) * 4:
            raise ValueError('receipt size')
        b = base64.b64decode(encoded, validate=True)
        if len(b) != size or sha256(b).hexdigest() != o['sha256']:
            raise ValueError('receipt checksum')
        return np.frombuffer(b, dtype=dtype).reshape(shape).copy()
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError('invalid typed receipt') from e
