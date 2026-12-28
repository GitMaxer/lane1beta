"""Wave59: bound native representable slow-weight L1 before the actual write."""
import math

MASS_CAP = .20
MASS_TOL = 1e-6


def bounded_capture_factor(preview, native_factor, remaining):
    if (type(native_factor) not in (int,float) or not math.isfinite(native_factor)
            or not 0<=native_factor<=1 or type(remaining) not in (int,float)
            or not math.isfinite(remaining) or remaining<0):
        raise ValueError("Invalid physical transfer cap")
    def mass(f):
        v=preview(f)
        if type(v) not in (int,float) or not math.isfinite(v) or v<0:
            raise ValueError("Invalid native mass preview")
        return float(v)
    full=mass(native_factor)
    if full<=remaining:
        return float(native_factor),full
    lo,hi,best=0.,float(native_factor),mass(0.)
    if best!=0.:
        raise ValueError("Unexpected zero-factor transfer")
    for _ in range(32):
        mid=(lo+hi)/2
        value=mass(mid)
        if value<=remaining:
            lo,best=mid,value
        else:
            hi=mid
    return lo,best
