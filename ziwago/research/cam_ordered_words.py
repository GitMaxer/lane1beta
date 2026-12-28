"""Bit-exact ordered-word residual arithmetic, no floating-point interpretation at decode."""
import numpy as np

def _ordered(bits,width):
    sign=1<<(8*width-1)
    return np.where((bits&sign)!=0,~bits,bits^sign).astype(bits.dtype)
def _inverse(order,width):
    sign=1<<(8*width-1)
    return np.where((order&sign)!=0,order^sign,~order).astype(order.dtype)

def ordered_residual(target,reference,width):
    if type(width) is not int or width not in (2,4) or type(target) is not bytes or type(reference) is not bytes or len(target)!=len(reference) or len(target)%width:
        raise ValueError("Exact aligned ordered residual extent")
    dt=np.dtype("<u"+str(width));x=np.frombuffer(target,dtype=dt);b=np.frombuffer(reference,dtype=dt)
    d=np.subtract(_ordered(x,width),_ordered(b,width),dtype=dt)
    return np.frombuffer(d.tobytes(),dtype=np.uint8).reshape(-1,width).T.copy().tobytes()

def restore_ordered(residual,reference,width):
    if type(width) is not int or width not in (2,4) or type(residual) is not bytes or type(reference) is not bytes or len(residual)!=len(reference) or len(residual)%width:
        raise ValueError("Exact aligned ordered inverse extent")
    dt=np.dtype("<u"+str(width));d=np.frombuffer(np.frombuffer(residual,dtype=np.uint8).reshape(width,-1).T.copy().tobytes(),dtype=dt)
    b=np.frombuffer(reference,dtype=dt);ord=np.add(_ordered(b,width),d,dtype=dt)
    return _inverse(ord,width).tobytes()
