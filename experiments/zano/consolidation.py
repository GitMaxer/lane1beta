"""Small bounded three-timescale template (not a calibrated memory law)."""
import math

def step(state,target,lr=.1,protection=0.,coupling=0.):
    """Directed fast anchor protection and slower memory coupling.

    A simultaneous explicit step is split when its outgoing coefficients
    exceed unity. Each substep is a convex combination, so it remains in
    the convex hull of the prior state and target. This is not a generally
    mass-conservative physical coupling (protection and coupling differ).
    """
    w,a,b=state
    if not all(map(math.isfinite,(*state,target,lr,protection,coupling))) or not 0<=lr<=1 or not 0<=protection<=1 or not 0<=coupling<=1:
        raise ValueError('parameters')
    count=max(1,math.ceil(max(lr+protection,1.1*coupling)))
    l,p,c=lr/count,protection/count,coupling/count
    for _ in range(count):
        w,a,b=((1-l-p)*w+l*target+p*a,
               (1-c-.1*c)*a+c*w+.1*c*b,
               (1-.1*c)*b+.1*c*a)
        if not all(map(math.isfinite,(w,a,b))):
            raise ValueError("consolidation overflow")
    return w,a,b

def experiment():
    for name,p,c in [('plain',0.,0.),('anchor',.15,0.),('cascade',.15,.02)]:
        s=(0.,0.,0.)
        for _ in range(200): s=step(s,1.,coupling=c)
        s=(s[0],s[0],s[0])
        for _ in range(20): s=step(s,-1.,protection=p,coupling=c)
        print(name, 'old_error',abs(1-s[0]),'new_error',abs(-1-s[0]),'slow',s[2])
if __name__=='__main__': experiment()
