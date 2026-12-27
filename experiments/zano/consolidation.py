import math

def step(state, target, lr=.1, protection=0., coupling=0.):
    """Three-timescale scalar memory, simultaneous conservative coupling."""
    w,a,b=state
    if not all(map(math.isfinite,(*state,target,lr,protection,coupling))) or not 0<=lr<=1 or not 0<=protection<=1 or not 0<=coupling<=1:
        raise ValueError('parameters')
    return (w+lr*(target-w)+protection*(a-w), a+coupling*(w-a)+.1*coupling*(b-a), b+.1*coupling*(a-b))

def experiment():
    for name,p,c in [('plain',0.,0.),('anchor',.15,0.),('cascade',.15,.02)]:
        s=(0.,0.,0.)
        for _ in range(200): s=step(s,1.,coupling=c)
        s=(s[0],s[0],s[0])
        for _ in range(20): s=step(s,-1.,protection=p,coupling=c)
        print(name, 'old_error',abs(1-s[0]),'new_error',abs(-1-s[0]),'slow',s[2])
if __name__=='__main__': experiment()
