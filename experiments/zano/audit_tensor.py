import math, time, statistics, torch
from tensor_dynamics import metabolic_step

def reference(x,e,w,d):
    a=-math.expm1(-1/20)
    y=[]; z=[]
    for i in range(len(x)):
        u=math.tanh(d[i]+math.fsum(v*q for v,q in zip(w[i],x)))
        y.append((1-a)*x[i]+a*e[i]*max(0,u))
        r=.01+.02*x[i]; b=-math.expm1(-r)
        z.append((1-b)*e[i]+b*.01/r)
    return y,z

def main():
    torch.set_num_threads(1); torch.manual_seed(42)
    for n in (32,128,256):
        x,e,d=torch.rand(3,8,n,dtype=torch.float64)
        w=torch.randn(n,n,dtype=x.dtype)/math.sqrt(n)
        rates=[torch.tensor(v,dtype=x.dtype) for v in (20,.01,.02)]
        xl,el,wl,dl=x.tolist(),e.tolist(),w.tolist(),d.tolist()
        def scalar(): return [reference(a,b,wl,c) for a,b,c in zip(xl,el,dl)]
        def tensor(): return metabolic_step(x,e,w,d,1,*rates)
        ref=scalar(); out=tensor()
        err=max((out[j]-torch.tensor([r[j] for r in ref],dtype=x.dtype)).abs().max().item() for j in range(2))
        assert err<1e-12
        def measure(fn):
            for _ in range(3): fn()
            times=[]
            for _ in range(7):
                start=time.perf_counter(); fn(); times.append(time.perf_counter()-start)
            return statistics.median(times)*1000
        s,t=measure(scalar),measure(tensor)
        print(n, 'error',err,'scalar_ms',round(s,4),'tensor_ms',round(t,4),'ratio',round(s/t,2))
if __name__=='__main__': main()
