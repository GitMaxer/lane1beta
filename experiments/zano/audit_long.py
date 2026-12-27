import torch

def run():
    torch.set_num_threads(1)
    g=torch.Generator().manual_seed(42)
    n=128
    w=torch.randn(n,n,generator=g,dtype=torch.float64)/n**.5
    x=torch.rand(4,n,generator=g,dtype=torch.float64); e=torch.ones_like(x)
    a,b=x.float(),e.float(); wf=w.float()
    peak=0.
    for i in range(2000):
        d=torch.sin(torch.arange(n,dtype=torch.float64)*.1+i*.03).expand_as(x)
        def step(x,e,w,d):
            target=e*torch.tanh(d+x@w.T).clamp_min(0)
            r=.01+.02*x
            return torch.lerp(x,target, -torch.expm1(x.new_tensor(-.05))),torch.lerp(e,.01/r,-torch.expm1(-r))
        x,e=step(x,e,w,d); a,b=step(a,b,wf,d.float())
        peak=max(peak,(x-a).abs().max().item(),(e-b).abs().max().item())
    print('peak',peak,'final',max((x-a).abs().max().item(),(e-b).abs().max().item()))
    assert peak<1e-5
if __name__=='__main__': run()
