"""Independent threshold tests of actual patch arithmetic, no runtime mutation."""
import hashlib,re,types
from pathlib import Path
import torch

def patched_module():
    p=Path(__file__).parent;root=p.parents[2];src=(root/'ziwago/cognition/language/scalable_events.py').read_text();assert hashlib.sha256(src.encode()).hexdigest()==(p/'base_sha.txt').read_text().strip()
    old=src.splitlines(keepends=True);lines=(p/'scalable_events_population.patch').read_text().splitlines(keepends=True);out=[];i=0;j=2
    while j<len(lines):
        match=re.match(r'@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@',lines[j]);assert match;target=int(match.group(1))-1;out.extend(old[i:target]);i=target;j+=1
        while j<len(lines) and not lines[j].startswith('@@'):
            sign,body=lines[j][0],lines[j][1:]
            if sign in ' -':assert old[i]==body;i+=1
            if sign in ' +':out.append(body)
            j+=1
    out.extend(old[i:]);m=types.ModuleType('ziwago.cognition.language._p194_test');m.__package__='ziwago.cognition.language';exec(compile(''.join(out),'<candidate-patch>','exec'),m.__dict__);return m

def test_vjp_normalized():
    m=patched_module();g=torch.tensor([.1,-.4,.7],dtype=torch.float64)
    for scale in (.01,1.,4.):
        x=torch.tensor([.4,.2,.3],dtype=torch.float64)*scale;x.requires_grad_();z=x/x.norm();ref=torch.autograd.grad(z@g,x)[0];assert torch.allclose(m._population_vjp(x.detach(),g),ref,atol=1e-10,rtol=1e-10);assert torch.allclose(m._population_normalize(x),z)

def test_zero_small_identity():
    m=patched_module();g=torch.tensor([.1,-.4,.7]);
    for x in (torch.zeros(3),torch.tensor([1e-9,0.,0.]),torch.tensor([5e-7,0.,0.])):assert torch.equal(m._population_vjp(x,g),g) and torch.equal(m._population_normalize(x),x)

def test_threshold_above():
    m=patched_module();g=torch.tensor([.1,-.4,.7],dtype=torch.float64);x=torch.tensor([2e-6,0.,0.],dtype=torch.float64,requires_grad=True);ref=torch.autograd.grad((x/x.norm())@g,x)[0];assert torch.allclose(m._population_vjp(x.detach(),g),ref,rtol=1e-10,atol=1e-10)
