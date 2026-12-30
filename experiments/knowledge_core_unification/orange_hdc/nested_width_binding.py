"""Fresh detached dyadic Gaussian basis; no change to trained owners."""
import hashlib,torch,math

def generator(seed,domain):
    if type(seed)is not int or not 0<=seed<2**63:raise ValueError("seed")
    return torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f'nested-width-v1:{seed}:{domain}'.encode()).digest()[:8],'little')%(2**63))
def init(width,seed):
    if type(width)is not int or width not in (128,256,512,1024,2048,4096):raise ValueError("dyadic whole groups")
    E=torch.randn((1,128,256),generator=generator(seed,'basis'),dtype=torch.float32)/math.sqrt(128)
    T=torch.randn((256,128),generator=generator(seed,'temporal'),dtype=torch.float32)/16
    while E.shape[0]*128<width:
        old_width=E.shape[0]*128
        R=torch.randn(E.shape,generator=generator(seed,f'split-{old_width}'),dtype=E.dtype)/(2*math.sqrt(old_width))
        left=E*.5+R;right=E-left
        E=torch.stack((left,right),dim=1).reshape(-1,128,256)
    return E,T
def binding(x,E,mode):
    if x.ndim!=2 or x.shape[1]!=128 or E.ndim!=3 or E.shape[1:]!=(128,256)or x.dtype!=torch.float32 or E.dtype!=x.dtype or not torch.isfinite(x).all() or not torch.isfinite(E).all():raise ValueError("native-formula domain")
    u=x@E.sum(0)
    if mode=='square':z=u.square()
    elif mode=='absolute':z=u.abs()
    elif mode=='linear':z=u
    elif mode=='signed_square':z=u*u.abs()
    else:raise ValueError("mode")
    if not torch.isfinite(z).all():raise ValueError("nonfinite projected code")
    n=z.norm(dim=1,keepdim=True)
    if not torch.isfinite(n).all():raise ValueError("nonfinite projected norm")
    return z/n.clamp_min(1e-12)
