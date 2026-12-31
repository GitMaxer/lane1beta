"""M74 grounded lexical state values and independently learned role routing.
Atomic lexical witnesses are paired with actual measured before/after
states from disjoint participants. Values+diagnostic field frozen during
ordered clause training; only routing parameters learn roles.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .directed_role_geometry import batch,loss
class AtomicRole(nn.Module):
    def __init__(self,vocab,mode='ordered'):
        super().__init__();self.mode=mode
        self.values=nn.Embedding(vocab+1,64,padding_idx=0)
        self.field=nn.Linear(64,256);self.keys=nn.Embedding(vocab+1,32,padding_idx=0)
        self.register_buffer('witnessed',torch.zeros(vocab+1,dtype=torch.bool))
        if mode=='ordered':self.context=nn.GRU(96,32,batch_first=True,bidirectional=True)
        else:self.context=nn.Linear(96,64)
        self.head=nn.Linear(64,2)
    def atomic(self,ids,mask):
        v=self.values(ids);z=(v*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True);return self.field(z)
    def forward(self,ids,mask):
        v=self.values(ids);keys=torch.cat((self.keys(ids),v),dim=-1)
        if self.mode=='ordered':
            pack=nn.utils.rnn.pack_padded_sequence(keys,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
            k,_=self.context(pack);k,_=nn.utils.rnn.pad_packed_sequence(k,batch_first=True,total_length=ids.shape[1])
        else:k=torch.tanh(self.context(keys))
        live=mask&self.witnessed[ids];a=F.softmax(self.head(k).masked_fill(~live[:,:,None],-1e9),dim=1)*live[:,:,None]
        # All-unknown terms produce no role value; caller should abstain.
        z=torch.einsum('btr,btd->brd',a,v)
        return self.field(z),z,a,live.any(1)
def train_atomic(atomic_seq,atomic_y,fit_seq,fit_y,cal_seq,cal_y,seed,mode,*,shuffle=False,atomic_epochs=35,role_epochs=35):
    torch.manual_seed(seed);torch.set_num_threads(1);rng=np.random.default_rng(seed)
    vocab={t:i+2 for i,t in enumerate(sorted(set(t for r in atomic_seq+fit_seq for t in r)))}
    m=AtomicRole(len(vocab)+1,mode);ax,am=batch(atomic_seq,vocab);ay=np.asarray(atomic_y,np.float32)
    if shuffle:ay=ay[rng.permutation(len(ay))]
    ay=torch.from_numpy(ay);m.witnessed[ax[am].unique()]=True
    opt=torch.optim.Adam([*m.values.parameters(),*m.field.parameters()],lr=.008,weight_decay=1e-4)
    for _ in range(atomic_epochs):
        order=rng.permutation(len(ay))
        for i in range(0,len(order),32):
            ix=order[i:i+32];err=(m.atomic(ax[ix],am[ix])-ay[ix]).square().mean();opt.zero_grad();err.backward();opt.step()
    with torch.no_grad():m.values.weight[~m.witnessed]=0
    for p in list(m.values.parameters())+list(m.field.parameters()):p.requires_grad_(False)
    frozen=(m.values.weight.detach().clone(),m.field.weight.detach().clone(),m.field.bias.detach().clone())
    x,mask=batch(fit_seq,vocab);y=torch.from_numpy(np.asarray(fit_y,np.float32));cx,cm=batch(cal_seq,vocab);cy=torch.from_numpy(np.asarray(cal_y,np.float32))
    opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=.004,weight_decay=1e-4);best=None;history=[]
    for epoch in range(role_epochs+1):
        if epoch:
            order=rng.permutation(len(y))
            for i in range(0,len(y),32):
                ix=order[i:i+32];p,*_=m(x[ix],mask[ix]);l=loss(p,y[ix]);opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],2.);opt.step()
        with torch.no_grad():p,*_=m(cx,cm);val=float(loss(p,cy));history.append(val)
        if best is None or val<best[0]:best=(val,epoch,{k:v.detach().clone() for k,v in m.state_dict().items()})
    m.load_state_dict(best[2]);assert all(torch.equal(a,b) for a,b in zip(frozen,(m.values.weight,m.field.weight,m.field.bias)))
    return m,vocab,best[1],history
def predict(m,vocab,sequences):
    x,mask=batch(sequences,vocab)
    with torch.no_grad():p,z,a,live=m(x,mask)
    return p.numpy(),z.numpy(),a.numpy(),live.numpy()
