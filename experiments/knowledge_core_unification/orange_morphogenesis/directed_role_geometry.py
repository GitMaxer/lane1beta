"""M72 directed measured before/after roles from ordered BPE source cues.
Two 64D role states with a shared physical target projection. A detached
training probe: not native Mesh readout, speech generation or action execution.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
class RoleNet(nn.Module):
    def __init__(self,vocab,mode='ordered'):
        super().__init__();self.mode=mode
        self.embedding=nn.Embedding(vocab+1,64,padding_idx=0)
        if mode=='ordered':self.context=nn.GRU(64,32,batch_first=True,bidirectional=True)
        self.head=nn.Linear(64,2);self.field=nn.Linear(64,256)
    def forward(self,ids,mask):
        x=self.embedding(ids)
        if self.mode=='ordered':
            # Packed sequence prevents reverse context depending on padding.
            pack=nn.utils.rnn.pack_padded_sequence(x,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
            x,_=self.context(pack);x,_=nn.utils.rnn.pad_packed_sequence(x,batch_first=True,total_length=ids.shape[1])
        logits=self.head(x).masked_fill(~mask[:,:,None],-1e9);a=F.softmax(logits,dim=1)
        role=torch.einsum('btr,btd->brd',a,x)
        return self.field(role),role,a

def batch(sequences,vocab):
    length=max(map(len,sequences));ids=np.zeros((len(sequences),length),np.int64);mask=np.zeros_like(ids,bool)
    for i,r in enumerate(sequences):
        ids[i,:len(r)]=[vocab.get(t,1) for t in r];mask[i,:len(r)]=True
    return torch.from_numpy(ids),torch.from_numpy(mask)

def loss(p,y):
    # Both absolute state and signed directed difference. Counterfactual
    # swapped prediction compared only to its own observed physical target.
    a=(p-y).square().mean((1,2))
    d=(p[:,1]-p[:,0]-(y[:,1]-y[:,0])).square().mean(1)
    reverse=(p.flip(1)-y).square().mean((1,2))
    gap=(y[:,1]-y[:,0]).square().mean(1)/4
    return (a+.5*d+.25*F.relu(a+gap-reverse)).mean()

def fit_role(fitseq,fit_y,calseq,cal_y,seed,mode,*,epochs=35,shuffle=False):
    torch.manual_seed(seed);torch.set_num_threads(1);rng=np.random.default_rng(seed)
    vocab={t:i+2 for i,t in enumerate(sorted(set(t for r in fitseq for t in r)))}
    model=RoleNet(len(vocab)+1,mode);opt=torch.optim.Adam(model.parameters(),lr=.004,weight_decay=1e-4)
    fy=np.asarray(fit_y,np.float32);cy=torch.from_numpy(np.asarray(cal_y,np.float32));perm=rng.permutation(len(fy)) if shuffle else np.arange(len(fy));fy=fy[perm]
    tx,tm=batch(fitseq,vocab);cx,cm=batch(calseq,vocab);target=torch.from_numpy(fy)
    best=None;history=[]
    for epoch in range(epochs+1):
        if epoch:
            model.train();order=rng.permutation(len(fy))
            for i in range(0,len(order),32):
                ix=order[i:i+32];p,*_=model(tx[ix],tm[ix]);l=loss(p,target[ix]);opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        model.eval()
        with torch.no_grad():p,*_=model(cx,cm);val=float(loss(p,cy));history.append(val)
        if best is None or val<best[0]:best=(val,epoch,{k:v.detach().clone() for k,v in model.state_dict().items()})
    model.load_state_dict(best[2]);return model,vocab,best[1],history

def predict_role(model,vocab,sequences):
    x,m=batch(sequences,vocab);model.eval()
    with torch.no_grad():p,z,a=model(x,m)
    return p.numpy(),z.numpy(),a.numpy()
