"""M73 separate context keys and lexical values; formulation consistency
within the same observed physical source (not independent evidence).
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .directed_role_geometry import batch,loss
class FactoredRole(nn.Module):
    def __init__(self,vocab):
        super().__init__();self.values=nn.Embedding(vocab+1,64,padding_idx=0);self.keys=nn.Embedding(vocab+1,64,padding_idx=0)
        self.context=nn.GRU(128,32,batch_first=True,bidirectional=True);self.head=nn.Linear(64,2);self.field=nn.Linear(64,256)
    def forward(self,ids,mask):
        values=self.values(ids);keys=torch.cat((values,self.keys(ids)),dim=-1)
        pack=nn.utils.rnn.pack_padded_sequence(keys,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        h,_=self.context(pack);h,_=nn.utils.rnn.pad_packed_sequence(h,batch_first=True,total_length=ids.shape[1])
        a=F.softmax(self.head(h).masked_fill(~mask[:,:,None],-1e9),dim=1);z=torch.einsum('btr,btd->brd',a,values)
        return self.field(z),z,a
def fit_factored(fitseq,fit_y,calseq,cal_y,groups,seed,*,epochs=35,consistency=0.):
    torch.manual_seed(seed);torch.set_num_threads(1);rng=np.random.default_rng(seed);vocab={t:i+2 for i,t in enumerate(sorted(set(t for r in fitseq for t in r)))}
    model=FactoredRole(len(vocab)+1);opt=torch.optim.Adam(model.parameters(),lr=.004,weight_decay=1e-4);tx,tm=batch(fitseq,vocab);target=torch.from_numpy(np.asarray(fit_y,np.float32));cx,cm=batch(calseq,vocab);cy=torch.from_numpy(np.asarray(cal_y,np.float32))
    blocks={}
    for i,g in enumerate(groups):blocks.setdefault(g,[]).append(i)
    blocks=list(blocks.values());best=None;history=[]
    for epoch in range(epochs+1):
        if epoch:
            order=rng.permutation(len(blocks))
            for i in range(0,len(order),8):
                selected=[blocks[j] for j in order[i:i+8]];ix=sum(selected,[]);p,z,a=model(tx[ix],tm[ix]);l=loss(p,target[ix]);variance=[];offset=0
                for r in selected:
                    q=z[offset:offset+len(r)];offset+=len(r);variance.append((q-q.mean(0)).square().mean())
                if consistency:l=l+consistency*torch.stack(variance).mean()
                opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        with torch.no_grad():p,*_=model(cx,cm);val=float(loss(p,cy));history.append(val)
        if best is None or val<best[0]:best=(val,epoch,{k:v.detach().clone() for k,v in model.state_dict().items()})
    model.load_state_dict(best[2]);return model,vocab,best[1],history
