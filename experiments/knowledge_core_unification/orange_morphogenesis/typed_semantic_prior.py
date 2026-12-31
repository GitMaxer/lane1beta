"""M70 learned 32D relatedness +32D pair-congruence geometry.
Symmetric entailment-category contrast does NOT establish logical equivalence
or directional entailment. Content and opposition can remain distinct.
Noncommercial SICK research only.
"""
import numpy as np
from .sick_semantic_prior import torch_embed,bag_batch

def halves(table,texts,encoded):
    import torch
    i,o,w=bag_batch(texts,encoded);v=table(i,o,per_sample_weights=w)
    return torch.nn.functional.normalize(v[:,:32],dim=1,eps=1e-8),torch.nn.functional.normalize(v[:,32:],dim=1,eps=1e-8)
def train(rows,encoded,vocab,seed,*,epochs=15):
    import torch
    torch.manual_seed(seed);torch.set_num_threads(1);rng=np.random.default_rng(seed)
    table=torch.nn.EmbeddingBag(len(vocab),64,mode='sum',include_last_offset=True);torch.nn.init.normal_(table.weight,0,.1)
    opt=torch.optim.Adam(table.parameters(),lr=.004,weight_decay=1e-5);classes={'ENTAILMENT':1.,'NEUTRAL':0.,'CONTRADICTION':-1.}
    def labels(part):return np.array([[(r[2]-3)/2,classes[r[3]]] for r in part],np.float32)
    def predict(part):
        with torch.no_grad():
            z=[]
            for i in range(0,len(part),256):
                batch=part[i:i+256];a=halves(table,[r[0] for r in batch],encoded);b=halves(table,[r[1] for r in batch],encoded);z.append(torch.stack([(x*y).sum(1) for x,y in zip(a,b)],dim=1).numpy())
            return np.concatenate(z)
    fit=rows['TRAIN'];y=labels(fit);best=None;history=[]
    # Balanced pair category loss, avoid collapse to dominant neutral.
    labels0=y[:,1];freq={v:max(1,int(sum(labels0==v))) for v in (-1.,0.,1.)};weight=np.array([len(y)/(3*freq[v]) for v in labels0],np.float32)
    for epoch in range(epochs+1):
        if epoch:
            order=rng.permutation(len(fit))
            for i in range(0,len(order),128):
                ix=order[i:i+128];batch=[fit[j] for j in ix];a=halves(table,[r[0] for r in batch],encoded);b=halves(table,[r[1] for r in batch],encoded);p=torch.stack([(x*y).sum(1) for x,y in zip(a,b)],dim=1);err=(p-torch.from_numpy(y[ix])).square()
                loss=err[:,0].mean()+(err[:,1]*torch.from_numpy(weight[ix])).mean();opt.zero_grad();loss.backward();opt.step()
        err=(predict(rows['TRIAL'])-labels(rows['TRIAL']))**2;loss=float(err[:,0].mean()+np.mean([err[labels(rows['TRIAL'])[:,1]==c,1].mean() for c in (-1.,0.,1.)]));history.append(loss)
        if best is None or loss<best[0]:best=(loss,epoch,table.weight.detach().clone())
    with torch.no_grad():table.weight.copy_(best[2])
    return table,history,best[1]
def embed_halves(texts,encoded,w):
    out=[]
    for t in texts:
        i,v=encoded[t];z=(w[i]*v[:,None]).sum(0) if len(i) else np.zeros(64,np.float32);out.append(np.r_[z[:32]/max(np.linalg.norm(z[:32]),1e-12),z[32:]/max(np.linalg.norm(z[32:]),1e-12)])
    return np.stack(out)
