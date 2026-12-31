"""M67 non-commercial research semantic prior from official SICK splits.
Human rated relatedness is a separate source of knowledge, not sensor
grounding or entailment. No pretrained word/sentence embeddings.
"""
import csv
from hashlib import sha256
from pathlib import Path
import numpy as np
from .grounded_token_geometry import features,vocabulary
SICK_SHA='336a65a94eb678515b61c402fce99f6babe9980b36a9d846c8edc871f330e002'
def load(path):
    if sha256(Path(path).read_bytes()).hexdigest()!=SICK_SHA:raise ValueError('SICK institutional mirror pin')
    rows={s:[] for s in ('TRAIN','TRIAL','TEST')}
    with open(path,encoding='utf-8') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            rows[r['SemEval_set']].append((r['sentence_A'],r['sentence_B'],float(r['relatedness_score']),r['entailment_label']))
    assert [len(rows[x]) for x in ('TRAIN','TRIAL','TEST')]==[4439,495,4906]
    return rows

def encode_texts(texts,n,vocab=None):
    ids={t:tuple(n.ids(t)) for t in texts};pieces={v:k for k,v in n.t._worker_bpe_state()[0].items()};fs={t:features(q,pieces,'composed') for t,q in ids.items()}
    if vocab is None:vocab=vocabulary(fs.values())
    encoded={}
    for t,r in fs.items():
        v=[(vocab[k],float(w)) for k,w in r.items() if k in vocab];norm=np.sqrt(sum(w*w for k,w in v))
        encoded[t]=(np.array([j for j,w in v],np.int64),np.array([w/max(norm,1e-12) for j,w in v],np.float32))
    return ids,encoded,vocab

def bag_batch(texts,encoded):
    import torch
    data=[encoded[t] for t in texts];idx=np.concatenate([a for a,b in data]) if data else np.empty(0,np.int64);w=np.concatenate([b for a,b in data]) if data else np.empty(0,np.float32);offset=np.r_[0,np.cumsum([len(a) for a,b in data])].astype(np.int64)
    return torch.from_numpy(idx),torch.from_numpy(offset),torch.from_numpy(w)

def torch_embed(table,texts,encoded):
    import torch
    i,o,w=bag_batch(texts,encoded)
    return torch.nn.functional.normalize(table(i,o,per_sample_weights=w),dim=1,eps=1e-8)

def train_prior(rows,encoded,vocab,seed,*,shuffled=False,epochs=15):
    import torch
    torch.manual_seed(seed);torch.set_num_threads(1);rng=np.random.default_rng(seed)
    table=torch.nn.EmbeddingBag(len(vocab),64,mode='sum',include_last_offset=True)
    torch.nn.init.normal_(table.weight,0,.1);opt=torch.optim.Adam(table.parameters(),lr=.004,weight_decay=1e-5)
    train=rows['TRAIN'];labels=np.asarray([(r[2]-3)/2 for r in train],np.float32)
    if shuffled:labels=labels[rng.permutation(len(labels))]
    def predict(part):
        with torch.no_grad():return np.concatenate([(torch_embed(table,[r[0] for r in part[i:i+256]],encoded)*torch_embed(table,[r[1] for r in part[i:i+256]],encoded)).sum(1).numpy() for i in range(0,len(part),256)])
    best=None;history=[]
    for epoch in range(epochs+1):
        if epoch:
            order=rng.permutation(len(train))
            for i in range(0,len(order),128):
                ix=order[i:i+128];batch=[train[j] for j in ix];a=torch_embed(table,[r[0] for r in batch],encoded);b=torch_embed(table,[r[1] for r in batch],encoded);score=(a*b).sum(1);loss=(score-torch.from_numpy(labels[ix])).square().mean();opt.zero_grad();loss.backward();opt.step()
        pred=predict(rows['TRIAL']);gold=np.asarray([(r[2]-3)/2 for r in rows['TRIAL']]);loss=float(np.mean((pred-gold)**2));history.append(loss)
        if best is None or loss<best[0]:best=(loss,epoch,table.weight.detach().clone())
    with torch.no_grad():table.weight.copy_(best[2])
    return table,history,best[1]
def embed_numpy(texts,encoded,weight):
    ans=[]
    for t in texts:
        i,w=encoded[t];v=(weight[i]*w[:,None]).sum(0) if len(i) else np.zeros(64,np.float32);ans.append(v/max(np.linalg.norm(v),1e-12))
    return np.stack(ans)
