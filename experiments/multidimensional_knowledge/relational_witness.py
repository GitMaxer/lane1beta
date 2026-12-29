"""Wave11: exact sensory aliases and independently observed relational witnesses.

One known gallery, learned local identity chart, and an independently learned
neighbor anchor inventory. Relations are learned from actually generated training
endpoint observations, not injected answer labels at inference. Two relation
types with random independent endpoint identity distributions. Distinguish:
geometric candidates, matching observed edges, independent binding evidence.
Exact coherent alias remains impossible, and mixed provenance is explicitly
negative. All synthetic; external grouping is part of experimental protocol.
"""
import argparse,json
from pathlib import Path
import numpy as np
from pair_geometry import make
from chart_multiview import fit
from chart_group_calibration import grouped_queries,group_threshold
from chart_anchor_evidence import support
from chart_kernel import normdist

def learn_edge_inventory(g,neighbors,known_ids,edge_truth,sigma=.12):
    # Neighbor observations are raw noisy points; known training neighbor
    # identities ground the inventory, query endpoint IDs are never supplied.
    n=len(neighbors)
    train=neighbors[:,None,:]+g.normal(0,sigma,(n,4,neighbors.shape[1]))
    centers=train.mean(1)
    # A training relation has one source ID (gallery registration) and two
    # actually observed endpoint readings per relation. Build only consensus.
    edges=np.full((len(known_ids),2),-1)
    for k in range(2):
        x=neighbors[edge_truth[:,k],None,:]+g.normal(0,sigma,(len(known_ids),2,neighbors.shape[1]))
        pred=normdist(x.reshape(-1,neighbors.shape[1]),centers).argmin(1).reshape(len(known_ids),2)
        same=pred[:,0]==pred[:,1]
        edges[same,k]=pred[same,0]
    return centers,edges

def endpoint_readings(g,neighbors,truth,sigma):
    # Independent acquisition noise, fixed actual latent endpoint for each row.
    x=neighbors[truth[:, :, None],:]+g.normal(0,sigma,(len(truth),2,2,neighbors.shape[1]))
    return x

def endpoint_decode(x,centers):
    d=normdist(x.reshape(-1,x.shape[-1]),centers).reshape(x.shape[:-1]+(len(centers),))
    pred=d.argmin(-1)
    agreed=pred[:,:,0]==pred[:,:,1]
    return np.where(agreed,pred[:,:,0],-1)

def classify(q,s,ids,edges,obs,threshold,gate):
    # Per acquisition (8 correlated views), independently choose nearest
    # geometric candidate, then enforce required edge witnesses.
    nq=len(q);v=q.reshape(-1,q.shape[-1])
    d=normdist(v,s.mean(1)).reshape(nq,q.shape[1],-1)
    a=d.argmin(-1)
    best=np.take_along_axis(d,a[:,:,None],axis=-1)[:,:,0]
    if gate=='geometry':
        ok=best<threshold
    else:
        matches=(edges[None,:,:]==obs[:,None,:])&(obs[:,None,:]>=0)
        if gate=='one':
            eligible=matches[:,:,0]
        elif gate in ('two','two_graph_only'):
            eligible=matches.all(-1)
        elif gate=='either':
            eligible=matches.any(-1)
        else:raise ValueError(gate)
        if gate=='two_graph_only':
            a=np.repeat(eligible.argmax(-1)[:,None],d.shape[1],axis=1)
            ok=np.repeat((eligible.sum(-1)==1)[:,None],d.shape[1],axis=1)
        else:
            dd=np.where(eligible[:,None,:],d,np.inf)
            a=dd.argmin(-1);best=np.take_along_axis(dd,a[:,:,None],axis=-1)[:,:,0]
            ok=best<threshold
    return ids[a],ok

def measure(q,source_truth,s,ids,edges,witness,threshold,gate):
    selected,accepted=classify(q,s,ids,edges,witness,threshold,gate)
    correct=selected==source_truth[:,None]
    return dict(correct_accepted=float((accepted&correct).mean()),wrong_accepted=float((accepted&~correct).mean()),
                source_any_accepted=float(accepted.any(1).mean()),accepted=float(accepted.mean()))

def run(seed,mode,noise=.12):
    # 48 fit IDs, 32 known gallery IDs, 256 unknown calibration, 128 test unknown.
    x,i,j,r=make(seed,mode,n=464,nrep=8)
    tr=(i<48)&((j-i)%8>=2);z,_=fit(x,i,j,tr)
    ids=np.arange(48,80);cal=np.arange(80,336);test=np.arange(336,464)
    s=support(z,i,j,r,ids,'cross')
    qk=grouped_queries(z,i,j,r,ids);qc=grouped_queries(z,i,j,r,cal);qu=grouped_queries(z,i,j,r,test)
    # Marginal source-level gate uses exact fixed gallery. Edge filtering only
    # removes possible candidates, never relaxes geometry threshold.
    dist_cal=normdist(qc.reshape(-1,qc.shape[-1]),s.mean(1)).min(1).reshape(len(cal),-1).min(1)
    threshold,bound=group_threshold(dist_cal)
    g=np.random.default_rng(seed+30000)
    neighbors=g.normal(size=(32,32));neighbors/=np.linalg.norm(neighbors,axis=1,keepdims=True)
    truth=g.integers(0,len(neighbors),(len(ids),2))
    centers,edges=learn_edge_inventory(g,neighbors,ids,truth)
    wk=endpoint_decode(endpoint_readings(g,neighbors,truth,noise),centers)
    wu=endpoint_decode(endpoint_readings(g,neighbors,g.integers(0,len(neighbors),(len(test),2)),noise),centers)
    # Unknown exact sensory aliases: all source geometry equals known gallery
    # query observations. Witnesses may be independent, partially correlated
    # or fully observationally indistinguishable. These are separate panels.
    alias_index=g.permutation(len(ids))
    alias=qk[alias_index].copy()
    independent=g.integers(0,len(neighbors),(len(ids),2))
    partial=independent.copy();partial[:,0]=truth[alias_index,0]
    coherent=truth[alias_index].copy()
    panels={'known':(qk,ids,wk),'independent_unknown':(qu,test,wu),
            'alias_independent':(alias,np.arange(900,900+len(ids)),endpoint_decode(endpoint_readings(g,neighbors,independent,noise),centers)),
            'alias_partial':(alias,np.arange(900,900+len(ids)),endpoint_decode(endpoint_readings(g,neighbors,partial,noise),centers)),
            'alias_coherent':(alias,np.arange(900,900+len(ids)),endpoint_decode(endpoint_readings(g,neighbors,coherent,noise),centers))}
    # Actual source-level mixed provenance is a separate stress panel:
    # legitimate individual endpoints from two different known acquisitions.
    mixed=wk.copy();mixed[:,1]=wk[np.roll(np.arange(len(ids)),1),1]
    panels['mixed_witness']=(qk,ids,mixed)
    out={}
    for gate in ('geometry','one','either','two','two_graph_only'):
        out[gate]={name:measure(q,labels,s,ids,edges,w,threshold,gate) for name,(q,labels,w) in panels.items()}
    return dict(source_bound=bound,threshold=float(threshold),
        training_edges_known=float((edges>=0).mean()),training_edge_accuracy=float((edges==truth).mean()),
        heldout_endpoint_accuracy=float((wk==truth).mean()),gate=out)

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[2927,2953,2969,2999,3011]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    res={m:{str(s):run(s,m) for s in a.seeds} for m in ['additive','overlap','nonlinear']}
    a.output.write_text(json.dumps(res,indent=2))
    for mode,c in res.items():
        print(mode)
        for tag in next(iter(c.values()))['gate']:
            print(tag,{name:round(float(np.mean([v['gate'][tag][name]['source_any_accepted'] for v in c.values()])),4) for name in ['known','independent_unknown','alias_independent','alias_partial','alias_coherent','mixed_witness']},
                  'known_correct',round(float(np.mean([v['gate'][tag]['known']['correct_accepted'] for v in c.values()])),4))
if __name__=='__main__':main()
