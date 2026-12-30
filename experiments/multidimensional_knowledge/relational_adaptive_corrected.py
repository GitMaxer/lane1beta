"""Wave12: costed independent relational probing over geometry candidate sets.
Synthetic controlled available witness inventory, observed noisy sensor
endpoints, no target IDs in policy. All source groups supplied; actual source
identity only evaluation. Greedy choice uses current candidate partition and
known observed training edge frequencies, never unknown/test labels. Coherent
alias remains impossible. Compare fixed, random and adaptive under equal gates.
"""
import argparse,json
from pathlib import Path
import numpy as np
from relational_witness import normdist

def learn(g,n=64,channels=4):
    # Raw endpoint sensor dictionary grounded by repeated observed examples.
    centers=g.normal(size=(32,32));centers/=np.linalg.norm(centers,axis=1,keepdims=True)
    observed=centers[:,None,:]+g.normal(0,.1,(32,4,32));bank=observed.mean(1)
    # First two relations deliberately low cardinality; later diverse and costly.
    cardinalities=[4,8,16,32]
    truth=np.column_stack([g.integers(0,k,n)for k in cardinalities])
    # Actual train endpoint observations, not an oracle edge table at query.
    s=centers[truth[:,:,None]]+g.normal(0,.1,(n,channels,2,32))
    d=normdist(s.reshape(-1,32),bank).reshape(n,channels,2,32)
    y=d.argmin(-1);edge=np.where(y[:,:,0]==y[:,:,1],y[:,:,0],-1)
    return centers,bank,truth,edge,cardinalities
def observe(g,centers,bank,truth,sigma):
    n,ch=truth.shape
    x=centers[truth[:,:,None]]+g.normal(0,sigma,(n,ch,2,32))
    y=normdist(x.reshape(-1,32),bank).reshape(n,ch,2,32).argmin(-1)
    return np.where(y[:,:,0]==y[:,:,1],y[:,:,0],-1)
def run_policy(candidates,observations,edges,costs,kind,rng):
    # Candidate rows and available probe measurements are external episode
    # inputs. Only the chosen probe is read and counted by the policy.
    S=np.asarray(candidates,dtype=np.int64);used=[];cost=0.;confirmed=0;bits=0.
    limit={'fixed1':1,'fixed2':2,'fixed4':4}.get(kind,4)
    while len(used)<limit and len(S):
        available=[k for k in range(edges.shape[1])if k not in used]
        if kind.startswith('fixed'):
            k=available[0]
        elif kind=='random':
            k=int(rng.choice(available))
        elif kind in ('greedy','risk_bits'):
            scores=[]
            for k0 in available:
                vals=edges[S,k0];counts=np.bincount(vals[vals>=0],minlength=32)
                # Expected remaining candidates over supported observed edge
                # categories. For singleton, prefer channel with rarer global
                # edge; still use fixed two-confirmed rule (not certainty).
                if len(S)>1:
                    p=counts/max(1,counts.sum())
                    information=1-float((p*p).sum())
                else:
                    v=vals[0];freq=(1+int(np.sum(edges[:,k0]==v)))/(len(edges)+32)
                    information=0 if v<0 else (-np.log2(freq) if kind=='risk_bits' else 1-freq)
                scores.append(information/costs[k0])
            k=available[int(np.argmax(scores))]
        else:raise ValueError(kind)
        used.append(k);cost+=costs[k];value=int(observations[k])
        if value<0:continue
        S=S[edges[S,k]==value]
        confirmed+=1
        # Training-observed marginal frequency, Laplace smoothing. Summed bits
        # is NOT a statistical guarantee if evidence is correlated/forged.
        bits+=-float(np.log2((1+int(np.sum(edges[:,k]==value)))/(len(edges)+32)))
        if len(used)>=limit:break
        if not kind.startswith('fixed') and len(S)==1 and confirmed>=2 and (kind!='risk_bits' or bits>=8.):break
    need={'fixed1':1,'fixed2':2,'fixed4':4}.get(kind,2)
    return (int(S[0]) if len(S)==1 and confirmed>=need and (kind!='risk_bits' or bits>=8.) else -1),len(used),float(cost)
def run(seed,sigma):
    g=np.random.default_rng(seed);n=64
    centers,bank,truth,edges,cards=learn(g,n)
    # Geometry simulates observed coarse candidate group with overlapping
    # representations; no label enters probing; exact alias panels copy same
    # candidate set. Candidate confusion fixed before probes; no geometric
    # certainty or calibrated unknown claim here.
    gallery=g.normal(size=(n,16))
    gallery/=np.linalg.norm(gallery,axis=1,keepdims=True)
    q=gallery+g.normal(0,.14,gallery.shape)
    ranked=np.argsort(normdist(q,gallery),axis=1)[:,:8]
    known_ids=np.arange(n)
    unknown=np.column_stack([g.integers(0,k,n) for k in cards])
    partial=unknown.copy();partial[:,:2]=truth[:,:2]
    coherent=truth.copy()
    panels={'known':(known_ids,truth),'independent_alias':(np.full(n,-1),unknown),
            'partial_alias':(np.full(n,-1),partial),'coherent_alias':(np.full(n,-1),coherent)}
    costs=np.array([1.,1.5,2.,4.]);out={}
    for name,(labels,z)in panels.items():
        obs=observe(g,centers,bank,z,sigma)
        for policy in ('fixed1','fixed2','fixed4','random','greedy','risk_bits'):
            chosen=[];counts=[];spent=[]
            for a,w in zip(ranked,obs):
                c,n0,v=run_policy(a,w,edges,costs,policy,g)
                chosen.append(c);counts.append(n0);spent.append(v)
            pred=np.asarray(chosen);accept=pred>=0
            out[f'{name}_{policy}']=dict(accepted=float(accept.mean()),correct_accepted=float((accept&(pred==labels)).mean()),
                wrong_accepted=float((accept&(pred!=labels)).mean()),views=float(np.mean(counts)),cost=float(np.mean(spent)),
                endpoint_observed_correct=float(np.mean(obs==z)))
    return {'gallery_true_in_top8':float(np.mean(np.any(ranked==known_ids[:,None],1))),
            'edges_observed_correct':float(np.mean(edges==truth)),'out':out}
def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[3137,3163,3181,3191,3203]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    res={str(sig):{str(s):run(s,sig) for s in a.seeds} for sig in (.1,.25,.5)}
    a.output.write_text(json.dumps(res,indent=2))
    for mode,c in res.items():
        print('noise',mode)
        for tag in next(iter(c.values()))['out']:
            print(tag,{k:round(float(np.mean([v['out'][tag][k]for v in c.values()])),4)for k in ['correct_accepted','wrong_accepted','views','cost']})
if __name__=='__main__':main()
