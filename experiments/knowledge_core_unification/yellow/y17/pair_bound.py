"""Non-deployable analytic lower bound for two fixed actual native pair reads."""
import argparse,base64,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
def req(v,m):
    if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def minimum_pair_norm(a,b,r,s):
    A=np.stack((np.asarray(a,np.float64),np.asarray(b,np.float64)));d=np.asarray((r,s),np.float64)
    req(A.ndim==2 and A.shape[0]==2 and np.isfinite(A).all()and np.isfinite(d).all()and np.all(np.linalg.norm(A,axis=1)>1e-12),'finite nondegenerate pair')
    # Enumerate KKT active sets; origin feasible, one active, or both active.
    cand=[]
    def add(u,active):
        if np.all(A@u>=d-1e-9*max(1.,np.max(np.abs(d)))):cand.append((float(np.linalg.norm(u)),active))
    add(np.zeros(A.shape[1]),'none')
    for i in range(2):
        if d[i]>0:add(A[i]*(d[i]/(A[i]@A[i])),'single'+str(i))
    G=A@A.T
    if np.linalg.matrix_rank(G,tol=1e-13*np.max(np.abs(G)))==2:
        lam=np.linalg.solve(G,d)
        if np.min(lam)>=-1e-10:add(A.T@lam,'both')
    if not cand:return None,'infeasible_or_numerically_singular'
    return min(cand,key=lambda q:q[0])
def raw_vec(t):
    x=base64.b64decode(t['b64'],validate=True);req(sha(x)==t['sha256']and t['dtype']=='float32','raw feature integrity')
    v=np.frombuffer(x,dtype='<f4').copy().reshape(t['shape']);req(v.shape==(516,)and np.isfinite(v).all(),'actual native feature shape')
    return v
def scores(q):
    b=base64.b64decode(q['score_f32_b64'],validate=True);req(sha(b)==q['score_f32_sha256'],'full score SHA')
    v=np.frombuffer(b,dtype='<f4');req(v.shape==(50257,)and np.isfinite(v).all(),'complete full vocab')
    return v
def one(r):
    q=r['ranks'][0];req(q['position']==0,'native onset')
    if not q['eventful']:return None
    d=next(x for x in r['events']if x['stage']=='decoder_component'and x['pos']==0)
    x=raw_vec(d['read']);req(data_sha256(torch.from_numpy(x))==q['feature_sha256'],'actual native decoder feature digest')
    s=scores(q);req(int(s.argmax())==q['winner']and q['target']==r['expected'][0] and q['native_linear_max_abs_error']<=2e-6,'actual native onset winner & linear scores')
    return x.astype(np.float64),s.astype(np.float64),q['target'],q['winner'],q['feature_sha256'],q['score_f32_sha256']
def analyze(path):
    h=hashlib.sha256();panels={};start=terminal=None;updates=[]
    with open(path,'rb')as f:
        for l in f:
            h.update(l);r=json.loads(l)
            if r['stage']=='start':start=r
            elif r['stage']=='terminal':terminal=r
            elif r['stage']=='panel'and r['tag']=='post-A':panels[r['mode'],r['key']]=r
            elif r['stage']=='writer'and r['receipt']['scored']:updates.append(r['receipt']['w_applied'])
    req(start is not None and terminal is not None and terminal['status']=='COMPLETE','complete actual raw owner')
    result=[]
    for mode in sorted({m for m,k in panels}):
        for i in range(4):
            k1=f'held-0-{i}-giver';k2=f'held-1-{i}-giver';A=one(panels[mode,k1]);B=one(panels[mode,k2])
            if A is None or B is None:
                result.append(dict(mode=mode,pair=i,status='eventless'));continue
            x,s,t,w,fh,sh=A;y,v,p,z,fh2,sh2=B;req(t!=p,'distinct actual target pair evaluation')
            ma=float(s[t]-s[p]);mb=float(v[p]-v[t]);co=float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))
            bounds={}
            for delta in (0.,.05):
                norm,active=minimum_pair_norm(x,-y,delta-ma,delta-mb)
                bounds[str(delta)]=dict(minimum_difference_norm=norm,frobenius_lower_bound=norm/math.sqrt(2)if norm is not None else None,active=active)
            result.append(dict(mode=mode,pair=i,status='eventful',cosine=co,read_norms=[float(np.linalg.norm(x)),float(np.linalg.norm(y))],competing_margin=[ma,mb],content_eos=[float(s[t]-s[50256]),float(v[p]-v[50256])],correct_onsets=[w==t,z==p],exact_pair=bool(panels[mode,k1]['exact']and panels[mode,k2]['exact']),feature_hashes=[fh,fh2],score_hashes=[sh,sh2],bounds=bounds))
    return dict(seed=start['seed'],regime=start['regime'],raw_sha256=h.hexdigest(),median_native_applied_update=float(np.median(updates)),pairs=result,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    torch.set_num_threads(1)
    data=[analyze(f)for f in a.raw]
    with a.out.open('x')as f:json.dump(data,f,indent=2,sort_keys=True);f.write('\n')
    print(len(data),sum(len(d['pairs'])for d in data),'actual pair diagnostics')
if __name__=='__main__':main()
