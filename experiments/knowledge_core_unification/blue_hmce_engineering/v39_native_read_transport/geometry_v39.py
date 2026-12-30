#!/usr/bin/env python3
"""Additive detached audit of actual V39 A24 first-read geometry; no native output reconstruction."""
import argparse,ast,base64,gzip,hashlib,json,sys,struct
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v38_address_read_transport'))
from read_transport import Transport

def require(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def tensor(x,n):
    b=base64.b64decode(x['b64'],validate=True);a=np.frombuffer(b,dtype='<f4').copy();require(a.shape==(n,)and sha(b)==x.get('sha256',x.get('raw_sha')) and np.isfinite(a).all(),'exact archived native tensor');return a,b
def native_hash(b,n):
    raw=str(('torch.float32',(n,))).encode('ascii')+b'\0'+hashlib.sha256(b).digest();return sha(b'ziwago.trainer-handoff.data.v1\0'+b't'+struct.pack('>Q',len(raw))+raw)
def run(path):
    a={};b={};prior={};B=[];h=hashlib.sha256()
    with gzip.open(path,'rb')as f:
        for l in f:
            h.update(l);z=json.loads(l)
            if z['stage']!='v17_actual_free' or z['tag'] not in ('A-pristine','A192','A288','A-after-B','B-after'):continue
            k=z['source_instance_sha'];t=z['tag'];q=next(w for w in z['source_receipts'] if w['stage']=='v17_source_selected');qv,qb=tensor(q['postcleanup'],64);r=z['ranks'][0]
            if t=='A-pristine':prior[k]=z['exact'];continue
            if t=='B-after':B.append((q['selected_row'],sha(qb)));continue
            require(r['eventful']and r['target'] is None,'eventful actual free first read');matches=[]
            for e in z['events']:
                if e['stage']=='decoder_component'and e['pos']==0:
                    x,xb=tensor(e['read'],516)
                    if native_hash(xb,516)==r['feature_sha256'] and e['q']['sha256']==sha(qb):matches.append(x)
            require(matches,'real committed first read');row=dict(q=qv,r=matches[-1],row=q['selected_row'],qsha=sha(qb),dyad=tuple(sorted(ast.literal_eval(q['source_key'])[0])),form=int(z['source_id'].rsplit('-',1)[1]),exact=z['exact'])
            (b if t=='A-after-B' else a)[k]=row
    require(len(a)==len(b)==len(prior)==24 and set(a)==set(b),'complete pre/post old panel')
    same=[k for k in a if a[k]['row']==b[k]['row']and a[k]['qsha']==b[k]['qsha']];addresses={(x['row'],x['qsha'])for x in a.values()};results=[]
    for dyad in sorted({v['dyad']for v in a.values()}):
        fit=[k for k in a if a[k]['dyad']!=dyad and a[k]['form']==0];cal=[k for k in a if a[k]['dyad']!=dyad and a[k]['form']==1];held=[k for k in a if a[k]['dyad']==dyad];require((len(fit),len(cal),len(held))==(4,4,12),'exact split')
        def arr(d,ks,name):return np.stack([d[k][name] for k in ks]).astype(np.float64)
        q=arr(a,fit,'q');x=arr(a,fit,'r');y=arr(b,fit,'r');cq=arr(a,cal,'q');cx=arr(a,cal,'r');cy=arr(b,cal,'r');tq=arr(b,held,'q');tx=arr(a,held,'r');ty=arr(b,held,'r');base=np.linalg.norm(tx-ty,axis=1)
        m=Transport.fit(q,x,y,cq,cx,cy);local=m.propose(tq,scoped=False)[0];mean=(x-y).mean(axis=0);mean*=min(1,m.cap/max(np.linalg.norm(mean),1e-12));cal_base=np.linalg.norm(cx-cy,axis=1);alpha=0.
        for p in (0.25,.5,.75,1.):
            if np.all(np.linalg.norm(cx-cy-p*mean,axis=1)<cal_base-1e-12):alpha=p
        md=np.broadcast_to(alpha*mean,local.shape).copy();rng=np.random.default_rng(3902);sham=np.zeros_like(local)
        for st,en in ((0,64),(64,128),(128,384),(384,512),(512,516)):
            perm=rng.permutation(en-st);sign=rng.choice([-1,1],en-st);sham[:,st:en]=local[:,st:en][:,perm]*sign
            require(np.allclose(np.linalg.norm(sham[:,st:en],axis=1),np.linalg.norm(local[:,st:en],axis=1),atol=1e-12,rtol=0),'block matched norm')
        scope=np.array([k in same and b[k]['row'] is not None for k in held]);local*=scope[:,None];md*=scope[:,None];sham*=scope[:,None]
        def stats(d):
            v=np.linalg.norm(tx-ty-d,axis=1);return dict(mean_l2=float(v.mean()),improved=int((v<base-1e-12).sum()),worsened=int((v>base+1e-12).sum()))
        results.append(dict(held_dyad=dyad,local_alpha=m.alpha,mean_alpha=alpha,scope=int(scope.sum()),stock=stats(np.zeros_like(local)),local=stats(local),independent_mean=stats(md),block_sham=stats(sham),fit_held_address_overlap=len({(a[k]['row'],a[k]['qsha'])for k in fit}&{(a[k]['row'],a[k]['qsha'])for k in held}),cal_held_address_overlap=len({(a[k]['row'],a[k]['qsha'])for k in cal}&{(a[k]['row'],a[k]['qsha'])for k in held})))
    return dict(raw_decompressed_sha256=h.hexdigest(),actual_A_pairs=24,actual_same_rows_q=len(same),actual_B_after_seen=len(B),actual_B_prior_address_overlap=sum(k in addresses for k in B),pre_exact=sum(z['exact']for z in a.values()),post_exact=sum(z['exact']for z in b.values()),genuine_prior=sum(z['exact']and not prior[k]for k,z in a.items()),folds=results,scope='posthoc geometry on exposed fresh seed; full native compensation not executed; no logit or semantic claim')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.raw);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(d,indent=2))
