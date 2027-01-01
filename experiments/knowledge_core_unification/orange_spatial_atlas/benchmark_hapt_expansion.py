"""A09: nested source-supplied extension versus width alone.
No identity recovery from 64D. Extended source channels must be observed.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .benchmark_hapt_atlas import load,descriptor,PHRASES,HAPT_SHA,pairs,rawdist
from .geometry import make_geometry
from .benchmark_hapt_retrieval import panel
from .retentive_weights import calibrate_retentive

def run(path):
    events,users=load(path);records=[(u,a,*descriptor(events[u,a]))for u in users for a in PHRASES]
    user=np.array([r[0]for r in records]);x=np.stack([r[2]for r in records]);raw=np.stack([r[3]for r in records]);rows=[]
    for seed in range(7901,7913):
        rng=np.random.default_rng(seed);u=rng.permutation(users);ids=[np.flatnonzero(np.isin(user,z))for z in (u[:12],u[12:19],u[19:])]
        f,c,h=[pairs(z,user,rng)for z in ids];scale=float(np.median(rawdist(raw[f[0]],raw[f[1]])))
        def obs(p):return np.exp(-rawdist(raw[p[0]],raw[p[1]])/scale)
        fy,cy,hy=map(obs,(f,c,h))
        base=make_geometry(seed+10000,"dense");g,_=calibrate_retentive(base,x[f[0]],x[f[1]],fy,x[c[0]],x[c[1]],cy,packed=True,repaired=True)
        C=g.encode(x)
        # PCA: FIT participant source records only, no pair target or class.
        mu=raw[ids[0]].mean(0);_,_,V=np.linalg.svd(raw[ids[0]]-mu,full_matrices=False)
        V=V[:16].T;P=(raw-mu)@V
        # The exact prefix is kept. Each extension band uses the source
        # projection as new measured information, not an inverse of 64D.
        W=rng.normal(size=(16,224))*np.sqrt(2/scale)
        phase=P@W;source=np.stack((np.cos(phase),np.sin(phase)),axis=-1).reshape(len(x),448)/np.sqrt(32)
        for width in (256,512):
            n=width-64
            E=np.concatenate((C,source[:,:n]),axis=1);assert np.array_equal(E[:,:64],C)
            # Width-only baseline encodes identical original 5D fields
            # using independent dense harmonic bands, same 64D prefix.
            wide=make_geometry(seed+10000,"dense",dimension=width)
            B=np.concatenate((C,wide.encode(x)[:,64:]),axis=1);assert np.array_equal(B[:,:64],C)
            for name,Z in (("source_fpe",E),("width_only",B),("base64",C)):
                z=Z/np.sqrt(Z.shape[1]/64)
                K=z@z.T
                # score by row ID, since source identity is separate from x.
                i,j=np.meshgrid(ids[2],ids[2],indexing="ij")
                d=rawdist(raw[i],raw[j]);same=user[i]==user[j];d[same]=np.inf;want=d.argmin(1)
                s=K[i,j];s[same]=-np.inf;order=np.argsort(-s,axis=1,kind="stable")
                rows.append(dict(seed=seed,width=width,name=name,rmse=float(np.sqrt(np.mean((K[h[0],h[1]]-hy)**2))),
                    top1=int(np.sum(order[:,0]==want)),top5=int(np.sum(np.any(order[:,:5]==want[:,None],axis=1))),queries=len(i),
                    chart_bytes=int(base.omega.nbytes+64+(V.nbytes+mu.nbytes+W[:,:n//2].nbytes if name=="source_fpe" else wide.omega[32:].nbytes if name=="width_only" else 0)),
                    point_fp32_bytes=int(Z.shape[1]*4)))
            # Raw PCA and random linear projection of the SAME full raw
            # source, substantially smaller point payload; stronger controls.
            J=rng.normal(size=(raw.shape[1],width))/np.sqrt(width);R=raw@J
            for name,Z,metadata in (("raw_pca16",P,V.nbytes+mu.nbytes),("raw_random",R,J.nbytes)):
                D=rawdist(Z[:,None,:],Z[None,:,:]);K=np.exp(-D/scale)
                i,j=np.meshgrid(ids[2],ids[2],indexing="ij");d=rawdist(raw[i],raw[j]);same=user[i]==user[j];d[same]=np.inf;want=d.argmin(1);s=K[i,j];s[same]=-np.inf;order=np.argsort(-s,axis=1,kind="stable")
                rows.append(dict(seed=seed,width=width,name=name,rmse=float(np.sqrt(np.mean((K[h[0],h[1]]-hy)**2))),
                    top1=int(np.sum(order[:,0]==want)),top5=int(np.sum(np.any(order[:,:5]==want[:,None],axis=1))),queries=len(i),
                    chart_bytes=int(metadata),point_fp32_bytes=int(Z.shape[1]*4)))
    summary={}
    for width in (256,512):
        for name in sorted({r["name"]for r in rows}):
            z=[r for r in rows if r["width"]==width and r["name"]==name];n=sum(r["queries"]for r in z)
            summary[f"{width}/{name}"]=dict(rmse=float(np.mean([r["rmse"]for r in z])),top1=sum(r["top1"]for r in z)/n,top5=sum(r["top5"]for r in z)/n,chart_bytes=z[0]["chart_bytes"],point_fp32_bytes=z[0]["point_fp32_bytes"])
    return dict(scope="same real HAPT source, FIT-only PCA additional measurements not inferred from 64D, no runtime",archive_sha=HAPT_SHA,rows=rows,summary=summary)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True);a=p.parse_args()
    d=run(a.hapt);Path(__file__).with_name("A09_RESULTS.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")
    print(json.dumps(d["summary"],indent=2))
