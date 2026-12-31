"""M293 actual source scale stress of HDC residual compression.
All verified FIT sequences (not capped per actor), CAL three per actor;
explicit source batches <=256. Register only the three actual horizon
receipts needed by this memory task, not unused adjacent transitions.
Two preselected larger-fit actor panels
near residual16 break-even and one smaller, chosen by count not accuracy.
Same actor-distinct retrieval and matched budget raw INT8 baseline.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences,temporal_models
from ..hkb.body import _receipt
from .derived_experience_field import signed

def fit_records(owner,by_pred,preds):
    snapshot=owner.snapshot();_,body=owner.views();records={}
    for k in preds:
        for receipt in by_pred[k]:
            a=body._active.get(receipt[0]);assert a is not None and _receipt(a[0])==receipt and body._atlas.current(body._owner,a[0]);o=a[1]
            if k==preds[0] and o.time%4!=0:continue
            row=records.setdefault((o.group,o.time,o.partition),{});assert k not in row;row[k]=(signed(o.before),signed(o.after))
    fit=[];cal=[];fg=[];cg=[]
    for (g,t,part),row in sorted(records.items()):
        assert set(row)==set(preds);prior=row[preds[0]][0];assert all(np.array_equal(prior,row[k][0]) for k in preds);value=np.stack([prior]+[row[k][1] for k in preds]);(fit if part=='fit' else cal).append(value);(fg if part=='fit' else cg).append(g)
    assert owner.snapshot() is snapshot and not set(fg)&set(cg);return np.stack(fit),np.stack(cal),np.asarray(fg),np.asarray(cg)

def quantize(A):
    A=np.asarray(A,dtype=np.float64);scale=np.maximum(np.max(abs(A),axis=1,keepdims=True)/127.,1e-12).astype(np.float32);q=np.rint(A/scale).clip(-127,127).astype(np.int8);return q,scale

def decode(q,scale):return q.astype(np.float64)*scale.astype(np.float64)

def run(seed,seq):
    owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts=temporal_models(seed,seq,fit_cap=None,cal_cap=3,build_models=False,memory_only=True);snapshot=owner.snapshot();F,C,fg,cg=fit_records(owner,by_pred,preds);_,fr,fc=np.unique(cg,return_inverse=True,return_counts=True);cw=1./fc[fr];_,rr,rc=np.unique(fg,return_inverse=True,return_counts=True);fw=1./rc[rr];raw=F.reshape(len(F),-1);rng=np.random.default_rng(seed+290001);width=128;P,_=np.linalg.qr(rng.normal(size=(width,47)),mode='reduced');roles=rng.choice((-1.,1.),size=(4,width));H=F@P.T;B=np.sum(H*roles[None,:,:],axis=1);bq,bs=quantize(B);bd=decode(bq,bs);base=np.clip((bd[:,None,:]*roles[None,:,:])@P,-1,1).reshape(len(F),-1);residual=raw-base
    # Shared FIT-only PCA basis of cross-talk correction, weighted by actor.
    _,_,V=np.linalg.svd(residual*np.sqrt(fw[:,None]),full_matrices=False)
    _,_,U=np.linalg.svd(raw*np.sqrt(fw[:,None]),full_matrices=False)
    def loss(a,b,weights):return float(np.average(np.mean((a-b)**2,axis=(1,2)),weights=weights))
    def reconstruct(archive):return archive.reshape(len(F),4,47)
    def nearest(archive,x,k):
        score=np.sum((archive[:,0]-x)**2,axis=1);ids=[];seen=set()
        for i in np.argsort(score,kind='stable'):
            if fg[i] in seen:continue
            seen.add(fg[i]);ids.append(i)
            if len(ids)>=k:break
        return archive[ids,1:].mean(0)
    def forecast(archive,qs,k):return np.stack([nearest(archive,x,k) for x in qs])
    out={};ks=(1,3,5,8)
    def score(name,archive,bytes_per,shared):
        a=reconstruct(archive);opts=[(loss(forecast(a,C[:,0],k),C[:,1:],cw),k) for k in ks];err,k=min(opts);p=forecast(a,q,k);rec=float(np.average(np.mean((a-F)**2,axis=(1,2)),weights=fw));out[name]=dict(cal_loss=err,k=k,held_joint=loss(p,z[:,1:],w),fit_reconstruction_mse=rec,bytes_per_source=bytes_per,shared_basis_bytes=shared,logical_total_bytes=len(F)*bytes_per+shared,break_even_vs_raw_int8=(math.ceil(shared/(188-bytes_per)) if bytes_per<188 else None))
    score('raw_float32',raw.astype(np.float32).astype(np.float64),752,0);score('raw_int8',np.rint(raw*127).clip(-127,127).astype(np.int8).astype(np.float64)/127.,188,0);score('bundle128_int8',base,132,0)
    for rank in (16,32,48):
        k=min(rank,len(V));v=V[:k].astype(np.float32).astype(np.float64);c,cs=quantize(residual@v.T);recon=np.clip(base+decode(c,cs)@v,-1,1);bytes_per=128+4+k+4;score(f'bundle_residual{k}',recon,bytes_per,v.size*4)
        # Equal-byte direct PCA comparator: same total payload incl scale.
        j=min(bytes_per-4,len(U));u=U[:j].astype(np.float32).astype(np.float64);p,ps=quantize(raw@u.T);score(f'raw_pca{j}_budget{bytes_per}',np.clip(decode(p,ps)@u,-1,1),j+4,u.size*4)
    assert owner.snapshot() is snapshot;return dict(seed=seed,fit_sequences=len(F),cal_sequences=len(C),held_sequences=len(he),source_receipts=len(receipts),arms=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);panels=[]
    for seed in (293121,293131,293141):
        q=run(seed,seq);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual full FIT trajectory scale stress of HDC INT8 residual codec, actor-distinct retrieval, logical payload+shared basis byte accounting; original HKB source authority unchanged',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_sequences=len(seq),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
