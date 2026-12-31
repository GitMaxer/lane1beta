"""M186 human-authored KIT Motion-Language caption to actual physical
motion field. Subject-group separation where available; no learned LLM
teacher, label taxonomy or authored paraphrases. Gallery retrieval is a
diagnostic against actual observed motion, not prospective action.
Private source clip contents and captions are not published.
"""
import argparse,json,re,xml.etree.ElementTree as ET
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_scope_operator import Native
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit
from .numeric_leaf_support import threshold,qualify

def sha(x):return sha256(x).hexdigest()
def rows(assets,limit=None):
    base=assets/'kit-motion';m=json.loads((base/'subset_manifest.json').read_text());root=base/'subset'
    if limit is not None:
        chosen=m['selected'][:limit]
        if len(chosen)!=limit or any(i not in m['motions'] for i in chosen):raise ValueError('incomplete source prefix')
        m=dict(m,selected=chosen,motions={i:m['motions'][i] for i in chosen},fail=[],complete=True)
    out=[];skips={}
    def skip(reason):skips[reason]=skips.get(reason,0)+1
    for mid in sorted(m['motions']):
        r=m['motions'][mid];fs=r['files']
        if not r['annotations'] or f'{mid}_mmm.xml' not in fs:skip('unannotated');continue
        raw={n:(root/n).read_bytes() for n in fs}
        if any(sha(v)!=fs[n] for n,v in raw.items()):raise ValueError('source content changed')
        ann=json.loads(raw[f'{mid}_annotations.json']);meta=json.loads(raw[f'{mid}_meta.json'])
        xml=ET.fromstring(raw[f'{mid}_mmm.xml']);motions=xml.findall('Motion')
        if len(motions)!=1:skip('multi_motion');continue
        mo=motions[0];order=mo.find('JointOrder');frames=mo.find('MotionFrames')
        if order is None or frames is None or len(frames)<16:skip('short_or_empty');continue
        names=tuple(j.attrib.get('name','') for j in order)
        if len(names)!=44 or len(set(names))!=44:skip('joint_order');continue
        angles=[];rootpos=[];rootrot=[];times=[]
        for fr in frames:
            try:
                angles.append(np.fromstring(fr.findtext('JointPosition'),sep=' '));rootpos.append(np.fromstring(fr.findtext('RootPosition'),sep=' '));rootrot.append(np.fromstring(fr.findtext('RootRotation'),sep=' '));times.append(float(fr.findtext('Timestep')))
            except (TypeError,ValueError):break
        else:
            ang=np.asarray(angles);pos=np.asarray(rootpos);rot=np.asarray(rootrot);t=np.asarray(times)
            if ang.shape!=(len(t),44) or pos.shape!=(len(t),3) or rot.shape!=(len(t),3) or not np.isfinite(np.concatenate((ang,pos,rot),axis=1)).all() or np.any(np.diff(t)<=0):skip('invalid_motion');continue
            # Explicit subject identifier, scoped to institution. Missing or
            # unusual names share one conservative source-institution group.
            inst=meta['source']['institution']['identifier'];subject=mo.attrib.get('name','')
            group=inst+':'+(subject if re.fullmatch(r'subject_id_\d+',subject) else 'unknown-subject')
            caps=tuple(dict.fromkeys(' '.join(s.lower().split()) for s in ann if type(s)is str and s.strip()))
            if not caps:skip('empty_caption');continue
            out.append(dict(id=mid,group=group,institution=inst,names=names,angles=ang,position=pos,rotation=rot,time=t,captions=caps,pin=sha((''.join(fs[n] for n in sorted(fs))).encode())))
            continue
        skip('incomplete_frame')
    if not out:raise ValueError('no qualified source clips')
    # Restrict to the modal joint order as a declared data schema, not labels.
    count={}
    for r in out:count[r['names']]=count.get(r['names'],0)+1
    schema=max(count,key=count.get);out=[r for r in out if r['names']==schema]
    return out,dict(source=m['source'],etag=m['etag'],central_sha=m['central_sha'],selected=len(m['selected']),downloaded=len(m['motions']),failures=len(m['fail']),complete=m['complete'],schema_count=len(out),skips=skips,source_pins=sha(''.join(sorted(r['pin'] for r in out)).encode()))

def physical(r,parity):
    # Two interleaved measured windows of same clip, not independent actor.
    p=r['position'][parity::2];a=r['angles'][parity::2];rot=r['rotation'][parity::2];t=r['time'][parity::2]
    dz=np.diff(p,axis=0)/np.diff(t)[:,None]/1000.;da=np.arctan2(np.sin(np.diff(a,axis=0)),np.cos(np.diff(a,axis=0)))/np.diff(t)[:,None]
    # Absolute orientation removed from horizontal translation speed, retain
    # vertical changes, angular direction and temporal order of actual joints.
    seg=[]
    for ix in np.array_split(np.arange(len(a)),4):
        v=np.asarray(ix[ix<len(da)]);raw=np.concatenate((np.sin(a[ix]).mean(0),np.cos(a[ix]).mean(0),np.sin(a[ix]).std(0),np.cos(a[ix]).std(0)))
        dy=da[v] if len(v) else da[-1:];dp=dz[v] if len(v) else dz[-1:]
        seg.append(np.concatenate((raw,np.tanh(dy.mean(0)/4),np.tanh(np.abs(dy).mean(0)/4),[np.tanh(np.linalg.norm(dp[:,:2],axis=1).mean()),np.tanh(dp[:,2].mean()),np.tanh(np.abs(dp[:,2]).mean()),np.tanh(np.linalg.norm(dp[:,:2],axis=1).std()),np.mean(p[ix,2])/1000.])))
    return np.concatenate((*seg,[np.log1p(t[-1]-t[0])]))

def encode(native,rows,seed):
    texts=sorted({q for r in rows for q in r['captions']});rng=np.random.default_rng(seed+18600)
    cache={};projection=rng.choice((-1.,1.),size=(512,64))/np.sqrt(512.)
    # Fixed role position maps bind order without training on captions.
    signs=rng.choice((-1.,1.),size=(8,512));order=[rng.permutation(512) for _ in range(8)]
    for q in texts:
        ids=tuple(native.ids(q))
        if not 1<=len(ids)<=64:continue
        views=np.asarray(native.views(ids));bag=unit(views.sum(0));pos=np.asarray(feature(tuple(tuple(map(float,v)) for v in views),'position_map'))
        z=np.stack([unit(projection@unit(v)) for v in views])
        bound=unit(np.sum([v[order[i%8]]*signs[i%8] for i,v in enumerate(z)],axis=0))
        cache[q]=dict(native64=bag,native_position64=unit(pos),hdc512=bound,bpe=ids)
    assert native.pins()==native.initial
    return cache

def run(seed,rs,cache,*,split_override=None,physical_fit=None):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed)
    groups=list(rng.permutation(groups));nf=max(1,int(.6*len(groups)));nc=max(1,int(.2*len(groups)))
    fit=set(groups[:nf]);cal=set(groups[nf:nf+nc]);held=set(groups[nf+nc:])
    split={k:[i for i,r in enumerate(rs) if r['group'] in g] for k,g in [('fit',fit),('cal',cal),('held',held)]} if split_override is None else split_override
    fit,cal,held=({rs[i]['group'] for i in split[k]} for k in ('fit','cal','held'))
    assert not (fit&cal or fit&held or cal&held)
    phys=split['fit'] if physical_fit is None else physical_fit
    assert set(phys)<=set(split['fit'])
    if min(map(len,split.values()))<3:return dict(seed=seed,qualified=False,counts={k:len(v) for k,v in split.items()})
    x0=np.stack([physical(r,0) for r in rs]);x1=np.stack([physical(r,1) for r in rs]);mu=x0[phys].mean(0);sd=np.maximum(x0[phys].std(0),.05)
    f0=(x0-mu)/sd;f1=(x1-mu)/sd;_,_,vt=np.linalg.svd(f0[phys],full_matrices=False);basis=vt[:min(32,len(phys)-1)]
    y0=f0@basis.T;y1=f1@basis.T
    # Same-motion physical view recovery measured separately.
    def normalize(x):
        return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    def score(p,idx):
        a=normalize(p);b=normalize(y1[idx]);return a@b.T
    def metrics(p,truth,idx,training_text=None,qtexts=None):
        mat=score(p,idx);rank=np.argsort(-mat,axis=1);lookup={i:j for j,i in enumerate(idx)}
        rr=[int(np.flatnonzero(row==lookup[i])[0])+1 for row,i in zip(rank,truth)];target=y1[truth];den=np.maximum(np.mean(target*target,axis=1),1e-12)
        rel=np.mean((p-target)**2,axis=1)/den
        unique=[j for j,q in enumerate(qtexts or ()) if q not in (training_text or set())]
        return dict(n=len(rr),top1=sum(r<=1 for r in rr),top5=sum(r<=5 for r in rr),mrr=float(np.mean(1/np.asarray(rr))),relative_mse=float(np.mean(rel)),unseen_captions=len(unique),unseen_top1=sum(rr[j]<=1 for j in unique),unseen_top5=sum(rr[j]<=5 for j in unique))
    def caption_rows(part):
        return [(i,q) for i in split[part] for q in rs[i]['captions'] if q in cache]
    a,b,c=(caption_rows(k) for k in ('fit','cal','held'));train_text={q for i,q in a}
    if not a or not b or not c:return dict(seed=seed,qualified=False,counts={k:len(v) for k,v in split.items()})
    allm={};lam=(.01,.1,1.,10.)
    token_ids=sorted({v for _,q in a for v in cache[q]['bpe']});ix={v:i for i,v in enumerate(token_ids)};df=np.zeros(len(ix))
    for _,q in a:
        for t in set(cache[q]['bpe']):df[ix[t]]+=1
    idf=np.log((len(a)+1)/(df+1))+1
    def text(q,mode):
        if mode!='bpe_tfidf':return np.asarray(cache[q][mode])
        z=np.zeros(len(ix))
        for t in cache[q]['bpe']:
            if t in ix:z[ix[t]]+=1
        return unit(z*idf) if np.linalg.norm(z)>0 else z
    yy=y0[[i for i,q in a]];counts={i:sum(j==i for j,q in a) for i in split['fit']};weights=np.sqrt([1/counts[i] for i,q in a])
    # Equal weight per source motion, not per number of captions.
    for mode in ('native64','native_position64','hdc512','bpe_tfidf'):
        A=np.stack([text(q,mode) for i,q in a]);B=np.stack([text(q,mode) for i,q in b]);C=np.stack([text(q,mode) for i,q in c]);Aw=A*weights[:,None];Yw=yy*weights[:,None]
        pred={}
        def solve(l,y):
            return Aw.T@np.linalg.solve(Aw@Aw.T+l*np.eye(len(Aw)),y*weights[:,None])
        for l in lam:
            W=solve(l,yy);pred[l]=metrics(B@W,[i for i,q in b],split['cal'])
        best=min(lam,key=lambda l:(pred[l]['relative_mse'],-pred[l]['mrr'],l));W=solve(best,yy)
        real=metrics(C@W,[i for i,q in c],split['held'],train_text,[q for i,q in c])
        perm=list(rng.permutation(split['fit']));mis=dict(zip(perm,perm[1:]+perm[:1]));assert all(i!=j for i,j in mis.items());sham=solve(best,y0[[mis[i] for i,q in a]])
        wrong=metrics(C@sham,[i for i,q in c],split['held'],train_text,[q for i,q in c])
        # Plain learned associative outer-product HDC memory, normalization
        # through kernel similarity, same source weights.
        assoc=Aw.T@Yw;raw=C@assoc
        # Scalar CAL selects only amplitude, not ranking.
        Braw=B@assoc;by=y1[[i for i,q in b]];scale=float(np.sum(Braw*by)/max(np.sum(Braw*Braw),1e-12))
        assoc_metric=metrics(raw*scale,[i for i,q in c],split['held'],train_text,[q for i,q in c])
        allm[mode]=dict(lambda_cal=best,cal=pred[best],held=real,source_mispaired=wrong,associative=assoc_metric)
    chosen=min(allm,key=lambda k:(allm[k]['cal']['relative_mse'],-allm[k]['cal']['mrr'],k))
    pv=metrics(y0[split['held']],split['held'],split['held'])
    zero=metrics(np.zeros((len(c),y0.shape[1])),[i for i,q in c],split['held'],train_text,[q for i,q in c])
    return dict(seed=seed,qualified=True,counts={k:len(v) for k,v in split.items()},subject_groups=dict(fit=len(fit),cal=len(cal),held=len(held)),captions=dict(fit=len(a),cal=len(b),held=len(c)),physical_view=pv,zero=zero,selected=chosen,selected_held=allm[chosen]['held'],models=allm)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--min-clips',type=int,default=60);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);assert len(rs)>=a.min_clips,('insufficient qualified source',len(rs))
    native=Native(a.assets,186101);cache=encode(native,rs,186101);panels=[]
    for seed in (186101,186111,186121,186131,186141,186151):
        v=run(seed,rs,cache);panels.append(v);print(seed,v.get('selected'),v.get('selected_held'),flush=True)
    a.out.write_text(json.dumps(dict(scope='actual human captions paired to observed raw motion; subject group holdout; held gallery diagnostic physical retrieval; exact archive subset pins, no raw or private caption contents',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,clips=len(rs),caption_count=len(cache),groups=len({r['group'] for r in rs}),institution_counts={k:sum(r['institution']==k for r in rs) for k in sorted({r['institution'] for r in rs})},panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
