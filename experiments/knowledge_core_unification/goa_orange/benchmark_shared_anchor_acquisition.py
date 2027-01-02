"""Fresh representative shared-anchor acquisition, exact FIT-only plans."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from .benchmark_multichart_acquisition import extract as extract_mhealth,MHEALTH_SHA
from .prepare_pamap2_sync import PAMAP2_SHA
from .prepare_chain_shards import file_hash
from .benchmark_anchor_acquisition import read_rows,read_all
from .benchmark_wisdm_interspace import weights,moments
from .support_composition import ChartRows,ChartComposition,fit_pair
from .shared_anchor_acquisition import select_shared_anchors

SEEDS={'MHEALTH':(25013,25031,25037,25057,25073,25087),'PAMAP2':(25111,25117,25121,25127,25147,25153)}
ROUTES=((0,1,2),(1,2,0),(2,0,1))

def prepare(mhealth,pamap,out):
    out.mkdir(parents=True,exist_ok=True);mh,missing=extract_mhealth(mhealth);pd=json.loads(Path(pamap).read_bytes());assert pd['archive_sha']==PAMAP2_SHA
    datasets={'MHEALTH':mh,'PAMAP2':[(u,a,k,np.asarray(x))for u,a,k,x in pd['rows']]};cases=[]
    def arrays(v):
        vv=sorted(v,key=lambda r:r[:3]);wi=[];cnt={}
        for u,a,k,x in vv:
            z=cnt.get((u,a),0);wi.append(z);cnt[u,a]=z+1
        return dict(x=np.asarray([r[3]for r in vv]),g=np.asarray([r[0]for r in vv]),act=np.asarray([r[1]for r in vv]),ids=np.asarray([f'{r[0]}:{r[1]}:{r[2]}'for r in vv]),ordinal=np.asarray(wi))
    for ds,rows in datasets.items():
        actors=sorted({r[0]for r in rows});acts=sorted({r[1]for r in rows});nf,nc,known_count=(5,3,8)if ds=='MHEALTH'else(4,2,5)
        for seed in SEEDS[ds]:
            rng=np.random.default_rng(seed);u=rng.permutation(actors);aa=rng.permutation(acts);F,C,H=tuple(map(int,u[:nf])),tuple(map(int,u[nf:nf+nc])),tuple(map(int,u[nf+nc:]));known=tuple(map(int,aa[:known_count]));fit=arrays([r for r in rows if r[0]in F and r[1]in known]);cal=arrays([r for r in rows if r[0]in C]);held=arrays([r for r in rows if r[0]in H])
            stem=f'{ds}-{seed}';cp=out/(stem+'-cal.npz');ap=out/(stem+'-held-audit.npz');np.savez(cp,**cal);np.savez(ap,**held);sources=[];targets=[];queries=[]
            for i in range(3):
                fp=out/(stem+f'-fit-source{i}.npz');np.savez(fp,x=fit['x'][:,i],g=fit['g'],act=fit['act'],ids=fit['ids'],ordinal=fit['ordinal']);sources.append((fp.name,file_hash(fp)))
                tp=out/(stem+f'-fit-target{i}.bin');tp.write_bytes(fit['x'][:,i].astype('<f8').tobytes());targets.append((tp.name,file_hash(tp)))
                hp=out/(stem+f'-held-source{i}.npz');np.savez(hp,x=held['x'][:,i],g=held['g'],act=held['act'],ids=held['ids']);queries.append((hp.name,file_hash(hp)))
            cases.append(dict(dataset=ds,seed=seed,fit_actors=F,cal_actors=C,held_actors=H,known=known,sources=sources,targets=targets,queries=queries,fit_rows=len(fit['g']),cal_path=cp.name,cal_sha=file_hash(cp),held_audit=ap.name,held_sha=file_hash(ap)))
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.shared-anchor-acquisition.v1',mhealth_sha=MHEALTH_SHA,pamap2_sha=PAMAP2_SHA,pamap2_cache_sha=file_hash(pamap),mhealth_rows=len(mh),pamap2_rows=len(pd['rows']),cases=cases),sort_keys=True,indent=2))

def plans(source,seed):
    X=source['x'];ids=tuple(map(str,source['ids']));g=tuple(map(int,source['g']));a=tuple(map(int,source['act']));o=tuple(map(int,source['ordinal']));n=len(set(zip(g,a,strict=True)))
    def plan(strategy,seed=seed,quota=1,eligible=None,strata_limit=None):return select_shared_anchors(X,ids,g,a,o,quota=quota,strategy=strategy,seed=seed,eligible=eligible,strata_limit=strata_limit)
    arms=[];by={k:(u,c)for k,u,c in zip(ids,g,a,strict=True)}
    for method in ('first','last','balanced','medoid','dopt','maxmin','uniform'):
        for rep in range(3 if method=='uniform'else 1):
            p=plan(method,seed+rep*100003);arms.append((f'common_{method}',rep,p,p,False,False))
            if method in ('first','medoid','dopt','uniform'):arms.append((f'direct_n_{method}',rep,p,None,False,True))
    for method in ('uniform','dopt'):
        for cap in (False,True):
            limit=2*n//3 if cap else None
            p=plan(method,seed+901,strata_limit=limit);ss=set(p.strata)
            eligible=tuple(k for k in ids if by[k]in ss and k not in p.selected)
            q=plan(method,seed+1907,eligible=eligible)
            assert not set(p.selected)&set(q.selected);assert p.strata==q.strata
            name=f'independent_{"cap"if cap else"pair"}_{method}'
            arms.append((name,0,p,q,False,False));arms.append((name+'_pooled_AB',0,p,q,True,False))
    for method in ('medoid','dopt','uniform'):
        p=plan(method,seed+3023,quota=2);arms.append((f'direct_budget_{method}',0,p,None,False,True))
    arms.append(('direct_full',0,None,None,False,True))
    return arms,n

def evaluate(root,meta):
    sources={};allplans=[]
    for route in ROUTES:
        i,j,k=route;path=root/meta['sources'][i][0];assert file_hash(path)==meta['sources'][i][1]
        with np.load(path,allow_pickle=False)as f:source={k:f[k]for k in f.files}
        # Every plan fixed before any target values read by model fitting.
        a,n=plans(source,meta['seed']+i*100003);sources[i]=source;allplans.append((route,a,n))
    commitment=sha256(repr(tuple((r,tuple((name,rep,p.selection_sha if p else None,q.selection_sha if q else None,pooled,direct)for name,rep,p,q,pooled,direct in arms))for r,arms,n in allplans)).encode()).hexdigest()
    fitmodels=[]
    for route,arms,n in allplans:
        i,j,k=route;s=sources[i];ids=tuple(map(str,s['ids']));ix={v:q for q,v in enumerate(ids)};groups={v:int(g)for v,g in zip(ids,s['g'],strict=True)};d=s['x'].shape[1]
        def chart_rows(selected,values):return ChartRows(tuple(selected),tuple(groups[k]for k in selected),values)
        def A(selected):return chart_rows(selected,s['x'][[ix[v]for v in selected]])
        def read(chart,selected,full=False):
            path=root/meta['targets'][chart][0]
            y,bb,ms=read_all(path,d)if full else read_rows(path,[ix[v]for v in selected],d)
            return chart_rows(selected,y),bb,ms,1 if full else len(selected)
        for name,rep,p,q,pooled,direct in arms:
            start=perf_counter();ab=ids if p is None else p.selected
            if direct:
                C,bb,read_ms,calls=read(k,ab,full=p is None);B=None;bc=();bids=();cids=ab
            else:
                bc=q.selected;bids=tuple(sorted(set(ab)|set(bc)));cids=bc
                B,b1,m1,r1=read(j,bids);C,b2,m2,r2=read(k,cids);bb=b1+b2;read_ms=m1+m2;calls=r1+r2
            def Bsub(selected):
                by={k:i for i,k in enumerate(B.ids)};return chart_rows(selected,B.values[[by[v]for v in selected]])
            for kind in ('rank','affine'):
                tfit=perf_counter()
                if direct:
                    m=fit_pair(A(ab),C,kind);maps=(m,);r=(i,k);observed=2*len(ab);paired=len(ab);common=ab
                else:
                    aa=bids if pooled else ab;m1=fit_pair(A(aa),Bsub(aa),kind);m2=fit_pair(Bsub(bc),C,kind);maps=(m1,m2);r=route;observed=len(aa)+len(bids)+len(bc);paired=len(aa)+len(bc);common=tuple(sorted(set(aa)&set(bc)))
                model=ChartComposition(r,name,maps,observed,paired,common,tuple(sorted({groups[v]for v in common})))
                fitmodels.append((route,name,rep,p,q,kind,model,n,bb,read_ms,calls,len(bids),len(cids),len(ab),len(bc),(perf_counter()-tfit)*1000))
    # All learned predictions fixed before held target audit. CAL does not
    # select acquisition strategy or model.
    cp=root/meta['cal_path'];assert file_hash(cp)==meta['cal_sha']
    with np.load(cp,allow_pickle=False)as f:cal={k:f[k]for k in f.files}
    cw=weights(cal['g']);preds=[];digest=sha256(commitment.encode())
    for i in range(3):
        qpath=root/meta['queries'][i][0];assert file_hash(qpath)==meta['queries'][i][1]
        with np.load(qpath,allow_pickle=False)as f:query={k:f[k]for k in f.files}
        assert set(query['g']).isdisjoint(cal['g'])and set(query['g']).isdisjoint(meta['fit_actors'])
        for arm in fitmodels:
            route=arm[0]
            if route[0]!=i:continue
            m=arm[6];pred=m.predict(query['x']);cv=m.predict(cal['x'][:,i]);digest.update(pred.tobytes());preds.append((arm,query['ids'],pred,cv))
    pcommit=digest.hexdigest()
    ap=root/meta['held_audit'];assert file_hash(ap)==meta['held_sha']
    with np.load(ap,allow_pickle=False)as f:held={k:f[k]for k in f.files}
    for path,sha in meta['targets']:assert file_hash(root/path)==sha
    rows=[]
    for arm,qids,pred,cv in preds:
        route,name,rep,p,q,kind,m,n,bb,read_ms,calls,nb,nc,nab,nbc,ms=arm;i,j,k=route;s=sources[i];assert np.array_equal(qids,held['ids'])
        _,scale=moments(cal['x'][:,k],cw);ce=np.mean(((cv-cal['x'][:,k])/scale)**2,axis=1);base=np.mean(((m.maps[-1].fit_target_mean-cal['x'][:,k])/scale)**2,axis=1);gain=1-float(cw@ce)/max(float(cw@base),1e-12);he=np.mean(((pred-held['x'][:,k])/scale)**2,axis=1)
        for scope in ('known','held_activity'):
            known=np.isin(held['act'],meta['known']);mask=known if scope=='known'else~known;w=weights(held['g'][mask])
            rows.append(dict(dataset=meta['dataset'],seed=meta['seed'],route=route,arm=name,repeat=rep,kind=kind,scope=scope,common_rows=len(m.common_ids),common_groups=len(m.common_groups),common_cap=n,source_rows=len(s['g']),source_bytes=s['x'].nbytes,
                selection_source_coverage=p.coverage_rms if p else None,selection_logdet=p.logdet if p else None,selection_condition=p.condition if p else None,selection_ms=(p.elapsed_ms if p else 0)+(q.elapsed_ms if q is not None and q is not p else 0),
                ab_plan=p.selection_sha if p else None,bc_plan=q.selection_sha if q else None,paired_rows=m.paired_rows,selected_coordinate_rows=m.observed_rows,ab_anchor_rows=nab,bc_anchor_rows=nbc,b_target_rows=nb,c_target_rows=nc,target_reads=calls,target_bytes=bb,target_read_ms=read_ms,
                model_bytes=m.map_bytes,stored_numeric_bytes=m.stored_numeric_bytes,fit_ms=ms,cal_gain=gain,cal_qualified=bool(gain>=.05),held_rows=int(mask.sum()),held_rms=float(np.sqrt(w@he[mask])),execution_permitted=False))
    return dict(dataset=meta['dataset'],seed=meta['seed'],selection_commitment=commitment,prediction_commitment=pcommit,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--pamap-descriptors',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.mhealth and a.pamap_descriptors:prepare(a.mhealth,a.pamap_descriptors,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());cases=[]
    for meta in m['cases']:
        cases.append(evaluate(a.shards,meta));print(meta['dataset'],meta['seed'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version=m['version'],manifest=m,cases=cases),sort_keys=True,allow_nan=False))
