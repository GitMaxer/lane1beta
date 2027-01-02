"""Fresh synchronized MHEALTH/PAMAP2 exact support sensitive map composition."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from .benchmark_multichart_acquisition import extract as extract_mhealth,MHEALTH_SHA
from .prepare_pamap2_sync import PAMAP2_SHA
from .prepare_chain_shards import file_hash
from .benchmark_wisdm_interspace import weights,moments
from .support_composition import ChartRows,ChartComposition,fit_pair,pair_rows,fit_composition,fit_direct_budget,collapse_predictor

SEEDS={'MHEALTH':(24011,24019,24023,24029,24043,24049),'PAMAP2':(24103,24107,24109,24113,24121,24133)}
REGIMES=('full','random30','pair_heavy','group_skew')
ROUTES=((0,1,2),(1,2,0),(2,0,1))

def prepare(mhealth,pamap,out):
    out.mkdir(parents=True,exist_ok=True);mh,missing=extract_mhealth(mhealth);pd=json.loads(Path(pamap).read_bytes());assert pd['archive_sha']==PAMAP2_SHA
    datasets={'MHEALTH':mh,'PAMAP2':[(u,a,k,np.asarray(x))for u,a,k,x in pd['rows']]};cases=[]
    def arrays(v):return dict(x=np.asarray([r[3]for r in v]),g=np.asarray([r[0]for r in v]),act=np.asarray([r[1]for r in v]),ids=np.asarray([f'{r[0]}:{r[1]}:{r[2]}'for r in v]))
    for ds,rows in datasets.items():
        actors=sorted({r[0]for r in rows});acts=sorted({r[1]for r in rows});nf,nc,known_count=(5,3,8)if ds=='MHEALTH'else(4,2,5)
        for seed in SEEDS[ds]:
            rng=np.random.default_rng(seed);u=rng.permutation(actors);aa=rng.permutation(acts);F,C,H=tuple(map(int,u[:nf])),tuple(map(int,u[nf:nf+nc])),tuple(map(int,u[nf+nc:]));known=tuple(map(int,aa[:known_count]));fit=[r for r in rows if r[0]in F and r[1]in known];cal=[r for r in rows if r[0]in C];held=[r for r in rows if r[0]in H]
            stem=f'{ds}-{seed}';cp=out/(stem+'-cal.npz');ap=out/(stem+'-held-audit.npz');np.savez(cp,**arrays(cal));hh=arrays(held);np.savez(ap,**hh);query=[]
            for i in range(3):
                path=out/(stem+f'-query{i}.npz');np.savez(path,x=hh['x'][:,i],g=hh['g'],act=hh['act'],ids=hh['ids']);query.append((path.name,file_hash(path)))
            ff=arrays(fit);n=len(fit);win={};wi=[]
            for row in fit:
                key=row[:2];w=win.get(key,0);win[key]=w+1;wi.append(w)
            for regime in REGIMES:
                mask=np.ones((n,3),bool)
                if regime=='random30':mask=rng.random((n,3))>=.3
                if regime=='pair_heavy':
                    for k,(row,w)in enumerate(zip(fit,wi,strict=True)):
                        if w:mask[k,(row[0]+row[1]+w)%3]=False
                if regime=='group_skew':
                    order={g:i for i,g in enumerate(F)}
                    for k,row in enumerate(fit):
                        if order[row[0]]>=2:mask[k,(order[row[0]]-2)%3]=False
                arr={}
                for i in range(3):
                    arr.update({f'x{i}':ff['x'][mask[:,i],i],f'g{i}':ff['g'][mask[:,i]],f'id{i}':ff['ids'][mask[:,i]]})
                fp=out/(stem+'-'+regime+'-fit.npz');np.savez(fp,**arr)
                cases.append(dict(dataset=ds,seed=seed,regime=regime,fit_actors=F,cal_actors=C,held_actors=H,known=known,fit_entities=n,fit_path=fp.name,fit_sha=file_hash(fp),cal_path=cp.name,cal_sha=file_hash(cp),held_audit=ap.name,held_sha=file_hash(ap),queries=query))
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.support-composition.v1',mhealth_sha=MHEALTH_SHA,pamap2_sha=PAMAP2_SHA,pamap2_cache_sha=file_hash(pamap),mhealth_rows=len(mh),pamap2_rows=len(pd['rows']),cases=cases),sort_keys=True,indent=2))

def family(charts,route,seed):
    i,j,k=route;direct=(i,k);common=tuple(sorted(set(charts[i].ids)&set(charts[j].ids)&set(charts[k].ids)));out={};refused={}
    def add(name,f):
        t=perf_counter()
        try:m=f();out[name]=(m,(perf_counter()-t)*1000)
        except (ValueError,np.linalg.LinAlgError)as e:refused[name]=str(e)
    for kind in ('rank','affine','orthogonal'):
        for support in ('common','independent','matched','matched_budget'):
            add(f'chain_{support}_{kind}',lambda s=support,kd=kind:fit_composition(charts,route,s,kd,seed=seed))
        add(f'direct_available_{kind}',lambda kd=kind:fit_composition(charts,direct,'independent',kd,seed=seed))
        def same_support(kd=kind):
            a,b=pair_rows(charts,i,k,common);m=fit_pair(a,b,kd);return ChartComposition(direct,'direct_common',(m,),2*len(common),len(common),common,tuple(sorted(set(a.groups))))
        add(f'direct_common_{kind}',same_support)
    # Strong full affine direct predictor stays under two-hop rank2 parameter
    # cap and reads at most the common three-view coordinate acquisition cap.
    add('direct_budget_affine',lambda:fit_direct_budget(charts,direct,'affine',3*len(common),seed=seed))
    return common,out,refused

def evaluate(root,meta):
    f=root/meta['fit_path'];assert file_hash(f)==meta['fit_sha']
    with np.load(f,allow_pickle=False)as z:charts=tuple(ChartRows(tuple(map(str,z[f'id{i}'])),tuple(map(int,z[f'g{i}'])),z[f'x{i}'])for i in range(3))
    assert set(meta['fit_actors']).isdisjoint(meta['cal_actors'])and set(meta['fit_actors']).isdisjoint(meta['held_actors'])
    prepared=[];refused=[]
    for route in ROUTES:
        common,models,bad=family(charts,route,meta['seed']);prepared.append((route,common,models));refused.append((route,bad))
    # All maps and support selections fixed before CAL/HELD files.
    commitment=sha256(repr(tuple((r,c,tuple((n,m.digest)for n,(m,_)in fam.items()))for r,c,fam in prepared)).encode()).hexdigest()
    cp=root/meta['cal_path'];assert file_hash(cp)==meta['cal_sha']
    with np.load(cp,allow_pickle=False)as z:cal={k:z[k]for k in z.files}
    cw=weights(cal['g']);preds=[];digest=sha256(commitment.encode());d=charts[0].values.shape[1]
    for route,common,models in prepared:
        i,j,k=route;qpath=root/meta['queries'][i][0];assert file_hash(qpath)==meta['queries'][i][1]
        with np.load(qpath,allow_pickle=False)as z:q={x:z[x]for x in z.files}
        assert set(q['g']).isdisjoint(cal['g'])and set(q['g']).isdisjoint(meta['fit_actors'])
        source_mean,source_scale=moments(charts[i].values,weights(np.asarray(charts[i].groups)));target_mean,target_scale=moments(charts[k].values,weights(np.asarray(charts[k].groups)))
        entries=[]
        for name,(m,fit_ms)in models.items():
            entries.append((name,m,m.predict(q['x']),m.predict(cal['x'][:,i]),m.maps[-1].fit_target_mean,m.map_bytes,m.observed_rows,m.paired_rows,fit_ms,tuple(len(set(v.fit_groups))for v in m.maps),tuple(len(v.fit_ids)for v in m.maps)))
        # Strong simple controls: raw identity, FIT-normalized identity and target mean.
        for name,fn,mb in [('raw_identity',lambda x:x,0),('normalized_identity',lambda x:(x-source_mean)/source_scale*target_scale+target_mean,2*d*8),('target_mean',lambda x:np.broadcast_to(target_mean,x.shape),d*8)]:
            entries.append((name,None,fn(q['x']),fn(cal['x'][:,i]),target_mean,mb,0 if name=='raw_identity'else len(charts[k].ids)if name=='target_mean'else len(charts[i].ids)+len(charts[k].ids),0,0.,(),()))
        for v in entries:
            m=v[1];collapsed_bytes=None;collapsed_error=None;collapse_ms=None
            if m is not None:
                t=perf_counter();collapsed=collapse_predictor(m);collapse_ms=(perf_counter()-t)*1000
                cpred=collapsed.predict(q['x']);collapsed_bytes=collapsed.model_bytes;collapsed_error=float(np.max(np.abs(cpred-v[2])))
            digest.update(v[2].tobytes());preds.append((route,common,q['ids'],v,collapsed_bytes,collapsed_error,collapse_ms))
    pred_commitment=digest.hexdigest()
    ap=root/meta['held_audit'];assert file_hash(ap)==meta['held_sha']
    with np.load(ap,allow_pickle=False)as z:held={k:z[k]for k in z.files}
    rows=[]
    for route,common,ids,v,collapsed_bytes,collapsed_error,collapse_ms in preds:
        i,j,k=route;name,m,pred,cv,mean,mb,nobs,npaired,fit_ms,group_counts,fit_counts=v;assert np.array_equal(ids,held['ids'])
        _,scale=moments(cal['x'][:,k],cw);ce=np.mean(((cv-cal['x'][:,k])/scale)**2,axis=1);base=np.mean(((mean-cal['x'][:,k])/scale)**2,axis=1);gain=1-float(cw@ce)/max(float(cw@base),1e-12);qual=gain>=.05
        he=np.mean(((pred-held['x'][:,k])/scale)**2,axis=1)
        for scope in ('known','held_activity'):
            known=np.isin(held['act'],meta['known']);mask=known if scope=='known'else~known;w=weights(held['g'][mask])
            rows.append(dict(dataset=meta['dataset'],seed=meta['seed'],regime=meta['regime'],route=route,model=name,scope=scope,fit_observed_inventory=sum(len(c.ids)for c in charts),common_rows=len(common),common_groups=len({g for c in charts for id,g in zip(c.ids,c.groups,strict=True)if id in common}),fit_coordinate_rows=nobs,paired_rows=npaired,fit_group_counts=group_counts,fit_counts=fit_counts,model_bytes=mb,stored_numeric_bytes=m.stored_numeric_bytes if m else mb,collapsed_bytes=collapsed_bytes,collapsed_max_abs_diff=collapsed_error,collapse_ms=collapse_ms,fit_metadata_bytes=sum(len(repr((p.fit_ids,p.fit_groups)).encode())for p in m.maps)if m else 0,fit_ms=fit_ms,cal_gain=gain,cal_qualified=bool(qual),held_rows=int(mask.sum()),held_rms=float(np.sqrt(w@he[mask])),execution_permitted=False))
    return dict(dataset=meta['dataset'],seed=meta['seed'],regime=meta['regime'],fit_commitment=commitment,prediction_commitment=pred_commitment,refusals=refused,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--pamap-descriptors',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.mhealth and a.pamap_descriptors:prepare(a.mhealth,a.pamap_descriptors,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());cases=[]
    for meta in m['cases']:
        cases.append(evaluate(a.shards,meta));print(meta['dataset'],meta['seed'],meta['regime'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version=m['version'],manifest=m,cases=cases),sort_keys=True,allow_nan=False))
