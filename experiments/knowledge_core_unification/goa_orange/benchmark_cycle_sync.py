"""MHEALTH/PAMAP2 exact synchronized views, explicitly masked FIT inventories.

Two-source overlap rows only in sparse/partial FIT cases; no chart3 target
present for a pair. Three fixed pair relationships, no graph search. Fresh
actor/activity split; complete independent CAL and held audit only after fit.
"""
from __future__ import annotations
import argparse,json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
from .cycle_sync import PairedOverlap,fit_family,EDGES,DIRECTIONS,SharedSync,PartialPairMaps
from .benchmark_multichart_acquisition import extract as extract_mhealth,MHEALTH_SHA
from .prepare_pamap2_sync import PAMAP2_SHA
from .prepare_chain_shards import file_hash
from .benchmark_wisdm_interspace import weights,moments

SEEDS={'MHEALTH':(14009,14011,14029,14033,14051,14057),'PAMAP2':(14107,14111,14113,14117,14137,14143)}


def prepare(mhealth,pamap,out):
    out.mkdir(parents=True,exist_ok=True);start=perf_counter();mh,missing=extract_mhealth(mhealth);pd=json.loads(Path(pamap).read_bytes());assert pd['archive_sha']==PAMAP2_SHA
    datasets={'MHEALTH':mh,'PAMAP2':[(u,a,k,np.asarray(x))for u,a,k,x in pd['rows']]};cases=[]
    for ds,rows in datasets.items():
        actors=sorted({r[0]for r in rows});acts=sorted({r[1]for r in rows});nf,nc,known_count=(5,2,8)if ds=='MHEALTH'else (4,2,5)
        for seed in SEEDS[ds]:
            rng=np.random.default_rng(seed);u=rng.permutation(actors);aa=rng.permutation(acts);F,C,H=tuple(map(int,u[:nf])),tuple(map(int,u[nf:nf+nc])),tuple(map(int,u[nf+nc:]));known=tuple(map(int,aa[:known_count]));fit=[r for r in rows if r[0]in F and r[1]in known];cal=[r for r in rows if r[0]in C];held=[r for r in rows if r[0]in H]
            stem=f'{ds}-{seed}';cp=out/(stem+'-cal.npz');ap=out/(stem+'-held-audit.npz')
            def arrays(v):return dict(x=np.asarray([r[3]for r in v]),g=np.asarray([r[0]for r in v]),act=np.asarray([r[1]for r in v]),ids=np.asarray([f'{r[0]}:{r[1]}:{r[2]}'for r in v]))
            np.savez(cp,**arrays(cal));hh=arrays(held);np.savez(ap,**hh);query=[]
            for i in range(3):
                path=out/(stem+f'-query{i}.npz');np.savez(path,x=hh['x'][:,i],g=hh['g'],act=hh['act'],ids=hh['ids']);query.append((path.name,file_hash(path)))
            # Window order within each actual actor/activity controls fixed
            # acquisition mask. Balanced disjoint assigns one pair; sparse AC
            # has only two anchors per FIT actor (last window of first two
            # known activities), other rows AB or BC. Full upper budget has
            # actual triple observations, not missing-value reconstruction.
            win={};indexed=[]
            for r in fit:
                k=(r[0],r[1]);w=win.get(k,0);win[k]=w+1;indexed.append((r,w))
            for regime in ('balanced_disjoint','sparse_AC','full_inventory'):
                arrays_fit={}
                for e,(i,j)in enumerate(EDGES):
                    rr=[]
                    for r,w in indexed:
                        if regime=='full_inventory':chosen=e
                        elif regime=='balanced_disjoint':chosen=(r[0]+r[1]+w)%3
                        else:chosen=2 if r[1]in known[:2]and w==3 else (r[0]+r[1]+w)%2
                        if chosen==e:rr.append(r)
                    arrays_fit.update({f'e{e}_left':np.asarray([r[3][i]for r in rr]),f'e{e}_right':np.asarray([r[3][j]for r in rr]),
                        f'e{e}_g':np.asarray([r[0]for r in rr]),f'e{e}_ids':np.asarray([f'{r[0]}:{r[1]}:{r[2]}'for r in rr])})
                fp=out/(stem+'-'+regime+'-fit.npz');np.savez(fp,**arrays_fit)
                cases.append(dict(dataset=ds,seed=seed,regime=regime,fit_actors=F,cal_actors=C,held_actors=H,known=known,fit_entities=len(fit),fit_path=fp.name,fit_sha=file_hash(fp),
                    cal_path=cp.name,cal_sha=file_hash(cp),held_audit=ap.name,held_sha=file_hash(ap),queries=query))
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.cycle-sync.v1',mhealth_sha=MHEALTH_SHA,pamap2_sha=PAMAP2_SHA,pamap2_cache_sha=file_hash(pamap),mhealth_rows=len(mh),pamap2_rows=len(pd['rows']),pamap2_common_activities=pd['common_activities'],pamap2_missing=pd['missing'],preamble_ms=1000*(perf_counter()-start),cases=cases),sort_keys=True,indent=2))


def evaluate(root,meta):
    start=perf_counter();path=root/meta['fit_path'];assert file_hash(path)==meta['fit_sha']
    with np.load(path,allow_pickle=False)as z:
        pairs=tuple(PairedOverlap(edge,tuple(map(str,z[f'e{i}_ids'])),z[f'e{i}_g'],z[f'e{i}_left'],z[f'e{i}_right'])for i,edge in enumerate(EDGES))
    fit_setup_ms=1000*(perf_counter()-start);prep,models,refusals,fit_ms=fit_family(pairs);pair_rows=sum(len(p.anchors)for p in pairs);d=len(prep.means[0])
    assert sum(prep.inventory_rows)==(3 if meta['regime']=='full_inventory'else 2)*meta['fit_entities']
    # CAL only after entire FIT family fixed. CAL does not select models.
    cp=root/meta['cal_path'];assert file_hash(cp)==meta['cal_sha']
    with np.load(cp,allow_pickle=False)as z:cal={k:z[k]for k in z.files}
    cal_scale=[moments(cal['x'][:,i],weights(cal['g']))[1]for i in range(3)];cw=weights(cal['g']);preds=[];digest=sha256(meta['fit_sha'].encode());query_bytes=0;query_rows=0
    for i,(query_path,query_sha)in enumerate(meta['queries']):
        qpath=root/query_path;assert file_hash(qpath)==query_sha
        with np.load(qpath,allow_pickle=False)as z:q={k:z[k]for k in z.files}
        query_bytes+=q['x'].nbytes;query_rows+=len(q['x']);assert not set(q['g'])&set((*cal['g'],*prep.independent_groups))
        for j in range(3):
            if i==j:continue
            k=3-i-j
            for name,m in models.items():
                if isinstance(m,PartialPairMaps):
                    pred=m.diagnostic(i,j,q['x']);cv=m.diagnostic(i,j,cal['x'][:,i]);z=m.overlap(i,j,q['x']);cz=m.overlap(i,j,cal['x'][:,i]);digest.update(pred.tobytes());digest.update(z.tobytes());preds.append((i,j,name,'diagnostic_direct_only',m,q['ids'],pred,cv,None,None,z,cz));continue
                for path_type in ('direct','explicit_two_hop'):
                    if path_type=='explicit_two_hop'and isinstance(m,SharedSync):continue
                    predict=lambda x:m.predict(i,j,x)if path_type=='direct'else m.predict(k,j,m.predict(i,k,x))
                    pred=predict(q['x']);cv=predict(cal['x'][:,i]);cycle=m.predict(j,i,m.predict(k,j,m.predict(i,k,q['x'])));direct=m.predict(i,j,q['x']);route=m.predict(k,j,m.predict(i,k,q['x']))
                    # Cycle error in source local units standardized by FIT
                    # normalization, no held target knowledge involved.
                    c_err=float(np.sqrt(np.mean(((cycle-q['x'])/prep.scales[i])**2)));p_err=float(np.sqrt(np.mean(((direct-route)/prep.scales[j])**2)))
                    digest.update(pred.tobytes());preds.append((i,j,name,path_type,m,q['ids'],pred,cv,c_err,p_err,None,None))
    commitment=digest.hexdigest()
    # Independent held audit after all route predictions. Since each device
    # is also a legitimate source for other routes, models fixed before any
    # query files open; no tuning or re-estimation from any HELD view.
    ap=root/meta['held_audit'];assert file_hash(ap)==meta['held_sha']
    with np.load(ap,allow_pickle=False)as z:held={k:z[k]for k in z.files}
    rows=[]
    for i,j,name,path_type,m,ids,pred,cv,cycle,path_err,z,cz in preds:
        assert np.array_equal(ids,held['ids']);ce=np.mean(((cv-cal['x'][:,j])/cal_scale[j])**2,axis=1);base=np.mean(((prep.means[j]-cal['x'][:,j])/cal_scale[j])**2,axis=1);gain=1-float(cw@ce)/max(float(cw@base),1e-12);qual=gain>=.05
        he=np.mean(((pred-held['x'][:,j])/cal_scale[j])**2,axis=1);worst=max(float(np.mean(ce[cal['g']==v]))for v in set(cal['g']));partial_coverage=partial_gain=None;phe=None;unknown=0
        if isinstance(m,PartialPairMaps):
            ct=m.measured_overlap(i,j,cal['x'][:,j]);ht=m.measured_overlap(i,j,held['x'][:,j]);ce=np.mean((cz-ct)**2,axis=1);phe=np.mean((z-ht)**2,axis=1)
            rec=m.records[i,j];baseline=(-rec.origin)@rec.Q.T;partial_gain=1-float(cw@ce)/max(float(cw@np.mean((ct-baseline)**2,axis=1)),1e-12)
            total=float(cw@np.sum(((cal['x'][:,j]-m.means[j])/m.scales[j]-rec.origin)**2,axis=1));partial_coverage=float(cw@np.sum(ct**2,axis=1))/max(total,1e-12);qual=partial_gain>=.05 and partial_coverage>=.30;worst=max(float(np.mean(ce[cal['g']==v]))for v in set(cal['g']));unknown=m.unknown_rank(i,j)
        for scope in ('known','held_activity'):
            known=np.isin(held['act'],meta['known']);mask=known if scope=='known'else ~known;w=weights(held['g'][mask]);rows.append(dict(dataset=meta['dataset'],seed=meta['seed'],regime=meta['regime'],source=i,target=j,model=name,path=path_type,scope=scope,
                source_observed_rows=sum(prep.inventory_rows),source_unique_rows=prep.inventory_rows,paired_rows=pair_rows,paired_coordinate_rows=2*pair_rows,paired_bytes=2*pair_rows*d*8,source_unique_bytes=sum(prep.inventory_rows)*d*8,
                fit_file_bytes=path.stat().st_size,fit_setup_ms=fit_setup_ms,fit_family_ms=fit_ms,fit_entities=meta['fit_entities'],fit_groups=len(prep.independent_groups),edge_rows=tuple(len(p.anchors)for p in pairs),edge_groups=tuple(len(set(p.groups))for p in pairs),
                cal_rows=len(cal['g']),cal_coordinate_rows=3*len(cal['g']),cal_bytes=cal['x'].nbytes,query_rows=len(held['g']),query_coordinate_rows_all=query_rows,query_bytes_all=query_bytes,held_audit_bytes=held['x'].nbytes,
                map_bytes=m.map_bytes,working_matrix_bytes=getattr(m,"working_matrix_bytes",0),fit_fraction=m.fraction if isinstance(m,SharedSync)else None,measured_condition=m.measured_condition if isinstance(m,SharedSync)else None,
                transform_max_condition=max(float(np.linalg.cond(v))for v in m.matrices)if isinstance(m,SharedSync)else None,cycle_error=cycle,path_disagreement=path_err,
                cal_gain=gain,cal_qualified=bool(qual),partial_cal_gain=partial_gain,partial_cal_coverage=partial_coverage,unknown_target_rank=unknown,held_rows=int(mask.sum()),held_rms=float(np.sqrt(w@he[mask])),
                held_projected_rms=None if phe is None else float(np.sqrt(w@phe[mask])),held_covered=int(np.sum((he if phe is None else phe)[mask]<=worst))if qual else 0,execution_permitted=False))
    return dict(dataset=meta['dataset'],seed=meta['seed'],regime=meta['regime'],refusals=refusals,fit_source_sha=meta['fit_sha'],prediction_commitment=commitment,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--pamap-descriptors',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.mhealth and a.pamap_descriptors:prepare(a.mhealth,a.pamap_descriptors,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());assert m['mhealth_sha']==MHEALTH_SHA and m['pamap2_sha']==PAMAP2_SHA;cases=[]
    for meta in m['cases']:
        cases.append(evaluate(a.shards,meta));print(f"{meta['dataset']} {meta['seed']} {meta['regime']} complete",file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version=m['version'],mhealth_sha=MHEALTH_SHA,pamap2_sha=PAMAP2_SHA,pamap2_cache_sha=m['pamap2_cache_sha'],mhealth_rows=m['mhealth_rows'],pamap2_rows=m['pamap2_rows'],pamap2_common_activities=m['pamap2_common_activities'],pamap2_missing=m['pamap2_missing'],cases=cases),sort_keys=True,indent=2,allow_nan=False))
