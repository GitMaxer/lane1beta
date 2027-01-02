"""Fresh held-role A→C no direct paired FIT anchors, explicit bridge only."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from .benchmark_multichart_acquisition import extract as extract_mhealth,MHEALTH_SHA
from .prepare_chain_shards import file_hash,DESCRIPTOR_SHA
from .wisdm_interspace import WISDM_SHA,VERSION
from .benchmark_wisdm_interspace import weights,moments
from .support_composition import ChartRows,fit_pair,subset
from .benchmark_anchor_acquisition import read_rows
from .disjoint_bridge import fit_disjoint_family,BridgePredictor

SEEDS={'MHEALTH':(26003,26009,26017,26021,26029,26041),'WISDM':(26107,26111,26113,26119,26127,26141)}
MROUTES=((0,1,2),(1,2,0),(2,0,1))
WROUTES=((0,1,2),(0,2,3),(2,3,0),(2,0,1))
WROLES=('phone_accel_invariant','phone_gyro_gravity_referenced','watch_accel_invariant','watch_gyro_gravity_referenced')
MROLES=('chest_accel','ankle_accel','wrist_accel')

def prepare(mhealth,wisdm,out):
    out.mkdir(parents=True,exist_ok=True);mh,missing=extract_mhealth(mhealth);doc=json.loads(Path(wisdm).read_bytes());digest=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest();assert digest==DESCRIPTOR_SHA and doc['version']==VERSION and doc['inner_sha']==WISDM_SHA
    wr=[]
    for r in doc['rows']:
        a=np.asarray(r['phone_invariant'],float).mean(0);b=np.asarray(r['watch_invariant'],float).mean(0)
        # Disjoint actual sensor-channel feature descriptors from already
        # aligned within-device accel/gyro windows. Gyro direction uses
        # mean-gravity reference from that device's accelerometer; not
        # independent sensor truth, and cross-device match is coarse only.
        acc=[0,1,2,3,8,9];gyro=[4,5,6,7,10,11]
        wr.append((r['person'],r['activity'],0,np.stack((a[acc],a[gyro],b[acc],b[gyro]))))
    datasets={'MHEALTH':mh,'WISDM':wr};cases=[]
    def arrays(v,charts):
        return dict(x=np.asarray([r[3][list(charts)]for r in v]),g=np.asarray([r[0]for r in v]),act=np.asarray([r[1]for r in v]),ids=np.asarray([f'{r[0]}:{r[1]}:{r[2]}'for r in v]))
    for ds,rows in datasets.items():
        actors=sorted({r[0]for r in rows});acts=sorted({r[1]for r in rows});n1,n2,nc,known_count=(3,3,2,8)if ds=='MHEALTH'else(12,12,8,12);routes=MROUTES if ds=='MHEALTH'else WROUTES;roles=MROLES if ds=='MHEALTH'else WROLES
        for seed in SEEDS[ds]:
            rng=np.random.default_rng(seed);u=rng.permutation(actors);aa=rng.permutation(acts);F1,F2,C,H=tuple(map(int,u[:n1])),tuple(map(int,u[n1:n1+n2])),tuple(map(int,u[n1+n2:n1+n2+nc])),tuple(map(int,u[n1+n2+nc:]));known=tuple(a.item()if hasattr(a,'item')else a for a in aa[:known_count])
            ff1=[r for r in rows if r[0]in F1 and r[1]in known];ff2=[r for r in rows if r[0]in F2 and r[1]in known];cal=[r for r in rows if r[0]in C];held=[r for r in rows if r[0]in H]
            for i,j,k in routes:
                stem=f'{ds}-{seed}-{i}{j}{k}';public=out/(stem+'-fit.npz');cp=out/(stem+'-cal.npz');hp=out/(stem+'-held-source.npz');ap=out/(stem+'-held-audit.npz');extra=out/(stem+'-additional-AC.npz');extraC=out/(stem+'-additional-C.bin')
                ab=arrays(ff1,(i,j));bc=arrays(ff2,(j,k));cv=arrays(cal,(i,j,k));hh=arrays(held,(i,));audit=arrays(held,(j,k))
                # Additional actual C observations paired with FIT1 A are
                # intentionally absent from the no-pair source shard.
                # Upper-information control opens this separate file only
                # after all no-pair models are fitted and committed.
                upper=arrays(ff1,(i,k));np.savez(public,**{'ab_'+k:v for k,v in ab.items()},**{'bc_'+k:v for k,v in bc.items()});np.savez(cp,**cv);np.savez(hp,**hh);np.savez(ap,**audit);np.savez(extra,**upper);extraC.write_bytes(upper['x'][:,1].astype('<f8').tobytes())
                cases.append(dict(dataset=ds,seed=seed,route=(i,j,k),roles=tuple(roles[x]for x in (i,j,k)),fit_AB=F1,fit_BC=F2,cal=C,held=H,known=known,fit_path=public.name,fit_sha=file_hash(public),cal_path=cp.name,cal_sha=file_hash(cp),held_source=hp.name,held_source_sha=file_hash(hp),held_audit=ap.name,held_sha=file_hash(ap),additional_AC=extra.name,additional_sha=file_hash(extra),additional_C=extraC.name,additional_C_sha=file_hash(extraC)))
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.disjoint-bridge.v1',mhealth_sha=MHEALTH_SHA,wisdm_inner_sha=WISDM_SHA,wisdm_descriptor_sha=digest,mhealth_rows=len(mh),wisdm_rows=len(wr),cases=cases),sort_keys=True,indent=2))

def evaluate(root,meta):
    p=root/meta['fit_path'];assert file_hash(p)==meta['fit_sha']
    with np.load(p,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    def chart(prefix,index):return ChartRows(tuple(map(str,s[prefix+'_ids'])),tuple(map(int,s[prefix+'_g'])),s[prefix+'_x'][:,index])
    A,B1,B2,C=chart('ab',0),chart('ab',1),chart('bc',0),chart('bc',1);t=perf_counter();models=fit_disjoint_family(A,B1,B2,C,s['ab_act'],s['bc_act']);fit_ms=(perf_counter()-t)*1000
    assert set(A.groups).isdisjoint(C.groups);assert set(A.ids).isdisjoint(C.ids);assert set(meta['fit_AB']).isdisjoint(meta['fit_BC'])
    fitcommit=sha256(repr(tuple((k,v.digest)for k,v in models.items())).encode()).hexdigest()
    cp=root/meta['cal_path'];assert file_hash(cp)==meta['cal_sha']
    with np.load(cp,allow_pickle=False)as f:cal={k:f[k]for k in f.files}
    hp=root/meta['held_source'];assert file_hash(hp)==meta['held_source_sha']
    with np.load(hp,allow_pickle=False)as f:held_source={k:f[k]for k in f.files}
    assert set(held_source['g']).isdisjoint((*A.groups,*C.groups,*cal['g']))
    predictions=[];digest=sha256(fitcommit.encode())
    for name,m in models.items():
        pred,gate=m.predict(held_source['x'][:,0]);cv,cg=m.predict(cal['x'][:,0]);digest.update(pred.tobytes());predictions.append((name,m,pred,gate,cv,cg,(0,0,0,0)))
    no_pair_commit=digest.hexdigest()
    # Optional direct upper information: acquire actual C same-row target
    # observations for FIT1 A anchors, not used by any no-pair model.
    # Four actual paired C rows per FIT1 actor, source-only hash selection
    # across distinct known FIT contexts. This extra-information control
    # reads only those C rows before the full upper control opens.
    ix=[]
    for g in sorted(set(A.groups)):
        by={}
        for j,(k,gg,a)in enumerate(zip(A.ids,A.groups,s['ab_act'],strict=True)):
            if gg==g:by.setdefault(str(a),[]).append(j)
        chosen=sorted(by,key=lambda a:sha256(repr((meta['seed'],g,a)).encode()).hexdigest())[:4]
        ix.extend(min(by[a],key=lambda j:sha256(repr((meta['seed'],A.ids[j])).encode()).hexdigest())for a in chosen)
    ix=tuple(sorted(ix));fewids=tuple(A.ids[i]for i in ix);FA=subset(A,fewids);fp=root/meta['additional_C'];Y,bb,_=read_rows(fp,ix,A.values.shape[1]);FC=ChartRows(FA.ids,FA.groups,Y)
    for kind in ('rank','affine'):
        name='extra_direct_fewshot_'+kind;m=BridgePredictor(name,(fit_pair(FA,FC,kind),));pred,gate=m.predict(held_source['x'][:,0]);cv,cg=m.predict(cal['x'][:,0]);predictions.append((name,m,pred,gate,cv,cg,(len(ix),len(set(FA.groups)),bb,len(ix))))
    up=root/meta['additional_AC'];assert file_hash(up)==meta['additional_sha']
    with np.load(up,allow_pickle=False)as f:u={k:f[k]for k in f.files}
    assert np.array_equal(u['ids'],s['ab_ids']);assert np.array_equal(u['x'][:,0],A.values)
    UC=ChartRows(A.ids,A.groups,u['x'][:,1])
    for kind in ('rank','affine','orthogonal'):
        name='extra_direct_'+kind;m=BridgePredictor(name,(fit_pair(A,UC,kind),));pred,gate=m.predict(held_source['x'][:,0]);cv,cg=m.predict(cal['x'][:,0]);predictions.append((name,m,pred,gate,cv,cg,(len(A.ids),len(set(A.groups)),A.values.nbytes,1)))
    # No held intermediate or target values accessed until every route
    # prediction has been computed (including extra-information arms).
    ap=root/meta['held_audit'];assert file_hash(ap)==meta['held_sha']
    with np.load(ap,allow_pickle=False)as f:held={k:f[k]for k in f.files}
    assert np.array_equal(held['ids'],held_source['ids']);assert file_hash(fp)==meta['additional_C_sha'];cw=weights(cal['g']);_,scale=moments(cal['x'][:,2],cw);mean=weights(np.asarray(C.groups))@C.values
    rows=[]
    for name,m,pred,gate,cv,cg,extra in predictions:
        ce=np.mean(((cv-cal['x'][:,2])/scale)**2,axis=1);base=np.mean(((mean-cal['x'][:,2])/scale)**2,axis=1);gain=1-float(cw@ce)/max(float(cw@base),1e-12);he=np.mean(((pred-held['x'][:,1])/scale)**2,axis=1)
        for scope in ('known','held_activity'):
            known=np.isin(held_source['act'],meta['known']);mask=known if scope=='known'else~known;w=weights(held_source['g'][mask])
            rows.append(dict(dataset=meta['dataset'],seed=meta['seed'],route=meta['route'],roles=meta['roles'],model=name,scope=scope,fit_AB_rows=len(A.ids),fit_BC_rows=len(C.ids),fit_AB_groups=len(set(A.groups)),fit_BC_groups=len(set(C.groups)),
                fit_direct_pair_rows=extra[0],fit_direct_pair_groups=extra[1],observed_source_coordinate_rows=2*(len(A.ids)+len(C.ids)),extra_target_rows=extra[0],extra_target_bytes=extra[2],extra_target_calls=extra[3],extra_full_file_bytes=up.stat().st_size if extra[3]==1 else 0,model_bytes=m.model_bytes,fit_family_ms=fit_ms,
                source_context_labels_used='context' in name,source_gate_coverage=float(w@gate[mask]),cal_gain=gain,cal_qualified=bool(gain>=.05),held_rows=int(mask.sum()),held_rms=float(np.sqrt(w@he[mask])),execution_permitted=False))
    return dict(dataset=meta['dataset'],seed=meta['seed'],route=meta['route'],fit_commitment=fitcommit,no_pair_prediction_commitment=no_pair_commit,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--wisdm-descriptors',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.mhealth and a.wisdm_descriptors:prepare(a.mhealth,a.wisdm_descriptors,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());cases=[]
    for meta in m['cases']:
        cases.append(evaluate(a.shards,meta));print(meta['dataset'],meta['seed'],meta['route'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version=m['version'],manifest=m,cases=cases),sort_keys=True,allow_nan=False))
