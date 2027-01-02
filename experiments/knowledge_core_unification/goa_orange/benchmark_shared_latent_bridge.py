"""Fresh actor-disjoint common B latent predictive bridge."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from .benchmark_multichart_acquisition import extract as extract_mhealth,MHEALTH_SHA
from .prepare_chain_shards import file_hash,DESCRIPTOR_SHA
from .wisdm_interspace import WISDM_SHA,VERSION
from .benchmark_disjoint_bridge import WROLES,MROLES,WROUTES,MROUTES
from .benchmark_wisdm_interspace import weights,moments
from .support_composition import ChartRows
from .disjoint_bridge import fit_disjoint_family
from .shared_latent_bridge import fit_shared_latent,collapsed_simple_control

SEEDS={'MHEALTH':(27011,27017,27031,27043,27059,27061),'WISDM':(27103,27109,27127,27143,27179,27191)}
METHODS=('pooled_pca','whitened_sum','harmonic','overlap_harmonic')

def prepare(mhealth,wisdm,out):
    out.mkdir(parents=True,exist_ok=True);mh,_=extract_mhealth(mhealth);doc=json.loads(Path(wisdm).read_bytes());digest=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest();assert digest==DESCRIPTOR_SHA and doc['version']==VERSION and doc['inner_sha']==WISDM_SHA
    wr=[]
    for r in doc['rows']:
        a=np.asarray(r['phone_invariant'],float).mean(0);b=np.asarray(r['watch_invariant'],float).mean(0);acc=[0,1,2,3,8,9];gyro=[4,5,6,7,10,11]
        wr.append((r['person'],r['activity'],0,np.stack((a[acc],a[gyro],b[acc],b[gyro]))))
    datasets={'MHEALTH':mh,'WISDM':wr};cases=[]
    def arrays(v,charts):return dict(x=np.asarray([r[3][list(charts)]for r in v]),g=np.asarray([r[0]for r in v]),act=np.asarray([r[1]for r in v]),ids=np.asarray([f'{r[0]}:{r[1]}:{r[2]}'for r in v]))
    for ds,rows in datasets.items():
        actors=sorted({r[0]for r in rows});acts=sorted({r[1]for r in rows});n1,n2,nd,nc,known_count=(3,3,0,2,8)if ds=='MHEALTH'else(10,10,6,6,12);routes=MROUTES if ds=='MHEALTH'else WROUTES;roles=MROLES if ds=='MHEALTH'else WROLES
        for seed in SEEDS[ds]:
            rng=np.random.default_rng(seed);u=rng.permutation(actors);aa=rng.permutation(acts);F1,F2,D,C,H=tuple(map(int,u[:n1])),tuple(map(int,u[n1:n1+n2])),tuple(map(int,u[n1+n2:n1+n2+nd])),tuple(map(int,u[n1+n2+nd:n1+n2+nd+nc])),tuple(map(int,u[n1+n2+nd+nc:]));known=tuple(a.item()if hasattr(a,'item')else a for a in aa[:known_count])
            ff1=[r for r in rows if r[0]in F1 and r[1]in known];ff2=[r for r in rows if r[0]in F2 and r[1]in known]
            # DEV rank selection sees only known FIT activity contexts,
            # disjoint actors and direct validation targets not used in FIT.
            dev=[r for r in rows if r[0]in D and r[1]in known];cal=[r for r in rows if r[0]in C];held=[r for r in rows if r[0]in H]
            for i,j,k in routes:
                stem=f'{ds}-{seed}-{i}{j}{k}';public=out/(stem+'-fit.npz');cp=out/(stem+'-cal.npz');hp=out/(stem+'-held-source.npz');ap=out/(stem+'-held-audit.npz')
                ab=arrays(ff1,(i,j));bc=arrays(ff2,(j,k));cv=arrays(cal,(i,j,k));hh=arrays(held,(i,));audit=arrays(held,(j,k))
                np.savez(public,**{'ab_'+k:v for k,v in ab.items()},**{'bc_'+k:v for k,v in bc.items()});np.savez(cp,**cv);np.savez(hp,**hh);np.savez(ap,**audit)
                dp=None
                if dev:dp=out/(stem+'-dev.npz');np.savez(dp,**arrays(dev,(i,k)))
                cases.append(dict(dataset=ds,seed=seed,route=(i,j,k),roles=tuple(roles[x]for x in (i,j,k)),fit_AB=F1,fit_BC=F2,dev=D,cal=C,held=H,known=known,fit_path=public.name,fit_sha=file_hash(public),cal_path=cp.name,cal_sha=file_hash(cp),held_source=hp.name,held_source_sha=file_hash(hp),held_audit=ap.name,held_sha=file_hash(ap),dev_path=dp.name if dp else None,dev_sha=file_hash(dp)if dp else None))
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.shared-latent-bridge.v1',mhealth_sha=MHEALTH_SHA,wisdm_inner_sha=WISDM_SHA,wisdm_descriptor_sha=digest,mhealth_rows=len(mh),wisdm_rows=len(wr),cases=cases),sort_keys=True,indent=2))

def evaluate(root,meta):
    p=root/meta['fit_path'];assert file_hash(p)==meta['fit_sha']
    with np.load(p,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    def chart(prefix,index):return ChartRows(tuple(map(str,s[prefix+'_ids'])),tuple(map(int,s[prefix+'_g'])),s[prefix+'_x'][:,index])
    A,B1,B2,C=chart('ab',0),chart('ab',1),chart('bc',0),chart('bc',1);t=perf_counter();base=fit_disjoint_family(A,B1,B2,C,s['ab_act'],s['bc_act']);budget=base['bridge_rank'].model_bytes
    models=dict(base);refused={}
    for kind in ('rank','affine'):
        models['collapsed_bridge_'+kind]=collapsed_simple_control(base['bridge_'+kind])
    for kind in METHODS:
        for rank in (1,2,3,4):
            for mode in ('raw','diag',*(('context_gated',) if kind=='overlap_harmonic' else ())):
                name=f'latent_{kind}_r{rank}_{mode}'
                try:models[name]=fit_shared_latent(A,B1,B2,C,kind,rank,mode=mode,budget=budget,act1=s['ab_act'],act2=s['bc_act'])
                except (ValueError,ArithmeticError,np.linalg.LinAlgError)as e:refused[name]=str(e)
    fit_ms=(perf_counter()-t)*1000;fitcommit=sha256(repr(tuple((k,v.payload_digest if k.startswith('latent_')else v.digest)for k,v in models.items())).encode()).hexdigest()
    selected={};dev_rows=0
    if meta['dev_path']:
        dp=root/meta['dev_path'];assert file_hash(dp)==meta['dev_sha']
        with np.load(dp,allow_pickle=False)as f:dev={k:f[k]for k in f.files}
        assert set(dev['g']).isdisjoint((*A.groups,*C.groups));assert set(dev['act'])<=set(meta['known']);dev_rows=len(dev['g'])
        w=weights(dev['g']);_,scale=moments(C.values,weights(np.asarray(C.groups)));loss={}
        for name,m in models.items():
            if m.model_bytes<=budget:
                pred,_=m.predict(dev['x'][:,0]);loss[name]=float(w@np.mean(((pred-dev['x'][:,1])/scale)**2,axis=1))
        choices={
            'dev_selected_latent_no_labels':[k for k in loss if k.startswith('latent_')and not k.endswith('context_gated')],
            'dev_selected_latent_all':[k for k in loss if k.startswith('latent_')],
            'dev_selected_baseline_no_labels':[k for k in loss if not k.startswith('latent_')and 'context'not in k],
            'dev_selected_baseline_all':[k for k in loss if not k.startswith('latent_')],
        }
        for label,keys in choices.items():
            if keys:
                name=min(keys,key=lambda k:(loss[k],k));selected[label]=name
    # Independent final CAL plus actor/omitted-activity HELD untouched by rank selection.
    cp=root/meta['cal_path'];assert file_hash(cp)==meta['cal_sha']
    with np.load(cp,allow_pickle=False)as f:cal={k:f[k]for k in f.files}
    hp=root/meta['held_source'];assert file_hash(hp)==meta['held_source_sha']
    with np.load(hp,allow_pickle=False)as f:h={k:f[k]for k in f.files}
    assert set(h['g']).isdisjoint((*A.groups,*C.groups,*cal['g'],*meta['dev']));assert set(cal['g']).isdisjoint(meta['dev'])
    preds=[];digest=sha256(fitcommit.encode())
    for name,m in (*models.items(),*((k,models[v])for k,v in selected.items())):
        y,gate=m.predict(h['x'][:,0]);yc,gc=m.predict(cal['x'][:,0]);digest.update(y.tobytes());label=selected.get(name,name);collapse_error=None
        if label.startswith('collapsed_bridge_'):
            raw=models[label.replace('collapsed_','')].predict(h['x'][:,0])[0];collapse_error=float(np.max(np.abs(y-raw)))
        preds.append((name,m,y,gate,yc,collapse_error))
    predcommit=digest.hexdigest()
    ap=root/meta['held_audit'];assert file_hash(ap)==meta['held_sha']
    with np.load(ap,allow_pickle=False)as f:held={k:f[k]for k in f.files}
    assert np.array_equal(h['ids'],held['ids']);cw=weights(cal['g']);_,scale=moments(cal['x'][:,2],cw);mean=weights(np.asarray(C.groups))@C.values
    rows=[]
    for name,m,y,gate,yc,collapse_error in preds:
        ce=np.mean(((yc-cal['x'][:,2])/scale)**2,axis=1);base_loss=np.mean(((mean-cal['x'][:,2])/scale)**2,axis=1);gain=1-float(cw@ce)/max(float(cw@base_loss),1e-12);he=np.mean(((y-held['x'][:,1])/scale)**2,axis=1)
        for scope in ('known','held_activity'):
            known=np.isin(h['act'],meta['known']);mask=known if scope=='known'else~known;w=weights(h['g'][mask])
            rows.append(dict(dataset=meta['dataset'],seed=meta['seed'],route=meta['route'],roles=meta['roles'],model=name,selected=selected.get(name),scope=scope,
                rank=getattr(m,'rank',None),unknown_B_complement=getattr(m,'unknown_B_complement',None),collapse_max_abs_diff=collapse_error,measured_support_rank=getattr(m,'measured_support_rank',None),overlap_min=getattr(m,'overlap_min',None),overlap_condition=getattr(m,'overlap_condition',None),
                source_fit_rows=2*(len(A.ids)+len(C.ids)),source_fit_bytes=2*(A.values.nbytes+C.values.nbytes),fit_AB_groups=len(set(A.groups)),fit_BC_groups=len(set(C.groups)),direct_fit_pairs=0,model_bytes=m.model_bytes,retained_numeric_bytes=getattr(m,'retained_numeric_bytes',m.model_bytes),serving_cap=budget,
                dev_validation_rows=dev_rows if name in selected else 0,dev_validation_coordinate_bytes=2*dev_rows*A.values.shape[1]*8 if name in selected else 0,fit_family_ms=fit_ms,cal_gain=gain,cal_qualified=bool(gain>=.05),held_rows=int(mask.sum()),held_rms=float(np.sqrt(w@he[mask])),source_gate_coverage=float(w@gate[mask]),execution_permitted=False))
    return dict(dataset=meta['dataset'],seed=meta['seed'],route=meta['route'],fit_commitment=fitcommit,prediction_commitment=predcommit,refusals=refused,selected=selected,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--wisdm-descriptors',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.mhealth and a.wisdm_descriptors:prepare(a.mhealth,a.wisdm_descriptors,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());cases=[]
    for meta in m['cases']:
        cases.append(evaluate(a.shards,meta));print(meta['dataset'],meta['seed'],meta['route'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version=m['version'],manifest=m,cases=cases),sort_keys=True,allow_nan=False))
