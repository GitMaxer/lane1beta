"""Fresh actor-disjoint local B chart residuals, strict serving cap."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from . import benchmark_shared_latent_bridge as prior
from .prepare_chain_shards import file_hash
from .benchmark_wisdm_interspace import weights,moments
from .support_composition import ChartRows
from .disjoint_bridge import fit_disjoint_family
from .shared_latent_bridge import fit_shared_latent,collapsed_simple_control
from .local_bridge import fit_local_bridge,replace_local_residual,local_variant,fit_budget_context_mean

SEEDS={'MHEALTH':(28001,28019,28027,28031,28051,28057),'WISDM':(28109,28111,28123,28151,28163,28181)}

def prepare(mhealth,wisdm,out):
    old=prior.SEEDS
    try:prior.SEEDS=SEEDS;prior.prepare(mhealth,wisdm,out)
    finally:prior.SEEDS=old
    p=out/'manifest.json';m=json.loads(p.read_bytes());m['version']='goa.local-bridge.v1';p.write_text(json.dumps(m,sort_keys=True,indent=2))

def evaluate(root,meta):
    p=root/meta['fit_path'];assert file_hash(p)==meta['fit_sha']
    with np.load(p,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    def chart(prefix,index):return ChartRows(tuple(map(str,s[prefix+'_ids'])),tuple(map(int,s[prefix+'_g'])),s[prefix+'_x'][:,index])
    A,B1,B2,C=chart('ab',0),chart('ab',1),chart('bc',0),chart('bc',1);t=perf_counter();base=fit_disjoint_family(A,B1,B2,C,s['ab_act'],s['bc_act'])
    models=dict(base);models['collapsed_bridge_rank']=collapsed_simple_control(base['bridge_rank']);models['collapsed_bridge_affine']=collapsed_simple_control(base['bridge_affine']);budget=models['collapsed_bridge_affine'].model_bytes
    refused={};local={};groups=2 if meta['dataset']=='MHEALTH'else 3
    for rank in (1,2):
        name=f'global_latent_r{rank}'
        try:models[name]=fit_shared_latent(A,B1,B2,C,'whitened_sum',rank,budget=budget)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError)as e:refused[name]=str(e)
        for k in (2,3):
            for neighborhood in ('voronoi','overlap'):
                for residual in ('constant','rank1'):
                    try:raw=fit_local_bridge(A,B1,B2,C,rank=rank,clusters=k,neighborhood=neighborhood,route='hard',residual_kind=residual,shrink=1.,budget=budget,minimum_groups=groups);error=None
                    except (ValueError,ArithmeticError,np.linalg.LinAlgError)as e:raw=None;error=str(e)
                    for route in ('hard','soft'):
                        for shrink in (.5,1.):
                            name=f'local_r{rank}_k{k}_{neighborhood}_{route}_{residual}_{shrink}'
                            if raw is None:refused[name]=error
                            else:local[name]=local_variant(raw,route,shrink)
    try:models['zero_pair_context_equal_local_cap']=fit_budget_context_mean(A,C,s['ab_act'],s['bc_act'],budget)
    except ValueError as e:refused['zero_pair_context_equal_local_cap']=str(e)
    fit_ms=(perf_counter()-t)*1000;fitcommit=sha256(repr(tuple((k,v.payload_digest if k.startswith('global_latent_')else v.digest)for k,v in models.items())+tuple((k,v.digest)for k,v in local.items())).encode()).hexdigest()
    selected={};dev_rows=0
    if meta['dev_path']:
        dp=root/meta['dev_path'];assert file_hash(dp)==meta['dev_sha']
        with np.load(dp,allow_pickle=False)as f:dev={k:f[k]for k in f.files}
        assert set(dev['act'])<=set(meta['known']);assert set(dev['g']).isdisjoint((*A.groups,*C.groups));dev_rows=len(dev['g'])
        w=weights(dev['g']);_,scale=moments(C.values,weights(np.asarray(C.groups)));loss={}
        for name,m in models.items():
            if m.model_bytes<=budget:
                y,_=m.predict(dev['x'][:,0]);loss[name]=float(w@np.mean(((y-dev['x'][:,1])/scale)**2,axis=1))
        choices={'dev_selected_baseline_no_labels':[k for k in loss if 'context'not in k],'dev_selected_baseline_all':list(loss)}
        for name,m in local.items():
            y,active,_,global_y=m.predict(dev['x'][:,0]);err=np.mean(((y-dev['x'][:,1])/scale)**2,axis=1);gerr=np.mean(((global_y-dev['x'][:,1])/scale)**2,axis=1)
            # DEV candidate gate: enough chart activity and no deterioration
            # over that chart's frozen global base on known-context DEV.
            if float(w@active)>=.20 and float(w@err)<=float(w@gerr):loss[name]=float(w@err)
        choices['dev_selected_local']=[k for k in loss if k.startswith('local_')]
        for label,keys in choices.items():
            if keys:selected[label]=min(keys,key=lambda k:(loss[k],k))
    cp=root/meta['cal_path'];assert file_hash(cp)==meta['cal_sha']
    with np.load(cp,allow_pickle=False)as f:cal={k:f[k]for k in f.files}
    hp=root/meta['held_source'];assert file_hash(hp)==meta['held_source_sha']
    with np.load(hp,allow_pickle=False)as f:h={k:f[k]for k in f.files}
    assert set(h['g']).isdisjoint((*A.groups,*C.groups,*cal['g'],*meta['dev']));assert set(cal['g']).isdisjoint(meta['dev'])
    allmodels=models|local;preds=[];digest=sha256(fitcommit.encode());audit=[]
    for name,m in (*allmodels.items(),*((k,allmodels[v])for k,v in selected.items())):
        label=selected.get(name,name);loc=label.startswith('local_')
        if loc:
            y,active,ww,global_y=m.predict(h['x'][:,0]);yc,active_c,wc,global_c=m.predict(cal['x'][:,0])
            if m.locals:
                change=replace_local_residual(m,0,new_bias=m.locals[0].bias+.05);z,aa,ww2,gg=change.predict(h['x'][:,0]);assert np.array_equal(ww,ww2)and np.array_equal(global_y,gg)
                unrelated=ww[:,0]==0;equal=np.all(np.asarray(y,dtype='<f8').view('<u8')==np.asarray(z,dtype='<f8').view('<u8'),axis=1)
                assert np.all(equal[unrelated]);audit.append(dict(model=name,unrelated_rows=int(unrelated.sum()),unrelated_exact=int(equal[unrelated].sum()),dependent_changed=int((~equal&~unrelated).sum()),soft_overlap=int(np.sum((ww>0).sum(1)>1)),held_rows=len(y)))
            else:audit.append(dict(model=name,unrelated_rows=len(y),unrelated_exact=len(y),dependent_changed=0,soft_overlap=0,held_rows=len(y)))
        else:
            y,_=m.predict(h['x'][:,0]);yc,_=m.predict(cal['x'][:,0]);active=np.zeros(len(y),bool);active_c=np.zeros(len(yc),bool);global_y=y;global_c=yc
        digest.update(y.tobytes());preds.append((name,label,m,loc,y,active,global_y,yc,active_c,global_c))
    predcommit=digest.hexdigest()
    ap=root/meta['held_audit'];assert file_hash(ap)==meta['held_sha']
    with np.load(ap,allow_pickle=False)as f:held={k:f[k]for k in f.files}
    assert np.array_equal(h['ids'],held['ids']);cw=weights(cal['g']);_,scale=moments(cal['x'][:,2],cw);mean=weights(np.asarray(C.groups))@C.values
    rows=[]
    for name,label,m,loc,y,active,global_y,yc,active_c,global_c in preds:
        ce=np.mean(((yc-cal['x'][:,2])/scale)**2,axis=1);gce=np.mean(((global_c-cal['x'][:,2])/scale)**2,axis=1);base_loss=np.mean(((mean-cal['x'][:,2])/scale)**2,axis=1)
        gain=1-float(cw@ce)/max(float(cw@base_loss),1e-12);local_gain=1-float(cw@ce)/max(float(cw@gce),1e-12);coverage=float(cw@active_c);cal_local=loc and coverage>=.20 and local_gain>=.02 and gain>=.05
        he=np.mean(((y-held['x'][:,1])/scale)**2,axis=1);ge=np.mean(((global_y-held['x'][:,1])/scale)**2,axis=1)
        for scope in ('known','held_activity'):
            known=np.isin(h['act'],meta['known']);mask=known if scope=='known'else~known;w=weights(h['g'][mask]);served=mask&active
            cond=None if not np.any(served)else float(np.sqrt(weights(h['g'][served])@he[served]));gcond=None if not np.any(served)else float(np.sqrt(weights(h['g'][served])@ge[served]))
            rows.append(dict(dataset=meta['dataset'],seed=meta['seed'],route=meta['route'],roles=meta['roles'],model=name,selected=selected.get(name),scope=scope,local_chart=loc,active_charts=len(m.locals)if loc else 0,collapsed_charts=m.collapsed_clusters if loc else 0,
                serving_cap=budget,model_bytes=m.model_bytes,retained_numeric_bytes=getattr(m,'retained_numeric_bytes',m.model_bytes),fit_family_ms=fit_ms,cal_gain=gain,cal_qualified=bool(gain>=.05),cal_local_gain=local_gain if loc else None,cal_local_coverage=coverage if loc else None,cal_local_qualified=bool(cal_local),
                held_rows=int(mask.sum()),held_local_coverage=float(w@active[mask])if loc else None,held_rms=float(np.sqrt(w@he[mask])),held_global_rms=float(np.sqrt(w@ge[mask])),held_local_conditional_rms=cond,held_global_on_local_rms=gcond,
                fit_AB_groups=len(set(A.groups)),fit_BC_groups=len(set(C.groups)),source_fit_rows=2*(len(A.ids)+len(C.ids)),direct_fit_pairs=0,dev_validation_rows=dev_rows if name in selected else 0,execution_permitted=False))
    return dict(dataset=meta['dataset'],seed=meta['seed'],route=meta['route'],fit_commitment=fitcommit,prediction_commitment=predcommit,refusals=refused,selected=selected,rows=rows,locality_audit=audit)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--wisdm-descriptors',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.mhealth and a.wisdm_descriptors:prepare(a.mhealth,a.wisdm_descriptors,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());cases=[]
    for meta in m['cases']:
        cases.append(evaluate(a.shards,meta));print(meta['dataset'],meta['seed'],meta['route'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version=m['version'],manifest=m,cases=cases),sort_keys=True,allow_nan=False))
