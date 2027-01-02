"""GEO25 measured acceleration covariance geometry, independent label teacher."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .extract_pamap2_spd_geometry import hash_snapshot
from .external_role_geometry import PAMAP2_SHA
from .benchmark_external_role_geometry import COHORT_SHA
from .predictive_geometry_uncertainty import group_weights
from .spd_observed_geometry import flat,decode,matrix_function,bures_components,rotate,fit_weights,score,RIDGES

PANELS=tuple(zip((250901,250907,250913,250921,250927,250933),(1,4,5,6,12,24)))
KINDS=('raw','root','log','invariant','spectral','bures')
ROLES=('chest','ankle','wrist')
FLAT_MODES=tuple(k+'_'+m for k in ('raw','root','invariant','spectral')for m in ('normalized','diagonal'))+('raw_physical','root_physical')
PRIMARY='bures_diagonal'
ALL_MODES=tuple(k+'_'+m for k in KINDS for m in ('normalized','diagonal'))+('bures_physical','raw_physical','root_physical','log_physical')
PRIMARY_CONTROLS=tuple(k for k in ALL_MODES if k!=PRIMARY)
MOMENTS_SHA='1ccb656538ae2ae299c5a0d4ab1fbc40da9cf350cd812d03a2fe532c056c6b19'


def make_triplets(actor,activity,groups,omit,cap,seed):
    actor=np.asarray(actor);activity=np.asarray(activity);allow=np.isin(actor,groups)&(activity!=omit if omit else True)
    idx=np.flatnonzero(allow);by={int(g):idx[actor[idx]==g]for g in groups}
    choices={g:{k:p[activity[p]==k]for k in np.unique(activity[p])}for g,p in by.items()}
    rows=[];query_groups=[]
    for group in groups:
        group=int(group);r=np.random.default_rng(seed+group*1009)
        eligible=[]
        for q in by[group]:
            k=activity[q];other=[g for g in groups if g!=group and k in choices[int(g)] and len(choices[int(g)])>=2]
            if other:eligible.append((q,other))
        if not eligible:raise ValueError("no other participant category match")
        selected=set();attempts=0
        while len(selected)<cap and attempts<cap*200:
            attempts+=1;q,other=eligible[r.integers(len(eligible))];g=int(r.choice(other));k=activity[q]
            pos=int(r.choice(choices[g][k]));neglabels=[a for a in choices[g]if a!=k]
            neg=int(r.choice(choices[g][r.choice(neglabels)]))
            selected.add((int(q),pos,neg))
        if len(selected)!=cap:raise ValueError("insufficient distinct observed category triplets")
        rows.extend(sorted(selected));query_groups.extend([group]*cap)
    T=np.array(rows,int);q=actor[T[:,0]]
    if np.any(q==actor[T[:,1]])or np.any(actor[T[:,1]]!=actor[T[:,2]])or np.any(activity[T[:,0]]!=activity[T[:,1]])or np.any(activity[T[:,0]]==activity[T[:,2]]):raise AssertionError("independent teacher category proxy")
    np.testing.assert_array_equal(q,np.array(query_groups))
    return T,np.array(query_groups)


def pair_features(values,T,kind):
    # Deterministic feature transform on actual used source slots only.
    ix=np.unique(T);v=values[ix];t=np.searchsorted(ix,T);a,p,n=t.T
    start=time.perf_counter()
    if kind=='bures':
        m,c=decode(v);root=matrix_function(c,'root')
        transform_ms=(time.perf_counter()-start)*1e3
        start=time.perf_counter();near=bures_components(m,c,root,a,p);far=bures_components(m,c,root,a,n)
        extra=root.nbytes;temporary=c.nbytes+root.nbytes
    else:
        f=flat(v,kind);transform_ms=(time.perf_counter()-start)*1e3
        start=time.perf_counter();near=(f[a]-f[p])**2;far=(f[a]-f[n])**2
        extra=0 if kind=='raw'else f.nbytes;temporary=f.nbytes
    return near,far,dict(used_windows=len(ix),base_moment_bytes=len(ix)*72,feature_extra_bytes=extra,transform_ms=transform_ms,pair_ms=(time.perf_counter()-start)*1e3,pair_output_bytes=near.nbytes+far.nbytes,named_feature_workspace_bytes=temporary)


def accuracy(m,g,take=None):
    if take is not None:m,g=m[take],g[take]
    if not len(m):return None
    h=np.where(m>1e-12,1.,np.where(m<-1e-12,0.,.5))
    return float(group_weights(g)@h)


def eval_metric(pair,w,g,query_activities,omitted):
    margin=score(pair[0],pair[1],w)
    return dict(accuracy=accuracy(margin,g),known_accuracy=accuracy(margin,g,query_activities!=omitted),
       omitted_accuracy=accuracy(margin,g,query_activities==omitted),
       per_actor={str(a):accuracy(margin,g,g==a)for a in np.unique(g)},ties=int(np.sum(abs(margin)<=1e-12)),correct=int(np.sum(margin>1e-12)),wrong=int(np.sum(margin< -1e-12)),triplets=len(g))


def random_rotation(seed):
    q,_=np.linalg.qr(np.random.default_rng(seed).normal(size=(3,3)))
    if np.linalg.det(q)<0:q[:,0]*=-1
    return q


def rotated_held(values,actor,groups,seed,role):
    r=np.array(values,copy=True)
    for g in groups:r[actor==g]=rotate(values[actor==g],random_rotation(seed+int(g)*1009+role*7919))
    return r


def one_role(values,actor,activity,triples,groups,held_people,seed,role,omitted):
    tf,tc,th=triples;gf,gc,gh=groups
    out={};timings={};rotation_parity={}
    rotated=rotated_held(values,actor,held_people,seed,role)
    common=rotate(values,random_rotation(seed+role*10007))
    for k in KINDS:
        fp=pair_features(values,tf,k);cp=pair_features(values,tc,k);hp=pair_features(values,th,k);rp=pair_features(rotated,th,k)
        cm=pair_features(common,th,k)
        if k in ('bures','raw','root','log'):
            # Physical Frobenius/mean sum common frame invariance; componentwise
            # diagonal feature distances not invariant to common rotation.
            e=max(float(np.max(abs(hp[i].sum(1)-cm[i].sum(1))))for i in (0,1))
            if e>1e-8:raise AssertionError("common rotation physical geometry")
            rotation_parity[k]=dict(common_physical_distance_max_error=e)
        if k in ('invariant','spectral'):
            e=max(float(np.max(abs(hp[i]-rp[i])))for i in (0,1))
            if e>1e-8:raise AssertionError("independent rotation invariant geometry")
            rotation_parity[k]=dict(independent_feature_pair_max_error=e)
        timings[k]=dict(fit=fp[2],cal=cp[2],held=hp[2])
        for mode in ('normalized','diagonal')+ (('physical',)if k in ('bures','raw','root','log')else ()):
            if mode=='physical':
                w=np.ones(fp[0].shape[1]);status=dict(converged=True);ridge=None;all_cal=[]
            elif mode=='normalized':
                w,status=fit_weights(fp[0],fp[1],gf,None);ridge=None;all_cal=[]
            else:
                choices=[]
                for lam in RIDGES:
                    v,st=fit_weights(fp[0],fp[1],gf,lam)
                    acc=accuracy(score(cp[0],cp[1],v),gc)
                    choices.append((acc,lam,v,st))
                acc,ridge,w,status=max(choices,key=lambda a:(a[0],-a[1]))
                all_cal=[dict(accuracy=a,ridge=l,converged=s['converged'],iterations=s['iterations'])for a,l,_,s in choices]
            cal=eval_metric(cp,w,gc,activity[tc[:,0]],omitted)
            held=eval_metric(hp,w,gh,activity[th[:,0]],omitted)
            rh=eval_metric(rp,w,gh,activity[th[:,0]],omitted)
            start=time.perf_counter()
            for _ in range(10):score(hp[0],hp[1],w)
            ms=(time.perf_counter()-start)*1e3/10
            out[k+'_'+mode]=dict(weights=w.tolist(),weights_numeric_bytes=w.nbytes,ridge=ridge,fit=status,all_cal=all_cal,cal=cal,held=held,rotated_held=rh,held_linear_score_ms=ms)
    return dict(role=ROLES[role],modes=out,timings=timings,rotation_parity=rotation_parity)


def aggregate(roles,part,mode):
    rr=[r['modes'][mode][part]for r in roles]
    def mean(k):
        v=[r[k]for r in rr if r[k]is not None];return float(np.mean(v))if v else None
    return dict(accuracy=mean('accuracy'),known_accuracy=mean('known_accuracy'),omitted_accuracy=mean('omitted_accuracy'),per_actor={k:float(np.mean([r['per_actor'][k]for r in rr]))for k in rr[0]['per_actor']},per_role={r['role']:r['modes'][mode][part]['accuracy']for r in roles},triplets=sum(r['triplets']for r in rr),ties=sum(r['ties']for r in rr))


def compare(roles,modes,primary,controls):
    control=max(controls,key=lambda k:(modes[k]['cal']['accuracy'],k))
    def gate(part):
        x=modes[primary][part];y=modes[control][part]
        return dict(gain=x['accuracy']-y['accuracy'],actors_improved=sum(x['per_actor'][g]>y['per_actor'][g]+1e-12 for g in y['per_actor']))
    c=gate('cal');h=gate('held')
    converged=all(r['modes'][primary]['fit']['converged']for r in roles)
    cp=c['gain']>=.03 and c['actors_improved']==2 and converged
    hp=h['gain']>=.03 and h['actors_improved']>=2 and converged
    return dict(primary=primary,control=control,cal=c,held=h,cal_promotes=cp,held_gate=hp,joint=cp and hp,primary_converged=converged)


def panel(a,k,v,eligible,seed,omit):
    selected=np.random.default_rng(seed).permutation(eligible);fit=selected[:3];cal=selected[3:5];held=selected[5:]
    if len(held)!=3:raise ValueError("expected 8 eligible protocol participants")
    tf,gf=make_triplets(a,k,fit,omit,128,seed+7);tc,gc=make_triplets(a,k,cal,omit,128,seed+17);th,gh=make_triplets(a,k,held,None,256,seed+27)
    roles=[one_role(v[:,j,:],a,k,(tf,tc,th),(gf,gc,gh),held,seed,j,omit)for j in range(3)]
    modes={name:{part:aggregate(roles,part,name)for part in ('cal','held','rotated_held')}for name in ALL_MODES}
    return dict(seed=seed,omitted_activity=omit,fit_groups=fit.tolist(),cal_groups=cal.tolist(),held_groups=held.tolist(),
                fit_teacher_triplets=len(tf),cal_teacher_triplets=len(tc),held_teacher_triplets=len(th),held_omitted_query_triplets=int(np.sum(k[th[:,0]]==omit)),
                fit_triplet_indices=tf.tolist(),cal_triplet_indices=tc.tolist(),held_triplet_indices=th.tolist(),
                roles=roles,modes=modes,primary=compare(roles,modes,PRIMARY,PRIMARY_CONTROLS),log_secondary=compare(roles,modes,'log_diagonal',FLAT_MODES))


def summary(panels):
    avg=lambda a:float(np.mean([v for v in a if v is not None]))if any(v is not None for v in a)else None
    out={}
    for m in ALL_MODES:
        r=[p['modes'][m]for p in panels]
        out[m]={part:{k:avg([x[part][k]for x in r])for k in ('accuracy','known_accuracy','omitted_accuracy')}for part in ('cal','held','rotated_held')}
        out[m]['weight_bytes_per_role']=panels[0]['roles'][0]['modes'][m]['weights_numeric_bytes']
    gates={}
    for name in ('primary','log_secondary'):
        g=[p[name]for p in panels]
        gates[name]=dict(cal_promotes=sum(v['cal_promotes']for v in g),held_gates=sum(v['held_gate']for v in g),joint=sum(v['joint']for v in g),controls=[v['control']for v in g],selected_control_held_accuracy=avg([p['modes'][v['control']]['held']['accuracy']for p,v in zip(panels,g)]))
    return dict(panels=len(panels),held_teacher_triplets=sum(p['held_teacher_triplets']for p in panels),held_omitted_query_triplets=sum(p['held_omitted_query_triplets']for p in panels),modes=out,gates=gates)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--moments',required=True,type=Path);parser.add_argument('--quick',action='store_true');parser.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO25_PAMAP2_SPD_RESULTS.json'));ar=parser.parse_args()
    with np.load(ar.moments,allow_pickle=False)as data:a,k,t,v=(data[x]for x in ('actor','activity','start','moments'))
    if hash_snapshot(a,k,t,v)!=MOMENTS_SHA:raise ValueError("verified raw moment snapshot")
    eligible=np.array([g for g in np.unique(a)if len(set(k[(a==g)&(k<=6)]))>=4])
    a=np.repeat(a,2);k=np.repeat(k,2);v=v.reshape(-1,3,9);rows=[]
    for seed,omit in (PANELS[:1]if ar.quick else PANELS):
        r=panel(a,k,v,eligible,seed,omit);rows.append(r);print(seed,omit,r['primary'],r['log_secondary'],flush=True)
    obj=dict(scope='Same-device observed category-proxy retrieval across participants, Gaussian moment geometry not identity/pose/fact/native/HKB or clinical/causal claim.',pamap2_archive_sha256=PAMAP2_SHA,cohort_descriptor_sha256=COHORT_SHA,moment_snapshot_sha256=MOMENTS_SHA,eligible_participants=eligible.tolist(),quick=ar.quick,panels=rows,summary=summary(rows))
    ar.output.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':main()
