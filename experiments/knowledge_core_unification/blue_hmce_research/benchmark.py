#!/usr/bin/env python3
"""R1 independent detached evaluation of the actual Engineering TypedAtlas64.

No native owner, simulated ticks, tokenizer, or language generation. The
encoder receives only witnessed Observation+64D physical query. Every gold
label stays in the independent scoring path. FIT/CAL/HELD are disjoint by
source; candidate/source configuration is frozen before all held tests.
"""
from __future__ import annotations
import argparse
import dataclasses
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time
from collections import Counter,defaultdict
import numpy as np
import dataset

VARIANTS=('stock','a_only','b_only','fixed','adaptive','dense_matched','dense','sham')
EVAL_SPLITS=('fit','cal','held_seen','held_combo','held_unknown','held_role_pair','held_context_pair','held_paraphrase_pair')
PAIR_SPLITS=('held_role_pair','held_context_pair','held_paraphrase_pair','held_trajectory')
RIDGE=.1


def require(value,message):
    if not value:raise ValueError(message)


def sha(x):return hashlib.sha256(x).hexdigest()
def asha(x):return sha(np.ascontiguousarray(x,dtype='<f4').tobytes())
def fsha(x):return sha(np.ascontiguousarray(x,dtype='<f8').tobytes())

def to_json(obj):return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))


def load_api(path):
    payload=Path(path).read_bytes();pin=sha(payload)
    spec=importlib.util.spec_from_file_location('r1_typed_geometry',path)
    api=importlib.util.module_from_spec(spec);sys.modules[spec.name]=api;spec.loader.exec_module(api)
    require(sha(Path(path).read_bytes())==pin,'candidate source changed during import')
    return api,pin


def unit_rows(x):
    x=np.asarray(x,dtype=np.float64);n=np.linalg.norm(x,axis=1,keepdims=True)
    return np.divide(x,n,out=np.zeros_like(x),where=n>1e-12)


def ridge_fit(X,Y):
    X=np.asarray(X,dtype=np.float64);Y=np.asarray(Y,dtype=np.float64)
    if Y.ndim==1:Y=Y[:,None]
    Z=np.concatenate([X,np.ones((len(X),1))],axis=1);reg=np.eye(Z.shape[1])*RIDGE;reg[-1,-1]=1e-8
    W=np.linalg.solve(Z.T@Z+reg,Z.T@Y)
    require(np.all(np.isfinite(W)),'finite detached readout weights')
    return W


def ridge_apply(X,W):
    X=np.asarray(X,dtype=np.float64);return X@W[:-1]+W[-1]


def class_metrics(y,pred,classes):
    y=np.asarray(y);pred=np.asarray(pred)
    require(y.shape==pred.shape and len(y)>0,'class metrics inventory')
    recall=[];conf=np.zeros((classes,classes),dtype=np.int64)
    np.add.at(conf,(y,pred),1)
    for i in range(classes):
        if np.any(y==i):recall.append(float(np.mean(pred[y==i]==i)))
    return {'correct':int(np.sum(pred==y)),'n':int(len(y)),'accuracy':float(np.mean(pred==y)),'macro_recall':float(np.mean(recall)),'support':np.bincount(y,minlength=classes).tolist(),'confusion':conf.tolist()}


def pair_geometry(rows,F,indices):
    groups=defaultdict(list)
    for i in indices:
        g=rows[int(i)].gold
        require(g.pair_id is not None,'paired source id')
        groups[g.pair_id].append(int(i))
    exact=near=0;distance=[];angles=[];norm_delta=[]
    for pid,ii in sorted(groups.items()):
        require(len(ii)==2,'complete pair')
        a,b=F[ii];exact+=int(np.array_equal(a,b));delta=float(np.linalg.norm(a.astype(np.float64)-b.astype(np.float64)));distance.append(delta);norm_delta.append(abs(float(np.linalg.norm(a))-float(np.linalg.norm(b))))
        nu=float(np.linalg.norm(a)*np.linalg.norm(b));cos=float(np.clip(float(a.astype(np.float64)@b.astype(np.float64))/nu,-1,1))if nu>1e-12 else 1.
        near+=int(cos>=.99999);angles.append(float(np.arccos(cos)))
    return {'pairs':len(groups),'byte_equal':exact,'cosine_ge_0.99999':near,'median_l2':float(np.median(distance)),'max_l2':max(distance),'median_angle_rad':float(np.median(angles)),'max_norm_delta':max(norm_delta)}


def noisy_paraphrase_geometry(rows,F,indices):
    groups=defaultdict(list)
    for i in indices:
        g=rows[int(i)].gold;groups[(g.identity,g.role,g.context)].append(int(i))
    dif=[];eq=0
    for a,b in groups.values():
        x,y=F[a],F[b];eq+=int(np.array_equal(x,y));dif.append(float(np.linalg.norm(x.astype(float)-y.astype(float))))
    return {'pairs':len(groups),'byte_equal':eq,'median_l2':float(np.median(dif))}


def classify_pairs(rows,labels,pred,indices):
    groups=defaultdict(list)
    for i in indices:groups[rows[int(i)].gold.pair_id].append(int(i))
    both=distinct=correct_relation=0
    for ii in groups.values():
        require(len(ii)==2,'complete pair');a,b=ii
        both+=int(pred[a]==labels[a]and pred[b]==labels[b]);distinct+=int(pred[a]!=pred[b]);correct_relation+=int((pred[a]!=pred[b])==(labels[a]!=labels[b]))
    return {'pairs':len(groups),'both_correct':both,'predicted_distinct':distinct,'same_or_flip_relation_correct':correct_relation}


def identity_probe(rows,F,fit_idx,cal_idx,split_idx):
    ids=np.array([r.gold.identity for r in rows]);V=unit_rows(F)
    gallery=np.stack([unit_rows(V[fit_idx[ids[fit_idx]==i]].mean(0,keepdims=True))[0]for i in range(dataset.KNOWN)])
    S=V@gallery.T;pred=np.argmax(S,axis=1)
    wrong=S[cal_idx].copy();wrong[np.arange(len(cal_idx)),ids[cal_idx]]=-np.inf
    threshold=float(np.quantile(np.max(wrong,axis=1),.95));out={}
    for spl,ix in split_idx.items():
        if spl.startswith('fit_trajectory')or spl.startswith('held_trajectory'):continue
        keep=S[ix].max(axis=1)>threshold
        true=pred[ix]==ids[ix];enrolled=ids[ix]<dataset.KNOWN;tc=np.sum(true&enrolled)
        z={'n':len(ix),'enrolled':int(np.sum(enrolled)),'correct':int(tc),'accepted':int(keep.sum()),'accepted_correct':int(np.sum(keep&true&enrolled)),'accepted_unknown':int(np.sum(keep&~enrolled))}
        known=ix[enrolled];tw=known[np.array([rows[i].gold.twin_partner is not None for i in known],dtype=bool)]
        if len(tw):
            target=ids[tw];partner=np.array([rows[i].gold.twin_partner for i in tw]);margin=S[tw,target]-S[tw,partner]
            z['twins']={'n':len(tw),'target_over_twin':int(np.sum(margin>1e-8)),'ties':int(np.sum(np.abs(margin)<=1e-8)),'median_margin':float(np.median(margin)),'top1_correct':int(np.sum(pred[tw]==target))}
        out[spl]=z
    return {'cal_wrong_max_p95_threshold':threshold,'probe_boundary':'given literal identity evidence in typed modes; not autonomous recognition','splits':out,'gallery_sha':fsha(gallery)},pred


def evaluate(rows,F,static,Fname):
    """Independent, fixed-capacity readout on actual encoded vectors."""
    fit=np.array([i for i,r in enumerate(rows)if r.gold.split=='fit'],dtype=np.int64)
    cal=np.array([i for i,r in enumerate(rows)if r.gold.split=='cal'],dtype=np.int64)
    splits={s:np.array([i for i,r in enumerate(rows)if r.gold.split==s],dtype=np.int64)for s in ('fit','cal','held_seen','held_combo','held_unknown','held_role_pair','held_context_pair','held_paraphrase_pair','fit_trajectory','held_trajectory')}
    target={'relation':np.array([r.gold.relation_label for r in rows]),'opposing':np.array([r.gold.opposing_label for r in rows]),'random_negative':np.array([r.gold.random_label for r in rows])}
    out={'vector_space':Fname,'readout_C':RIDGE,'fit_regular_sources':len(fit),'classification':{},'geometry':{},'weight_receipts':{}}
    arrays={}
    for name,y in target.items():
        C=2 if name=='opposing'else dataset.CLASSES;W=ridge_fit(F[fit],np.eye(C)[y[fit]]);P=np.argmax(ridge_apply(F,W),axis=1)
        out['classification'][name]={'splits':{s:class_metrics(y[ix],P[ix],C)for s,ix in splits.items()if 'trajectory'not in s},'paired':{s:classify_pairs(rows,y,P,splits[s])for s in PAIR_SPLITS if s!='held_trajectory'}}
        out['weight_receipts'][name]={'parameters':int(W.size),'sha256':fsha(W)};arrays['W_'+name]=W;arrays['pred_'+name]=P.astype(np.int16)
    identity,pid=identity_probe(rows,F,fit,cal,splits);out['identity_gallery']=identity;arrays['pred_identity']=pid.astype(np.int16)
    # A and B fidelity are scored separately from semantic relation labels.
    aa=np.array([r.gold.a_true for r in rows]);am=np.array([r.gold.a_measured for r in rows]);bb=np.array([r.gold.b_true for r in rows]);bs=np.array([r.gold.b_state for r in rows]);
    wa=ridge_fit(F[fit],am[fit]);pa=ridge_apply(F,wa);wb=ridge_fit(F[fit],bb[fit]);pb=(ridge_apply(F,wb)>=.5).astype(np.int32)
    # Explicit-absence/unknown/positive evidence readout: independent 3-class per label,
    # not a rule treating missing labels as false.
    ws=[];ps=[]
    for k in range(dataset.B_DIM):
        y=bs[:,k]+1;w=ridge_fit(F[fit],np.eye(3)[y[fit]]);pred=np.argmax(ridge_apply(F,w),axis=1)-1;ws.append(w);ps.append(pred)
    ws=np.stack(ws);ps=np.stack(ps,axis=1)
    out['properties']={}
    for spl,ix in splits.items():
        if 'trajectory'in spl:continue
        b=bb[ix];p=pb[ix];m=bs[ix]>=0;u=~m;true_pos=np.sum((b==1)&(p==1));fp=np.sum((b==0)&(p==1));fn=np.sum((b==1)&(p==0));pstate=ps[ix];state=bs[ix];
        out['properties'][spl]={'n':len(ix),'A_measured_RMSE':float(np.sqrt(np.mean((pa[ix]-am[ix])**2))),'A_underlying_RMSE':float(np.sqrt(np.mean((pa[ix]-aa[ix])**2))),'B_true_bit_accuracy':float(np.mean(b==p)),'B_true_exact':int(np.sum(np.all(b==p,axis=1))),'B_true_F1':float(2*true_pos/max(1,2*true_pos+fp+fn)),'B_observed_bits':int(m.sum()),'B_observed_state_correct':int(np.sum((pstate==state)&m)),'B_unknown_bits':int(u.sum()),'B_unknown_state_correct':int(np.sum((pstate==state)&u)),'B_full_evidence_state_exact':int(np.sum(np.all(pstate==state,axis=1)))}
    for name,w in [('A_measured',wa),('B_truth',wb),('B_evidence_states',ws)]:out['weight_receipts'][name]={'parameters':int(w.size),'sha256':fsha(w)};arrays['W_'+name]=w
    arrays['pred_A_measured']=pa.astype(np.float32);arrays['pred_B_truth']=pb.astype(np.int8);arrays['pred_B_evidence_states']=ps.astype(np.int8)
    for spl in PAIR_SPLITS:out['geometry'][spl]=pair_geometry(rows,F,splits[spl])
    out['geometry']['held_noisy_wrapper']=noisy_paraphrase_geometry(rows,F,splits['held_combo'])
    # Sequence position supplied only as observed source path, not phase/teacher target.
    traj_train=splits['fit_trajectory'];traj_held=splits['held_trajectory'];y=np.array([r.gold.direction if r.gold.direction is not None else -1 for r in rows]);t={}
    for label,G in [('ordered',F),('static_path_omitted',static)]:
        W=ridge_fit(G[traj_train],np.eye(2)[y[traj_train]]);P=np.argmax(ridge_apply(G,W),axis=1);t[label]={'fit':class_metrics(y[traj_train],P[traj_train],2),'held':class_metrics(y[traj_held],P[traj_held],2),'held_pairs':classify_pairs(rows,y,P,traj_held),'held_geometry':pair_geometry(rows,G,traj_held),'parameters':int(W.size),'W_sha':fsha(W)};arrays['W_trajectory_'+label]=W;arrays['pred_trajectory_'+label]=P[traj_held].astype(np.int8)
    out['trajectory']=t
    return out,arrays


def receipt_json(row,receipt,variant):
    # Each vector and typed array retained in NPZ with its own exact byte SHA.
    return {'source_id':row.gold.source_id,'variant':variant,'source_sha':receipt.source_sha,'identity_sha':receipt.identity_sha,'identity_known':receipt.identity_known,'status':receipt.status,'digest':receipt.digest,'model_sha':receipt.model_sha,'vector_sha':asha(receipt.vector),'typed_sha':asha(receipt.typed),'angle':float(receipt.angle),'norm':float(receipt.norm),'blocks':[dataclasses.asdict(b)for b in receipt.blocks],'property_states':receipt.property_states}


def gzip_lines(path,rows):
    with open(path,'wb')as f:
        with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0,compresslevel=5)as z:
            for row in rows:z.write((to_json(row)+'\n').encode('utf-8'))


def run(seed,family,api,pin,out,save_vectors=True):
    t0=time.perf_counter();rows=dataset.build(seed,family,api);ds=dataset.dataset_receipt(rows)
    t_data=time.perf_counter()-t0
    atlas=api.TypedAtlas64(seed=seed,max_edges_per_dest=2,bridge_strength=.25,angle=.35)
    for r in rows:
        if r.gold.split in ('fit','fit_trajectory','cal'):
            atlas.observe(r.observation,split='cal'if r.gold.split=='cal'else'fit')
    t_f0=time.perf_counter();summary=atlas.fit();t_fit=time.perf_counter()-t_f0
    pre=to_json(summary);require(summary['fit_sources']==896 and summary['cal_sources']==384,'exact allowed fit/cal source inventory')
    bridge=atlas.bridge_snapshot()if hasattr(atlas,'bridge_snapshot')else None
    if bridge is not None:
        # Do not silently drop snapshot verification errors.
        if hasattr(atlas,'verify_bridge_snapshot'):require(atlas.verify_bridge_snapshot(bridge) is not False,'bridge snapshot mismatch')
        (out/'bridge_snapshot.json').write_text(to_json(bridge)+'\n')
    reports={};arrays={};rec=[];params=summary['parameters'];models={}
    for variant in VARIANTS:
        t1=time.perf_counter();V=[];T=[];S=[];U=[];known_ok=0;property_ok=0;angles=[];norm_delta=[];status=Counter();digest_pairs={}
        for k,r in enumerate(rows):
            rr=atlas.encode(r.observation,base_query=r.base_query,variant=variant)
            require(rr.vector.shape==(64,)and rr.typed.shape==(64,)and rr.vector.dtype==np.dtype('<f4'),'actual candidate vector contract')
            require(np.all(np.isfinite(rr.vector))and np.all(np.isfinite(rr.typed)),'finite geometry')
            norm_delta.append(abs(float(np.linalg.norm(rr.vector.astype(float)))-float(np.linalg.norm(r.base_query.astype(float)))))
            V.append(rr.vector.copy());T.append(rr.typed.copy());angles.append(float(rr.angle));status[rr.status]+=1
            known_ok+=int(rr.identity_known==(r.gold.identity<dataset.KNOWN))
            states={(k,name):state for k,name,state in rr.property_states};expected={('A',f'a{k}'):'observed'for k in range(dataset.A_DIM)};expected.update({('B',f'category:b{k:02d}'):'observed'if value else'explicit_absence'for k,value in enumerate(r.gold.b_state)if value>=0})
            property_ok+=int(states==expected)
            rec.append(receipt_json(r,rr,variant))
            if r.gold.kind=='trajectory':
                # Counterfactual omits path witnesses only; no order supplied via base query.
                r0=atlas.encode(dataclasses.replace(r.observation,path=()),base_query=r.base_query,variant=variant)
                S.append(r0.vector.copy());U.append(r0.typed.copy())
            else:S.append(rr.vector.copy());U.append(rr.typed.copy())
        V=np.stack(V);T=np.stack(T);S=np.stack(S);U=np.stack(U)
        require(max(norm_delta)<2e-6,'64D norm matched')
        require(known_ok==len(rows),'exact supplied identity authority status')
        require(property_ok==len(rows),'literal property states unchanged by geometry')
        if variant=='stock':require(np.array_equal(V,np.stack([r.base_query for r in rows])),'stock physical query exact')
        models[variant]=(V,T,S,U)
        rep={}
        for label,F,static in [('physical64',V,S),('typed64',T,U)]:
            a,b=evaluate(rows,F,static,label);rep[label]=a
            if save_vectors:
                for name,val in b.items():arrays[f'{variant}_{label}_{name}']=val
        reports[variant]={'bridge_parameter_count':int(params[variant]),'physical_encode_eval_wall_s':time.perf_counter()-t1,'geometry_source_rows':len(rows),'identity_known_status_exact':known_ok,'literal_property_receipt_exact':property_ok,'max_physical_norm_delta':max(norm_delta),'angle_min':min(angles),'angle_max':max(angles),'status':dict(status),'vector_sha':asha(V),'typed_sha':asha(T),'metrics':rep}
        if save_vectors: arrays[f'{variant}_physical64']=V;arrays[f'{variant}_typed64']=T;arrays[f'{variant}_trajectory_static_physical64']=S[[r.gold.kind=='trajectory'for r in rows]];arrays[f'{variant}_trajectory_static_typed64']=U[[r.gold.kind=='trajectory'for r in rows]]
    require(to_json(atlas.summary())==pre,'evaluation mutated candidate fit')
    va=models['adaptive'][0];vs=models['sham'][0];base=np.stack([r.base_query for r in rows]);
    # Actual measured candidate/sham angles and norm, not assumed from config.
    b=unit_rows(base);u=unit_rows(va);v=unit_rows(vs);ang1=np.arccos(np.clip(np.sum(b*u,axis=1),-1,1));ang2=np.arccos(np.clip(np.sum(b*v,axis=1),-1,1))
    max_angle=float(np.max(np.abs(ang1-ang2)));max_norm=float(np.max(np.abs(np.linalg.norm(va.astype(float),axis=1)-np.linalg.norm(vs.astype(float),axis=1))))
    require(max_angle<=2e-6 and max_norm<=2e-6,'actual per-source sham match')
    require(params['dense_matched']<=params['adaptive'],'matched dense budget upper bound')
    # Supplied literal anchor remains byte-exact across source views and modes in typed block.
    identity_block=summary['layout']['identity'];anchor_groups={};viol=0
    for k,r in enumerate(rows):
        for variant in VARIANTS:
            a=models[variant][1][k,:identity_block].tobytes();key=r.gold.identity
            if key not in anchor_groups:anchor_groups[key]=a
            else:viol+=int(a!=anchor_groups[key])
    require(viol==0,'literal typed identity anchor not stable')
    arrays['base_query']=base
    if save_vectors:
        np.savez_compressed(out/'vectors_weights_predictions.npz',**arrays)
        gzip_lines(out/'source_rows.jsonl.gz',({'observation':{**dataclasses.asdict(r.observation),'raw':r.observation.raw.decode('utf-8')},'gold':dataclasses.asdict(r.gold),'base_sha':asha(r.base_query)}for r in rows))
        gzip_lines(out/'geometry_receipts.jsonl.gz',rec)
    files={p.name:{'sha256':sha(p.read_bytes()),'bytes':p.stat().st_size}for p in out.glob('*')if p.is_file()and p.name!='report.json'}
    report={'scope':'DETACHED synthetic, no native owner/events/ticks/generation/GPU','seed':seed,'family':family,'candidate_source_sha':pin,'dataset':ds,'configuration':{'angle':.35,'bridge_strength':.25,'max_edges_per_dest':2,'ridge_probe':RIDGE,'output_dim':64,'no_held_fit':True,'identity_authority_provided':True,'readout_teacher_labels_separate':True},'candidate_summary':summary,'parameter_budget':{'actual_bridge_params':params,'dense_matched_equal_to_adaptive':params['dense_matched']==params['adaptive'],'fixed_untrained_vs_adaptive_trained':True,'all_detached_readout_shapes_same':True},'checks':{'frozen_evaluation':True,'supplied_literal_identity_stable_all_modes_views':True,'identity_anchor_byte_violations':viol,'max_actual_adaptive_sham_angle_delta_rad':max_angle,'max_actual_adaptive_sham_norm_delta':max_norm},'time':{'dataset_wall_s':t_data,'fit_wall_s':t_fit,'total_wall_s':time.perf_counter()-t0,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},'variants':reports,'files':files}
    (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate',type=Path,default=Path(__file__).parent.parent/'blue_hmce_engineering'/'typed_geometry.py');p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=list(dataset.SEEDS));p.add_argument('--families',nargs='+',choices=dataset.FAMILIES,default=list(dataset.FAMILIES));p.add_argument('--compact-only',action='store_true');a=p.parse_args()
    require(not a.out.exists(),'unique result root; never overwrite evidence');a.out.mkdir(parents=True)
    api,pin=load_api(a.candidate);top=[]
    for seed in a.seeds:
        for family in a.families:
            out=a.out/f'{seed}-{family}';out.mkdir();report=run(seed,family,api,pin,out,not a.compact_only)
            print(seed,family,'rows',report['dataset']['rows'],'params',report['parameter_budget']['actual_bridge_params'],'s',round(report['time']['total_wall_s'],2),flush=True)
            top.append({'seed':seed,'family':family,'report':str(out.relative_to(a.out)/'report.json'),'report_sha':sha((out/'report.json').read_bytes())})
    candidate_final_sha=sha(a.candidate.read_bytes());require(candidate_final_sha==pin,'candidate modified during complete benchmark; retain partial but do not silently certify')
    (a.out/'index.json').write_text(json.dumps({'candidate_source_sha':pin,'worlds':top,'compact_only':a.compact_only,'scope':'detached synthetic'},indent=2)+'\n')
if __name__=='__main__':main()
