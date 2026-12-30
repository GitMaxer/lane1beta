#!/usr/bin/env python3
"""R3 local source-history plasticity with actual equal common FP64 dose.

Uses frozen detached R1 actual vectors and exact source literal spans. No
native owner, language generation, true role inference or held fit. The
route operator is defined on witnessed source history before teacher label.
"""
from __future__ import annotations
import argparse,gzip,hashlib,json,math,resource,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from benchmark import require,sha,asha,fsha,unit_rows,class_metrics

ARMS=('stock_physical','adaptive_physical_full','adaptive_typed_full','role_local','role_norm_sham','role_angle_sham','role_aligned_permuted','fixed_role_local','context_local','context_angle_sham')
BLOCKS=('identity','a','b','role','context','path')
TASKS=('relation_label','opposing_label','random_label')
ORDERS=('AB','BA')
EPOCHS=2;GAIN=.1;CAP=.035;COS_SHARED=.9;REMOVE_PARALLEL=.5
ROLE=ARMS.index('role_local');ALIGNED=ARMS.index('role_aligned_permuted')


def literal(raw,span):
    require(span is not None and type(span['start'])is int and type(span['end'])is int and 0<=span['start']<span['end']<=len(raw),'valid witnessed span')
    return raw[span['start']:span['end']].decode('utf-8','strict')


def route_key(source):
    # Route derives ONLY exact source bytes+spans, not hidden Gold labels.
    raw=source['raw'].encode('utf-8','strict');identity=literal(raw,source['identity']);role=literal(raw,source['role']);context=literal(raw,source['context'][0])
    require(role in ('role0','role1','role2','role3')and context in ('ctx0','ctx1','ctx2','ctx3'),'declared source vocabulary')
    return identity,int(role[-1]),int(context[-1])


def load_world(path):
    report=json.loads((path/'report.json').read_text());source_file=path/'source_rows.jsonl.gz';vec_file=path/'vectors_weights_predictions.npz'
    for p in (source_file,vec_file):require(sha(p.read_bytes())==report['files'][p.name]['sha256'],'source R1 file digest')
    with gzip.open(source_file,'rt',encoding='utf-8')as f:source=[json.loads(l)for l in f]
    rows=[r['gold']for r in source];routes=[route_key(r['observation'])for r in source];require(len(rows)==report['dataset']['rows'],'source count')
    for row,key in zip(rows,routes):require(key[1:]==(row['role'],row['context']),'actual witnessed role/context agrees with held scoring metadata')
    a=np.load(vec_file,allow_pickle=False);vs={}
    for variant,space in [('stock','physical64'),('adaptive','physical64'),('adaptive','typed64'),('fixed','typed64'),('sham','typed64')]:
        x=a[f'{variant}_{space}'];key='vector_sha'if space=='physical64'else'typed_sha';require(asha(x)==report['variants'][variant][key],'R1 vector exact bytes');vs[f'{variant}_{space}']=x
    # Engineering sham is exact permutation/sign transform in the typed residual.
    seed=report['seed'];k=report['candidate_summary']['layout']['identity'];g=np.random.default_rng(np.random.SeedSequence([seed,14791]));p=g.permutation(64-k)+k;sign=np.where(g.random(64-k)<.5,-1.,1.);perm=np.concatenate([np.arange(k),p]);sgn=np.concatenate([np.ones(k),sign]);
    require(np.array_equal(vs['adaptive_typed64'][:,perm]*sgn,vs['sham_typed64']),'exact saved aligned coordinate transform')
    X=np.stack([unit_rows(vs[name])for name in ['stock_physical64','adaptive_physical64','adaptive_typed64','adaptive_typed64','adaptive_typed64','adaptive_typed64','sham_typed64','fixed_typed64','adaptive_typed64','adaptive_typed64']]);
    require(np.max(np.abs(X[ROLE][:,perm]*sgn-X[ALIGNED]))<=1e-12,'unit-vector equivariance')
    layout=report['candidate_summary']['layout'];slices=[];start=0
    for n in BLOCKS:slices.append(slice(start,start+layout[n]));start+=layout[n]
    require(start==64,'native-width typed chart')
    return report,rows,routes,X,perm,sgn,slices


def history_reference(history,key):
    i,r,c=key
    o=history.get((i,r^2,c));kind=2 if o is not None else 0
    if o is None:
        o=history.get((i,r^1,c));kind=1 if o is not None else 0
    co=history.get((i,r,c^1));return o,kind,co


def local_direction(x,z,slices):
    y=x.copy();mask=0
    if z is None:return y,mask
    for i,sl in enumerate(slices):
        a=x[sl];b=z[sl];nu=float(np.linalg.norm(a)*np.linalg.norm(b));dot=float(a@b)
        if nu>1e-12 and dot/nu>=COS_SHARED:
            y[sl]=a-REMOVE_PARALLEL*(dot/float(b@b))*b;mask|=1<<i
    require(np.linalg.norm(y)<=np.linalg.norm(x)+1e-12,'local direction no amplification')
    return y,mask


def geom_angle(x,y):
    u=x/np.linalg.norm(x);parallel=float(u@y);return float(math.atan2(float(np.linalg.norm(y-parallel*u)),parallel))


def angle_sham(x,y,seed,source_id,step,kind):
    nx=float(np.linalg.norm(x));ny=float(np.linalg.norm(y))
    if np.array_equal(x,y):return x.copy()
    u=x/nx;parallel=float(u@y);orth=y-parallel*u;tn=float(np.linalg.norm(orth))
    if tn<=1e-12:return u*parallel
    # Deterministic independent source+step tangent; no teacher, scores or held.
    digest=hashlib.sha256(f'R3-sham|{seed}|{source_id}|{step}|{kind}'.encode()).digest();g=np.random.default_rng(int.from_bytes(digest[:16],'little'));a=g.normal(size=64);a=a-float(a@u)*u
    if np.linalg.norm(a)<=1e-12:a=np.eye(64)[int(np.argmin(np.abs(u)))].copy();a-=float(a@u)*u
    out=parallel*u+tn*(a/np.linalg.norm(a));require(abs(np.linalg.norm(out)-ny)<=1e-10 and abs(geom_angle(x,out)-geom_angle(x,y))<=1e-10,'actual local angle/norm match');return out


def softmax(x):
    z=x-x.max(axis=-1,keepdims=True);e=np.exp(z);return e/e.sum(axis=-1,keepdims=True)


def predict(X,W):return np.argmax(np.einsum('mnd,mdc->mnc',X,W),axis=2)


def held_pairs(rows,labels,P):
    groups={spl:defaultdict(list)for spl in ('held_role_pair','held_context_pair','held_paraphrase_pair','held_trajectory')}
    for i,r in enumerate(rows):
        if r['split']in groups:groups[r['split']][r['pair_id']].append(i)
    out={}
    for m,arm in enumerate(ARMS):
        item={}
        for spl,pairs in groups.items():
            count=diff=both=both_diff=pred_diff=rel=0
            for a,b in pairs.values():
                different=bool(labels[a]!=labels[b]);correct=bool(P[m,a]==labels[a]and P[m,b]==labels[b]);pd=bool(P[m,a]!=P[m,b]);count+=1;diff+=int(different);both+=int(correct);both_diff+=int(different and correct);pred_diff+=int(pd);rel+=int(pd==different)
            item[spl]={'pairs':count,'different_gold_pairs':diff,'both_correct':both,'both_correct_different_gold':both_diff,'predicted_distinct':pred_diff,'relation_same_or_flip_correct':rel}
        out[arm]=item
    return out


def endpoint(rows,labels,P,phase_idx):
    out={}
    for m,arm in enumerate(ARMS):
        item={}
        for phase in ('A','B'):
            item[phase]={}
            for spl,ix in phase_idx[phase].items():item[phase][spl]=class_metrics(labels[ix],P[m,ix],4)
        out[arm]=item
    return out


def retention(before,after,labels,old,new,phase_indices):
    out={}
    for m,arm in enumerate(ARMS):
        item={}
        for split in ('fit','held_seen','held_combo'):
            prior=phase_indices[old][split];future=phase_indices[new][split];b=before[m,prior]==labels[prior];a=after[m,prior]==labels[prior];bb=before[m,future]==labels[future];aa=after[m,future]==labels[future]
            item[split]={'old_n':len(prior),'old_prior_correct':int(b.sum()),'old_after_correct':int(a.sum()),'old_retained_same':int(np.sum(a&b)),'old_lost':int(np.sum(b&~a)),'old_newly_correct':int(np.sum(~b&a)),'new_n':len(future),'new_prior_correct':int(bb.sum()),'new_after_correct':int(aa.sum()),'new_gain':int(aa.sum()-bb.sum()),'new_newly_correct':int(np.sum(aa&~bb)),'new_prior_lost':int(np.sum(bb&~aa))}
        out[arm]=item
    return out


def run_one(report,rows,routes,X,perm,sgn,slices,task,order):
    M=len(ARMS);N=len(rows);D=64;C=4;seed=report['seed']
    require(X.shape==(M,N,D),'R3 exact geometry inventory')
    phase_idx={phase:{split:np.array([i for i,r in enumerate(rows)if r['split']==split and ('A'if routes[i][1]<2 else'B')==phase],dtype=np.int32)for split in ('fit','held_seen','held_combo')}for phase in ('A','B')}
    for phase in ('A','B'):require(len(phase_idx[phase]['fit'])==384,'exact phase fit source count')
    labels=np.array([r[task]for r in rows],dtype=np.int32)
    rng=np.random.default_rng(np.random.SeedSequence([seed,801871]));w0=rng.normal(0,.01,size=(D,C));W=np.repeat(w0[None,:,:],M,axis=0);W[ALIGNED]=W[ROLE,perm,:]*sgn[:,None]
    schedule={}
    for k,phase in enumerate(('A','B')):
        rr=np.random.default_rng(np.random.SeedSequence([seed,12819,k]));schedule[phase]=np.concatenate([rr.permutation(phase_idx[phase]['fit'])for _ in range(EPOCHS)])
    old,new=order;steps=len(schedule[old])+len(schedule[new]);source_idx=np.empty(steps,np.int32);teacher=np.empty(steps,np.int8);raw=np.empty((steps,M),np.float64);actual=np.empty((steps,M),np.float64);dose=np.empty(steps,np.float64);hashes=np.empty((steps,M),dtype='S64');phase_names=np.empty(steps,dtype='S1');refs=np.full((steps,2,2),-1,np.int32);kinds=np.zeros(steps,np.int8);masks=np.zeros((steps,3),np.int8);angles=np.zeros((steps,4),np.float64);ynorms=np.zeros((steps,M),np.float64);max_score_match=0.;max_W_match=0.;history={};step=0
    endpoints={'initial_W':W.copy()};preds={'initial':predict(X,W)}
    for phase in order:
        for i in schedule[phase]:
            require(rows[int(i)]['split']=='fit','no held source update');key=routes[int(i)];ro,kind,co=history_reference(history,key);kinds[step]=kind
            for n,ref in enumerate((ro,co)):
                if ref is not None:
                    require(ref[0]<step and rows[ref[1]]['split']=='fit','causal earlier FIT witness');refs[step,n]=ref
            xx=X[:,i,:];yy=xx.copy();z=None if ro is None else X[ROLE,ro[1],:];y,mask=local_direction(xx[ROLE],z,slices);masks[step,0]=mask;yy[ROLE]=y
            yy[ARMS.index('role_norm_sham')]=xx[ROLE]*(np.linalg.norm(y)/np.linalg.norm(xx[ROLE]));yy[ARMS.index('role_angle_sham')]=angle_sham(xx[ROLE],y,seed,rows[i]['source_id'],step,'role');yy[ALIGNED]=y[perm]*sgn
            fi=ARMS.index('fixed_role_local');zf=None if ro is None else X[fi,ro[1],:];yy[fi],masks[step,1]=local_direction(xx[fi],zf,slices)
            ci=ARMS.index('context_local');cs=ARMS.index('context_angle_sham');zc=None if co is None else X[ci,co[1],:];yy[ci],masks[step,2]=local_direction(xx[ci],zc,slices);yy[cs]=angle_sham(xx[ci],yy[ci],seed,rows[i]['source_id'],step,'context')
            angles[step]=[geom_angle(xx[ROLE],yy[ROLE]),geom_angle(xx[ROLE],yy[ARMS.index('role_angle_sham')]),geom_angle(xx[ci],yy[ci]),geom_angle(xx[ci],yy[cs])];ynorms[step]=np.linalg.norm(yy,axis=1)
            require(np.max(ynorms[step]-np.linalg.norm(xx,axis=1))<=1e-10,'all local direction norms bounded')
            # Teacher consulted only AFTER source-history route and actual directions frozen.
            label=int(labels[i]);scores=np.einsum('md,mdc->mc',xx,W);max_score_match=max(max_score_match,float(np.max(np.abs(scores[ROLE]-scores[ALIGNED]))));e=-softmax(scores);e[:,label]+=1.
            d=GAIN*yy[:,:,None]*e[:,None,:];norm=np.linalg.norm(d.reshape(M,-1),axis=1);common=min(CAP,float(norm.min()));scale=np.divide(common,norm,out=np.zeros_like(norm),where=norm>1e-14);before=W.copy();W+=d*scale[:,None,None];actual_step=np.linalg.norm((W-before).reshape(M,-1),axis=1)
            require(np.max(np.abs(actual_step-common))<=1e-10 and np.max(actual_step-norm)<=1e-10,'actual matched norm no amplification')
            max_W_match=max(max_W_match,float(np.max(np.abs(W[ROLE,perm,:]*sgn[:,None]-W[ALIGNED]))));source_idx[step]=i;teacher[step]=label;raw[step]=norm;actual[step]=actual_step;dose[step]=common;phase_names[step]=phase.encode();hashes[step]=[fsha(w).encode()for w in W]
            history[key]=(step,int(i));step+=1
        endpoints[f'after_{phase}_W']=W.copy();preds[f'after_{phase}']=predict(X,W)
    require(step==steps and max_score_match<=1e-9 and max_W_match<=1e-9,'complete source schedule and aligned coordinate equivariance')
    r_sham=ARMS.index('role_angle_sham');c_local=ARMS.index('context_local');c_sham=ARMS.index('context_angle_sham');err_angle=float(max(np.max(abs(angles[:,0]-angles[:,1])),np.max(abs(angles[:,2]-angles[:,3]))));err_norm=float(max(np.max(abs(ynorms[:,ROLE]-ynorms[:,r_sham])),np.max(abs(ynorms[:,ROLE]-ynorms[:,ARMS.index('role_norm_sham')])),np.max(abs(ynorms[:,c_local]-ynorms[:,c_sham]))))
    require(err_angle<=1e-10 and err_norm<=1e-10,'actual sham matching')
    result={'scope':'DETACHED synthetic, source-history local readout; no native owner/events/ticks','seed':seed,'family':report['family'],'task':task,'order':order,'readout_params_per_arm':D*C,'arms':ARMS,'updates_per_arm':steps,'bridge_parameters':report['parameter_budget']['actual_bridge_params'],'dose':{'common_sum':float(dose.sum()),'actual_sum':dict(zip(ARMS,actual.sum(axis=0).tolist())),'max_actual_match_error':float(np.max(np.abs(actual-dose[:,None]))),'max_actual_over_raw':float(np.max(actual-raw)),'under_cap_rows':int(np.sum(dose<CAP-1e-12)),'zero_rows':int(np.sum(dose==0))},'geometry_checks':{'actual_role_context_sham_max_angle_error':err_angle,'actual_norm_sham_max_norm_error':err_norm,'aligned_max_train_score_error':max_score_match,'aligned_max_conjugate_W_error':max_W_match,'aligned_exact_predictions_each_endpoint':{k:bool(np.array_equal(p[ROLE],p[ALIGNED]))for k,p in preds.items()}},'history':{'role_ref_cross_phase':int(np.sum(kinds==2)),'role_ref_within_phase':int(np.sum(kinds==1)),'role_no_ref':int(np.sum(kinds==0)),'context_ref':int(np.sum(refs[:,1,0]>=0)),'role_shared_attenuated_rows':int(np.sum(masks[:,0]!=0)),'context_shared_attenuated_rows':int(np.sum(masks[:,2]!=0)),'role_mean_angle':float(angles[:,0].mean()),'context_mean_angle':float(angles[:,2].mean()),'role_block_attenuations':{name:int(np.sum((masks[:,0]>>j)&1))for j,name in enumerate(BLOCKS)},'context_block_attenuations':{name:int(np.sum((masks[:,2]>>j)&1))for j,name in enumerate(BLOCKS)}},'endpoints':{k:endpoint(rows,labels,P,phase_idx)for k,P in preds.items()},'retention':retention(preds[f'after_{old}'],preds[f'after_{new}'],labels,old,new,phase_idx),'held_strict_pairs':{k:held_pairs(rows,labels,P)for k,P in preds.items()},'terminal_W_sha_by_arm':dict(zip(ARMS,[fsha(w)for w in W]))}
    arrays={'source_index':source_idx,'teacher_label':teacher,'raw_proposed_norm':raw,'actual_applied_norm':actual,'common_dose':dose,'phase':phase_names,'W_hash_each_step':hashes,'causal_reference_step_source':refs,'role_ref_kind':kinds,'shared_block_masks':masks,'local_and_sham_angles':angles,'all_update_direction_norms':ynorms,'signed_permutation':perm,'permutation_sign':sgn,**endpoints,**{f'pred_{k}':v.astype(np.int8)for k,v in preds.items()}}
    return result,arrays


def main():
    p=argparse.ArgumentParser();p.add_argument('--r1',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--tasks',nargs='+',choices=TASKS,default=list(TASKS));a=p.parse_args();require(not a.out.exists(),'unique result root');a.out.mkdir(parents=True);index=[]
    for root in a.r1:
        for rec in json.loads((root/'index.json').read_text())['worlds']:
            path=(root/rec['report']).parent;require(sha((path/'report.json').read_bytes())==rec['report_sha'],'R1 report exact pin');report,rows,routes,X,perm,sgn,slices=load_world(path);d=a.out/f"{report['seed']}-{report['family']}";d.mkdir();t0=time.perf_counter();summaries=[]
            for task in a.tasks:
                for order in ORDERS:
                    result,arrays=run_one(report,rows,routes,X,perm,sgn,slices,task,order);stem=f'{task}-{order}';np.savez_compressed(d/f'{stem}.npz',**arrays);result['receipt_file_sha']=sha((d/f'{stem}.npz').read_bytes());(d/f'{stem}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');summaries.append({'path':f'{stem}.json','sha':sha((d/f'{stem}.json').read_bytes())})
            meta={'seed':report['seed'],'family':report['family'],'source_report_sha':rec['report_sha'],'candidate_sha':report['candidate_source_sha'],'world_wall_s':time.perf_counter()-t0,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'results':summaries};(d/'index.json').write_text(json.dumps(meta,indent=2)+'\n');index.append({'path':str(d.relative_to(a.out)/'index.json'),'sha':sha((d/'index.json').read_bytes())});print(meta['seed'],meta['family'],round(meta['world_wall_s'],2),flush=True)
    (a.out/'index.json').write_text(json.dumps({'scope':'DETACHED synthetic','worlds':index},indent=2)+'\n')
if __name__=='__main__':main()
