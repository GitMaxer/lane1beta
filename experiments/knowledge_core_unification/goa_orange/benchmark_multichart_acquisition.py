"""MHEALTH synchronized three accelerometers, two source charts→third target.

No ECG, gyro or magnetometer columns parsed; exact same raw row windows.
Target descriptors physically separate during acquisition/fitting. Source
views of the same actor/window are NOT independent evidence witnesses.
"""
from __future__ import annotations
import argparse,json,zipfile
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
from .predictive_anchor_acquisition import acquire_predictive_indices
from .multichart_acquisition import fit_multichart
from .benchmark_anchor_acquisition import read_rows,read_all
from .benchmark_wisdm_interspace import weights,moments
from .prepare_chain_shards import file_hash

MHEALTH_SHA='16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0'
SEEDS=(12011,12037,12041,12043,12049,12071)
SENSORS=('chest','ankle','wrist')
WINDOW=100


def descriptor(a):
    g=a.mean(0);norm=np.linalg.norm(g);u=g/norm if norm>1e-10 else np.zeros(3);z=a@u;h=a-z[:,None]*u;mag=np.linalg.norm(a,axis=1);m=mag-mag.mean();power=abs(np.fft.rfft(m))**2;total=power.sum()
    centroid=float(power@np.fft.rfftfreq(len(a),d=.02)/total/25)if total>1e-14 else 0.
    auto=float(m[:-10]@m[10:]/(m@m))if m@m>1e-14 else 0.
    return np.r_[np.log1p([norm,np.sqrt(np.mean(np.sum((a-g)**2,axis=1))),np.std(z),np.sqrt(np.mean(np.sum((h-h.mean(0))**2,axis=1))),np.std(mag),np.sqrt(np.mean(np.sum(np.diff(a,axis=0)**2,axis=1)))]),centroid,auto]


def extract(path):
    if file_hash(path)!=MHEALTH_SHA:raise ValueError('pinned MHEALTH archive')
    rows=[];missing=[]
    with zipfile.ZipFile(path)as z:
        for actor in range(1,11):
            with z.open(f'MHEALTHDATASET/mHealth_subject{actor}.log')as f:
                # Explicit columns only: all three accelerometers and label.
                a=np.loadtxt(f,usecols=(0,1,2,5,6,7,14,15,16,23),dtype=np.float64)
            if not np.isfinite(a).all():raise ValueError('nonfinite accelerometer')
            labels=a[:,9].astype(int)
            for activity in range(1,13):
                idx=np.flatnonzero(labels==activity);runs=np.split(idx,np.flatnonzero(np.diff(idx)!=1)+1);starts=[]
                for run in runs:
                    if len(run)>=WINDOW:starts.extend(int(run[i])for i in range(0,len(run)-WINDOW+1,WINDOW))
                if len(starts)<4:missing.append((actor,activity,len(starts)))
                chosen=np.asarray(starts)[np.linspace(0,len(starts)-1,min(4,len(starts)),dtype=int)]if starts else []
                for start in chosen:
                    assert np.all(labels[start:start+WINDOW]==activity)
                    x=a[start:start+WINDOW,:9];desc=np.stack([descriptor(x[:,j:j+3])for j in (0,3,6)])
                    rows.append((actor,activity,int(start),desc))
    return rows,missing


def prepare(path,out,*,seeds=SEEDS,cal_count=2):
    out.mkdir(parents=True,exist_ok=True);start=perf_counter();rows,missing=extract(path);extract_ms=1000*(perf_counter()-start)
    cases=[]
    if cal_count not in (2,3):raise ValueError("explicit independent CAL actor count")
    for seed in seeds:
        rng=np.random.default_rng(seed);u=rng.permutation(np.arange(1,11));aa=rng.permutation(np.arange(1,13));F,C,H=tuple(map(int,u[:5])),tuple(map(int,u[5:5+cal_count])),tuple(map(int,u[5+cal_count:]));known=tuple(map(int,aa[:8]))
        for target in range(3):
            sources=tuple(i for i in range(3)if i!=target);stem=f'{seed}-{SENSORS[target]}';src=out/(stem+'-src.npz');arrays={};target_info={}
            for name,group in (('fit',F),('cal',C),('held',H)):
                rr=[r for r in rows if r[0]in group and (name!='fit'or r[1]in known)]
                arrays.update({name+'_a':np.asarray([r[3][sources[0]]for r in rr]),name+'_b':np.asarray([r[3][sources[1]]for r in rr]),
                    name+'_g':np.asarray([r[0]for r in rr]),name+'_act':np.asarray([r[1]for r in rr]),name+'_id':np.asarray([f'{r[0]}:{r[1]}:{r[2]}'for r in rr])})
                y=np.asarray([r[3][target]for r in rr]);p=out/(stem+'-'+name+'-target.bin');p.write_bytes(y.astype('<f8').tobytes());target_info.update({name+'_path':p.name,name+'_sha':file_hash(p)})
            np.savez(src,**arrays);cases.append(dict(seed=seed,target=SENSORS[target],sources=tuple(SENSORS[i]for i in sources),fit=F,cal=C,held=H,known=known,source_path=src.name,source_sha=file_hash(src),**target_info))
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.mhealth-multichart.v1',archive_sha=MHEALTH_SHA,descriptor_rows=len(rows),missing=missing,extract_ms=extract_ms,cases=cases),sort_keys=True,indent=2))


def evaluate(root,meta):
    t0=perf_counter();src=root/meta['source_path'];assert file_hash(src)==meta['source_sha']
    with np.load(src,allow_pickle=False)as z:s={k:z[k]for k in z.files}
    source_ms=1000*(perf_counter()-t0);A=s['fit_a'];B=s['fit_b'];g=s['fit_g'];Q1=s['held_a'];Q2=s['held_b'];X=np.column_stack((A,B));Q=np.column_stack((Q1,Q2));width=A.shape[1]
    parts=tuple(map(set,(g,s['cal_g'],s['held_g'])));assert all(not a&b for i,a in enumerate(parts)for b in parts[i+1:]);assert len(set(s['fit_id']))==len(A)
    plans=[]
    for budget in (10,20,40,len(A)):
        specs=(('joint_a_opt',X,Q,'a_opt'),('joint_d_opt',X,Q,'d_opt'),('A_a_opt',A,Q1,'a_opt'),('B_a_opt',B,Q2,'a_opt'),('farthest',X,Q,'farthest'),('random',X,Q,'random'))if budget<len(A)else (('full',X,Q,'prefix'),)
        for name,x,q,method in specs:
            for repeat in range(3 if method=='random'else 1):
                plan=acquire_predictive_indices(x,g,q,budget,method=method,seed=meta['seed']+repeat*100003);plans.append((budget,name,repeat,plan))
    selection=sha256(json.dumps([(b,m,r,p.selected)for b,m,r,p in plans],separators=(',',':')).encode()).hexdigest()
    modes=[];digest=sha256(selection.encode())
    for budget,name,repeat,p in plans:
        idx=list(p.selected)
        if name=='full':
            yy,bb,ms=read_all(root/meta['fit_path'],width);Y=yy[idx]
        else:Y,bb,ms=read_rows(root/meta['fit_path'],idx,width)
        family,fit_ms=fit_multichart(A[idx],B[idx],Y,g[idx],rank=2)
        for kind,model in family.items():
            cx=tuple(s['cal_'+('a'if i==0 else 'b')]for i in model.input_charts);hx=tuple(s['held_'+('a'if i==0 else 'b')]for i in model.input_charts)
            cp=model.overlap(*cx);hp=model.overlap(*hx);hd=model.diagnostic(*hx);digest.update(cp.tobytes());digest.update(hp.tobytes());digest.update(hd.tobytes())
            modes.append((budget,name,repeat,p,kind,model,cp,hp,hd,bb,ms,fit_ms))
    commitment=digest.hexdigest()
    CY,cb,cm=read_all(root/meta['cal_path'],width);HY,hb,hm=read_all(root/meta['held_path'],width)
    for k in ('fit','cal','held'):assert file_hash(root/meta[k+'_path'])==meta[k+'_sha']
    _,metric=moments(CY,weights(s['cal_g']));cw=weights(s['cal_g']);rows=[]
    for budget,name,repeat,p,kind,m,cp,hp,hd,bb,ms,fit_ms in modes:
        ct=m.target_overlap(CY);ht=m.target_overlap(HY);ce=np.mean((cp-ct)**2,axis=1);baseline=np.mean(ct**2,axis=1);he=np.mean((hp-ht)**2,axis=1)
        gain=1-float(cw@ce)/max(float(cw@baseline),1e-12);total=float(cw@np.sum(((CY-m.target_mean)/m.target_scale)**2,axis=1));coverage=float(cw@np.sum(ct**2,axis=1))/max(total,1e-12)
        qualified=gain>=.05 and coverage>=.30;worst=max(float(np.mean(ce[s['cal_g']==v]))for v in set(s['cal_g']))
        diag=np.mean(((hd-HY)/metric)**2,axis=1);mean=np.mean(((m.target_mean-HY)/metric)**2,axis=1)
        for scope in ('known','held_activity'):
            known=np.isin(s['held_act'],meta['known']);mask=known if scope=='known'else ~known;w=weights(s['held_g'][mask])
            rows.append(dict(seed=meta['seed'],target=meta['target'],source_order=meta['sources'],budget=budget,acquisition=name,repeat=repeat,model=kind,scope=scope,
                source_candidates=len(A),source_candidate_rows_both=2*len(A),source_candidate_bytes_both=A.nbytes+B.nbytes,source_total_logical_bytes=sum(v.nbytes for v in s.values()),source_file_bytes=src.stat().st_size,source_setup_ms=source_ms,
                planner_source_bytes=p.source_bytes,planner_query_rows=p.query_rows,planner_query_bytes=p.query_bytes,planner_ms=0. if name=='full'else p.planner_ms,
                query_trace_after=p.query_trace_after,condition=p.condition,selected_idx=p.selected,group_counts=p.group_counts,
                fit_target_rows=budget,fit_target_bytes=bb,fit_target_calls=1 if name=='full'else budget,target_read_ms=ms,cal_target_rows=len(CY),cal_target_bytes=cb,cal_read_ms=cm,
                held_target_audit_rows=len(HY),held_target_audit_bytes=hb,held_target_audit_ms=hm,fit_family_ms=fit_ms,map_bytes=m.map_bytes,source_charts=m.input_charts,
                serving_source_width=sum(m.input_widths),rank=m.rank,unknown_target_rank=m.unknown_target_rank,fit_loss=m.fit_loss,fit_fractions=m.fractions,alpha=m.alpha,
                cal_gain=gain,cal_coverage=coverage,qualified=bool(qualified),held_rows=int(mask.sum()),held_projected_rms=float(np.sqrt(w@he[mask])),
                held_diagnostic_rms=float(np.sqrt(w@diag[mask])),mean_diagnostic_rms=float(np.sqrt(w@mean[mask])),held_covered=int(np.sum(he[mask]<=worst))if qualified else 0,execution_permitted=False))
    return dict(seed=meta['seed'],target=meta['target'],selection_commitment=selection,prediction_commitment=commitment,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.archive:prepare(a.archive,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());assert m['archive_sha']==MHEALTH_SHA;cases=[]
    for meta in m['cases']:
        cases.append(evaluate(a.shards,meta));print(f"{meta['seed']} {meta['target']} complete",file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version=m['version'],archive_sha=MHEALTH_SHA,descriptor_rows=m['descriptor_rows'],missing=m['missing'],extract_ms=m['extract_ms'],cases=cases),sort_keys=True,indent=2,allow_nan=False))
