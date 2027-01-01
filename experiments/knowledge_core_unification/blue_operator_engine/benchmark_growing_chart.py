"""Append-only observed-operator growth, independent hidden synthetic laws."""
from __future__ import annotations
import argparse,json,lzma
from hashlib import sha256
from pathlib import Path
import numpy as np
from .adaptive_chart_blocks import acquire_variable_chart
from .growing_chart import GrowingChart,acquire_growth,compile_grown_path
from .local_unitary import LocalUnitary,role_groups,_procrustes,givens
from .benchmark_local_unitary import random_unitary,addnoise
from .benchmark_phasors import median_us,cleanup
from .learn_phase import relative_error,row_keys
from .phasors import pack_complex,unpack_real

SEEDS=(13791,13799,13807,13829);N=32;FIT=128;CAL=96;HELD=128
OLD_NAMES=('A','B','C','D');OLD_PATHS=(('A','B'),('B','A'),('D','A','C'),('B','D','C','A'))


def groups_from_pairsets(sets):
    seen={i for g in sets for i in g};parts=[tuple(z for i in g for z in (2*i,2*i+1))for g in sets]
    parts.extend((2*i,2*i+1)for i in range(16)if i not in seen)
    return tuple(sorted(tuple(sorted(g))for g in parts))

G0=groups_from_pairsets(())
G1=groups_from_pairsets(((0,5),(2,3,7),(10,11,12,13)))
G2=groups_from_pairsets(((0,1,5,6),(2,3,4,7),(10,11,12,13)))


def unitary_law(rng,q,groups):return q@LocalUnitary(groups,tuple(random_unitary(rng,len(g))for g in groups)).as_dense()@q.conj().T


def pair_rows(rng,w,noise):
    x=rng.normal(size=(FIT,N))+1j*rng.normal(size=(FIT,N));c=rng.normal(size=(CAL,N))+1j*rng.normal(size=(CAL,N))
    return (x,addnoise(rng,x@w,noise)),(c,addnoise(rng,c@w,noise))


def hold(rng):return rng.normal(size=(HELD,N))+1j*rng.normal(size=(HELD,N))

def sha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def obs_receipt(f,c):return {'fit':[sha(x)for x in f],'cal':[sha(x)for x in c]}

def apply_dense(bank,x,path):
    for k in path:x=x@bank[k]
    return x


def metrics(predict,truth,h,paths):
    if predict is None:return {'status':'abstain','rows':len(h)*len(paths)}
    p=[predict(h,path)for path in paths];y=[apply_dense(truth,h,path)for path in paths]
    return {'status':'qualified','rows':len(h)*len(paths),'error':float(np.mean([relative_error(a,b)for a,b in zip(y,p)])),
            'cleanup':sum(cleanup(a,b)for a,b in zip(p,y)),'gram_max':max(relative_error(h@h.conj().T,a@a.conj().T)for a in p),
            'order':int(np.sum(np.linalg.norm(p[0]-y[0],axis=1)<np.linalg.norm(p[0]-y[1],axis=1)))+int(np.sum(np.linalg.norm(p[1]-y[1],axis=1)<np.linalg.norm(p[1]-y[0],axis=1)))}


def preservation(before,after,h,paths):
    return {'basis_same_instance':before.basis is after.basis,'basis_exact':bool(np.array_equal(before.basis,after.basis)),
      'operator_instances_exact':all(a is b for a,b in zip(before.local,after.local)),
      'dense_equivalents_exact':sum(np.array_equal(before.dense_equivalent(k),after.dense_equivalent(k))for k in before.names),
      'lift_exact':sum(np.array_equal(before.local[before.names.index(k)].as_dense(),after.lift(k).as_dense())for k in before.names),
      'protected_operators':len(before.names),
      'raw_held_paths_bitwise':sum(int(np.sum(np.all(before.apply_path(h,p)==after.apply_path(h,p),axis=1)))for p in paths),
      'raw_held_total':len(h)*len(paths),
      'protected_chart_frames_exact':int(np.sum(np.all(before.root.to_chart(h)==after.root.to_chart(h),axis=1)))}


def projector_overlap(m,q,groups):
    from scipy.optimize import linear_sum_assignment
    v=m.basis.conj().T@q;z=np.array([[float(np.sum(abs(v[np.ix_(g,h)])**2))for h in groups]for g in m.groups]);i,j=linear_sum_assignment(z,maximize=True);return float(z[i,j].sum()/N)


def record_refit(a,before,h,prior_paths,newpaths,truth,byte_budget):
    r={'status':a.status,'diagnostics':a.diagnostics}
    if a.model is not None:
        m=a.model;r.update(protected_prediction_displacement=float(np.mean([relative_error(before.apply_path(h,p),m.apply_path(h,p))for p in prior_paths])),
                            protected_paths_bitwise=sum(int(np.sum(np.all(before.apply_path(h,p)==m.apply_path(h,p),axis=1)))for p in prior_paths),
                            prior_metrics=metrics(m.apply_path,truth,h,prior_paths),new_metrics=metrics(m.apply_path,truth,h,newpaths),
                            bank_bytes=m.parameter_nbytes,budget=byte_budget)
    return r


def run(seed,noise):
    rng=np.random.default_rng(seed+int(100000*noise));q=random_unitary(rng,N);truth={k:unitary_law(rng,q,G0)for k in OLD_NAMES};f={};c={};record={'seed':seed,'noise':noise,'source_receipts':{},'stages':[]}
    for k,w in truth.items():f[k],c[k]=pair_rows(rng,w,noise);record['source_receipts'][k]=obs_receipt(f[k],c[k])
    a=acquire_variable_chart(f,c,seed=seed,operator_budget=192,bank_byte_budget=40000);record['initial']={'status':a.status,'diagnostics':a.diagnostics}
    if a.model is None:return record
    keys={v for x,_ in list(f.values())+list(c.values())for v in row_keys(x)}
    assert len(keys)==len(f)*(FIT+CAL)
    chart=GrowingChart.from_chart(a.model,keys);h=hold(rng);assert not(set(row_keys(h))&keys)
    record['held_sha256']=sha(h);record['initial']['old_metrics']=metrics(chart.apply_path,truth,h,OLD_PATHS)
    prior_paths=OLD_PATHS;initial_numeric=chart.parameter_nbytes;cumulative_dense={};refit_hist={'full_refit_matched':a.model,'full_refit_relaxed':a.model}
    for name,g in (('E',G1),('F',G2)):
        w=unitary_law(rng,q,g);truth[name]=w;f[name],c[name]=pair_rows(rng,w,noise);record['source_receipts'][name]=obs_receipt(f[name],c[name]);record['source_receipts'][name]['truth_sha256']=sha(w)
        assert not(set(row_keys(h)) & set(row_keys(f[name][0]))|set(row_keys(h))&set(row_keys(c[name][0])))
        previous=chart;limit=40000;acq=acquire_growth(chart,name,f[name],c[name],operator_budget=256,bank_byte_budget=limit,max_block=8)
        # Fixed typed/local partition control: same observed pairs, no merges.
        q0=chart.basis;xx,yy=f[name][0]@q0,f[name][1]@q0;cxx,cyy=c[name][0]@q0,c[name][1]@q0
        fixed=LocalUnitary(chart.groups,tuple(_procrustes(xx[:,g],yy[:,g])[0]for g in chart.groups));dense=_procrustes(*f[name])[0]
        def fixed_predict(x,path):
            z=previous.root.to_chart(x)
            for k in path:z=(fixed if k==name else previous.local[previous.names.index(k)]).apply(z)
            return previous.root.from_chart(z)
        # Dense new op preserves old maps exactly. Evaluate all in original
        # chart basis to avoid unfair repeated raw transforms for old ops.
        dw=q0.conj().T@dense@q0
        def dense_predict(x,path):
            z=previous.root.to_chart(x)
            for k in path:z=z@dw if k==name else previous.local[previous.names.index(k)].apply(z)
            return previous.root.from_chart(z)
        newpaths=((name,'A'),('A',name),(name,previous.names[-1],'C'),('B',name,'A',previous.names[-1]))
        # Cumulative dense append baseline retains its own previously learned
        # dense operators, not the growth arm's more accurate sparse E.
        def cumulative_predict(x,path,bank):
            z=previous.root.to_chart(x)
            for k in path:z=z@bank[k] if k in bank else previous.root.local[previous.root.names.index(k)].apply(z)
            return previous.root.from_chart(z)
        earlier=dict(cumulative_dense);cumulative_dense[name]=dw
        cumulative_old_exact=sum(int(np.sum(np.all(cumulative_predict(h,p,earlier)==cumulative_predict(h,p,cumulative_dense),axis=1)))for p in prior_paths)
        s={'operator':name,'truth_sizes':sorted(map(len,g)),'growth_status':acq.status,'growth_diagnostics':acq.diagnostics,
           'fixed_prior':{'cal_error':relative_error(cyy,fixed.apply(cxx)),'path':metrics(fixed_predict,truth,h,newpaths),'bank_bytes':previous.parameter_nbytes+fixed.parameter_nbytes},
           'dense_append':{'cal_error':relative_error(c[name][1],c[name][0]@dense),'path':metrics(dense_predict,truth,h,newpaths),'bank_bytes':previous.parameter_nbytes+dense.nbytes},
           'cumulative_dense_append':{'new_path':metrics(lambda z,p:cumulative_predict(z,p,cumulative_dense),truth,h,newpaths),'prior_path':metrics(lambda z,p:cumulative_predict(z,p,cumulative_dense),truth,h,prior_paths),'bank_bytes':initial_numeric+sum(w.nbytes for w in cumulative_dense.values()),'prior_paths_exact':cumulative_old_exact,'prior_paths_total':len(h)*len(prior_paths)}}
        # Compare full-refit with same absolute bank cap, and separately with
        # relaxed cap to eliminate forced-budget unfairness. No held selection.
        for label,cap in (('full_refit_matched',limit),('full_refit_relaxed',100000)):
            r=acquire_variable_chart(f,c,seed=seed,operator_budget=256,bank_byte_budget=cap,max_block=8)
            s[label]=record_refit(r,previous,h,prior_paths,newpaths,truth,cap)
            own_prior=refit_hist[label]
            if r.model is not None and own_prior is not None:
                s[label]['own_prior_displacement']=float(np.mean([relative_error(own_prior.apply_path(h,p),r.model.apply_path(h,p))for p in prior_paths]))
                s[label]['own_prior_bitwise']=sum(int(np.sum(np.all(own_prior.apply_path(h,p)==r.model.apply_path(h,p),axis=1)))for p in prior_paths)
                s[label]['own_prior_truth_before']=metrics(own_prior.apply_path,truth,h,prior_paths)
            refit_hist[label]=r.model
        if acq.accepted:
            chart=acq.chart;s['preservation']=preservation(previous,chart,h,prior_paths)
            s['projector_overlap']=projector_overlap(chart,q,g);s['exact_size_layout']=sorted(map(len,chart.groups))==sorted(map(len,g))
            s['growth_metrics']=metrics(chart.apply_path,truth,h,newpaths);s['all_prior_metrics']=metrics(chart.apply_path,truth,h,prior_paths)
            s['source_disjoint_count']=len(chart.source_keys);s['provenance_digest_bytes']=chart.provenance_digest_bytes
            p=newpaths[-1];out=chart.apply_path(h,p);co=compile_grown_path(chart,p);s['inverse_error']=relative_error(h,chart.apply_path(out,p,inverse=True));s['fused_error']=relative_error(out,co.apply(h));s['fused_inverse_error']=relative_error(h,co.apply(out,inverse=True));s['real64_error']=relative_error(out,unpack_real(chart.apply_real(pack_complex(h),p)))
            s['products']=chart.products(p);s['dense_products']=len(p)*N*N;s['compiled_cache_bytes']=co.additional_bytes
            if noise==.25:
                s['latency']={'growth_path_batch128_us':median_us(lambda:chart.apply_path(h,p),15),'dense_append_batch128_us':median_us(lambda:dense_predict(h,p),15),'fixed_prior_batch128_us':median_us(lambda:fixed_predict(h,p),15),'fused_batch128_us':median_us(lambda:co.apply(h),15),'fuse_us':median_us(lambda:compile_grown_path(chart,p),15)}
            prior_paths=prior_paths+newpaths
        else:
            s['preservation']=preservation(previous,acq.chart,h,prior_paths)
            s['growth_metrics']={'status':'abstain','rows':len(h)*len(newpaths)}
        record['stages'].append(s)
        if not acq.accepted:break
    if len(record['stages'])==2 and all(s['growth_status']=='qualified'for s in record['stages']):
        # Adversarial proposals must return identical original object, no
        # prior maps or evidence mutated. Sources all fresh and disjoint.
        previous=chart;wrong=[]
        # FIT-only apparent bridge between two previously independent pairs;
        # all remaining coordinates identical across FIT and CAL laws.
        specific=np.eye(N,dtype=complex);specific[np.ix_((16,18),(16,18))]=givens(.65,.3)
        specific[np.ix_((17,19),(17,19))]=givens(.65,-.7)
        false_bridge=q@specific@q.conj().T
        for tag,w,cal_law,cap in (
            ('unrelated_dense',random_unitary(rng,N),None,40000),
            ('contradictory_cal',unitary_law(rng,q,G2),np.eye(N,dtype=complex),40000),
            ('fit_only_bridge',false_bridge,np.eye(N,dtype=complex),40000),
            ('insufficient_budget',unitary_law(rng,q,G2),None,chart.parameter_nbytes+32),
        ):
            ff,cc=pair_rows(rng,w,noise)
            if cal_law is not None:cc=(cc[0],addnoise(rng,cc[0]@cal_law,noise))
            r=acquire_growth(chart,'X',ff,cc,operator_budget=256,bank_byte_budget=cap)
            wrong.append({'case':tag,'status':r.status,'same_instance':r.chart is previous,'preservation':preservation(previous,r.chart,h,prior_paths),'diagnostics':r.diagnostics,'receipt':obs_receipt(ff,cc)})
        record['adversarial']=wrong
    return record


def root_evidence_panel(seed,noise=.25):
    """Paired nested FIT counts, fixed CAL and *same* later observations.
    Separate fresh-seed diagnostic of irreversible initial overmerging.
    """
    rng=np.random.default_rng(seed);q=random_unitary(rng,N);truth={k:unitary_law(rng,q,G0)for k in OLD_NAMES};f={};c={}
    for k,w in truth.items():
        x=rng.normal(size=(512,N))+1j*rng.normal(size=(512,N));cx=rng.normal(size=(128,N))+1j*rng.normal(size=(128,N))
        f[k]=(x,addnoise(rng,x@w,noise));c[k]=(cx,addnoise(rng,cx@w,noise))
    new={}
    for name,g in (('E',G1),('F',G2)):
        truth[name]=unitary_law(rng,q,g);new[name]=pair_rows(rng,truth[name],noise)
    h=hold(rng);out={'seed':seed,'noise':noise,'source_receipts':{k:obs_receipt(f[k],c[k])for k in f},'new_receipts':{k:obs_receipt(*p)for k,p in new.items()},'held_sha256':sha(h),'conditions':[]}
    for count in (128,256,512):
        ff={k:(x[:count],y[:count])for k,(x,y)in f.items()};a=acquire_variable_chart(ff,c,seed=seed,operator_budget=192,bank_byte_budget=40000)
        r={'root_fit':count,'root_cal':128,'root_status':a.status,'root_sizes':a.diagnostics.get('block_sizes'),'stages':[]};out['conditions'].append(r)
        if a.model is None:continue
        key={v for x,_ in list(ff.values())+list(c.values())for v in row_keys(x)}
        chart=GrowingChart.from_chart(a.model,key);prior=OLD_PATHS
        for name,g in (('E',G1),('F',G2)):
            b=acquire_growth(chart,name,*new[name],operator_budget=256,bank_byte_budget=40000,max_block=8)
            s={'operator':name,'status':b.status,'preservation':preservation(chart,b.chart,h,prior),'diagnostics':b.diagnostics};r['stages'].append(s)
            if not b.accepted:break
            chart=b.chart;s['exact_sizes']=sorted(map(len,chart.groups))==sorted(map(len,g));p=((name,'A'),('A',name),(name,chart.names[-2],'B'))
            s['new_metrics']=metrics(chart.apply_path,truth,h,p);prior=prior+p
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));p.add_argument('--noise',type=float,nargs='+',default=[0.,.10,.25]);p.add_argument('--output',type=Path,required=True);p.add_argument('--root-panel',action='store_true');a=p.parse_args();rows=[]
    if a.root_panel:
        for seed in a.seeds:
            r=root_evidence_panel(seed);rows.append(r);raw=(json.dumps({'scope':'paired nested root FIT; same independent CAL, later pairs and HELD','records':rows},allow_nan=False,separators=(',',':'))+'\n').encode();a.output.write_bytes(lzma.compress(raw));print(seed,[(c['root_fit'],c['root_status'],[s['status']for s in c['stages']])for c in r['conditions']],flush=True)
        return
    for seed in a.seeds:
        for noise in a.noise:
            r=run(seed,noise);rows.append(r);raw=(json.dumps({'scope':'synthetic hidden unitary law, append-only fixed chart, no native ticks','records':rows},allow_nan=False,separators=(',',':'))+'\n').encode();a.output.write_bytes(lzma.compress(raw)if a.output.suffix=='.xz'else raw)
            print(seed,noise,r['initial']['status'],[(s['operator'],s['growth_status'])for s in r['stages']],flush=True)
if __name__=='__main__':main()
