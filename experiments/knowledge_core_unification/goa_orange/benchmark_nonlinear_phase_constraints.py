"""Fresh synchronized source windows, phase conjunction domain refinement."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from . import benchmark_triangle_transport as prep
from .triangle_transport import encode_source,triangular_envelope
from .nonlinear_phase_constraints import PhasePredicate,independent_bounds,refine_phase_constraints,evaluate_point
from ..goa_orange_integration.current_phase_image import PhaseBasis
from .prepare_chain_shards import file_hash

SEEDS={'MHEALTH':(18013,18041,18043,18047,18049,18059),'PAMAP2':(18119,18121,18127,18131,18133,18143)}
DEPTHS=(2,4,6);CAPS=(1,17,65);PLANES=32

def scores(u,q):
    return np.mean(np.cos(2*np.pi*np.remainder(u-q,1.)),axis=-1)

def tasks(maps,fitx,FY,seed):
    rng=np.random.default_rng(seed);d=fitx.shape[1];W=rng.normal(size=(PLANES,d))*.30/np.sqrt(d)
    basis=tuple(PhaseBasis(W@m[0].T,W@m[1])for m in maps)
    actual=tuple(((FY[:,i]-m[2])/m[3])@W.T for i,m in enumerate(maps))
    pred=tuple((fitx@m[0]+m[1])@W.T for m in maps)
    queries=tuple(np.angle(np.mean(np.exp(2j*np.pi*v),axis=0))/(2*np.pi)for v in (*actual,actual[0]-actual[1]))
    a,b,c=(scores(v,q)for v,q in zip((*pred,pred[0]-pred[1]),queries,strict=True))
    def P(i,sense,q):
        data=(a,b,c)[i];thr=float(np.quantile(data,q))
        return PhasePredicate(basis[min(i,1)]if i<2 else basis[0],queries[i],thr,sense,right=basis[1]if i==2 else None)
    arms=(
      ('opposed',((0,1,.6),(1,-1,.4))),
      ('relative_high',((2,1,.5),(0,1,.6))),
      ('relative_low',((2,-1,.4),(1,1,.6))),
      ('both_high',((0,1,.5),(1,1,.5))))
    t=tuple((name,tuple(P(*p)for p in spec),tuple(z[0]for z in spec))for name,spec in arms)
    return t,W,queries

def actual_truth(Y,maps,W,queries,tasks):
    z=tuple(((Y[:,i]-m[2])/m[3])@W.T for i,m in enumerate(maps));v=(*z,z[0]-z[1]);s=tuple(scores(a,b)for a,b in zip(v,queries,strict=True))
    return np.column_stack(tuple(np.logical_and.reduce([p.sense*(s[j]-p.threshold)>=0 for p,j in zip(ps,ids,strict=True)])for _,ps,ids in tasks))

def case(root,meta):
    path=root/meta['source_path'];assert file_hash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    def target(name):
        p=root/meta[name+'_path'];assert file_hash(p)==meta[name+'_sha']
        with np.load(p,allow_pickle=False)as f:assert np.array_equal(f['ids'],s[name+'_id']);return f['y']
    Y=target('fit');g=s['fit_g'];parts=tuple(map(set,(g,s['cal_g'],s['held_g'])));assert all(not a&b for i,a in enumerate(parts)for b in parts[i+1:])
    mu,scale,_,fi,maps,fitms=prep.fit_maps(s['fit_x'],Y,g);p,x=encode_source(s['held_x'],mu,scale);_,cx=encode_source(s['cal_x'],mu,scale);d=x.shape[1];F=d//2
    tick=perf_counter();t,W,queries=tasks(maps,fi,Y,meta['seed']+meta['source']*100003);setupms=1000*(perf_counter()-tick)
    pred=np.asarray([[evaluate_point(v,ps)for _,ps,_ in t]for v in x]);cp=np.asarray([[evaluate_point(v,ps)for _,ps,_ in t]for v in cx]);digest=sha256(pred.tobytes()+cp.tobytes());records=[]
    for dep in DEPTHS:
        out=[]
        for i,v in enumerate(p):
            cell=triangular_envelope(v,(dep,)*F,engine='vectorized');r=[]
            for j,(name,ps,ids) in enumerate(t):
                start=perf_counter();a,b,base=independent_bounds(cell,ps);basems=1000*(perf_counter()-start)
                bs=refine_phase_constraints(cell,ps,caps=CAPS);status='all_satisfy'if base==1 else'none_satisfy'if base==-1 else'unresolved'
                for z in (status,*(b.status for b in bs)):
                    if z=='all_satisfy' and not pred[i,j] or z=='none_satisfy' and pred[i,j]:raise ArithmeticError('false geometric decision vs full mapped point')
                digest.update(repr((name,status,tuple((z.status,z.evaluated_nodes)for z in bs))).encode());r.append((status,basems,bs))
            out.append(r)
        records.append((dep,out))
    commit=digest.hexdigest();CY=target('cal');HY=target('held');truth=actual_truth(HY,maps,W,queries,t);ct=actual_truth(CY,maps,W,queries,t);known=np.isin(s['held_act'],meta['known']);rows=[];modelbytes=sum(m[0].nbytes+m[1].nbytes+m[2].nbytes+m[3].nbytes for m in maps)+mu.nbytes+scale.nbytes
    phasebytes=2*(PLANES*d+PLANES)*8+W.nbytes+sum(q.nbytes for q in queries)+sum(2*PLANES*8 for _,ps,_ in t for _ in ps)
    workbytes=4*2*PLANES*F*3*8
    for dep,out in records:
      for j,(name,ps,ids) in enumerate(t):
       for scope,mask in [('known',known),('held_activity',~known)]:
        for iarm,cap in enumerate((0,*CAPS)):
            if cap==0:
                status=np.asarray([u[j][0]for u in out]);ms=np.asarray([u[j][1]for u in out]);nodes=np.ones(len(out),int);splits=np.zeros(len(out),int);front=np.zeros(len(out),int);fbytes=np.zeros(len(out),int);mixed=np.zeros(len(out),bool)
            else:
                z=[u[j][2][iarm-1]for u in out];status=np.asarray([a.status for a in z]);ms=np.asarray([a.elapsed_ms for a in z]);nodes=np.asarray([a.evaluated_nodes for a in z]);splits=np.asarray([a.split_nodes for a in z]);front=np.asarray([a.peak_frontier for a in z]);fbytes=np.asarray([a.frontier_bytes for a in z]);mixed=np.asarray([a.stopped=='mixed_proven_subdomains'for a in z])
            allp=status=='all_satisfy';none=status=='none_satisfy';strict=allp|none;full=pred[:,j];actual=truth[:,j]
            rows.append(dict(dataset=meta['dataset'],seed=meta['seed'],source=meta['source'],task=name,scope=scope,depth=dep,logical_bits=2*dep*F,cap=cap,rows=int(mask.sum()),all_satisfy=int((mask&allp).sum()),none_satisfy=int((mask&none).sum()),unresolved=int((mask&~strict).sum()),false_full=int((mask&((allp&~full)|(none&full))).sum()),false_actual=int((mask&((allp&~actual)|(none&actual))).sum()),full_vs_actual_disagree=int((mask&(full!=actual)).sum()),full_true=int((mask&full).sum()),actual_true=int((mask&actual).sum()),cal_full_vs_actual_disagree=int(np.sum(cp[:,j]!=ct[:,j])),cal_rows=len(cp),mixed_proven=int((mask&mixed).sum()),mean_nodes=float(np.mean(nodes[mask])),max_nodes=int(np.max(nodes[mask])),total_splits=int(np.sum(splits[mask])),mean_decision_ms=float(np.mean(ms[mask])),max_frontier=int(np.max(front[mask])),max_frontier_bytes=int(np.max(fbytes[mask])),temporary_phase_vertex_bytes=workbytes if cap else 0,model_bytes=modelbytes,phase_map_and_query_bytes=phasebytes,source_fit_bytes=s['fit_x'].nbytes,source_query_bytes=s['held_x'].nbytes,fit_target_bytes=Y.nbytes,cal_target_bytes=CY.nbytes,held_audit_bytes=HY.nbytes,fit_ms=fitms,phase_setup_ms=setupms,execution_permitted=False))
    return dict(dataset=meta['dataset'],seed=meta['seed'],source=meta['source'],prediction_commitment=commit,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--pamap-descriptors',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.mhealth and a.pamap_descriptors:prep.SEEDS=SEEDS;prep.prepare(a.mhealth,a.pamap_descriptors,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());cases=[]
    for c in m['cases']:
        # Prespecified source rotation across six seeds; all 3 roles represented twice per dataset.
        if c['source']!=SEEDS[c['dataset']].index(c['seed'])%3:continue
        cases.append(case(a.shards,c));print(c['dataset'],c['seed'],c['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version='goa.nonlinear-phase-constraints.v1',manifest=m,cases=cases),sort_keys=True,allow_nan=False))
