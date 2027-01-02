"""Actor-disjoint source-only phase precision; HELD target observed only for quality audit."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_external_role_geometry import COHORT_SHA,eligible_groups,ROLES
from .external_role_geometry import PAMAP2_SHA,read_cohorts
from .benchmark_cross_view_residual_metric import source_poison
from .cross_view_residual_metric import source_scale,triplets,deltas
from .predictive_geometry_uncertainty import group_weights
from .adaptive_fpe_spectral import bank,BANDWIDTHS,finite_distance
from .anisotropic_phase_precision import (TAU,MAX_BITS,MODES,codes,read_bounds,exact,static_read,progressive_read,rank,pack,unpack,allocation_costs,fit_allocations)

PANELS=tuple(zip((320901,320907,320913,320921,320927,320933),(2,4,6,13,16,24)))
DIMS=(64,256);BUDGETS=(2,3,4)
CONTROLS=('uniform','frequency','random','fit_width')

def teacher(a,b):
    d1=np.sum(a*a,axis=1);d2=np.sum(b*b,axis=1)
    return np.where(d2>d1,1,-1),abs(d1-d2)>.05*(d1+d2)

def weighted_average(v,g,mask=None):
    if mask is not None:v=v[mask];g=g[mask]
    return float(group_weights(g)@v)if len(v)else None

def measure(pred,oracle,teach,valid,g,omit_mask):
    p=np.asarray(pred);o=np.asarray(oracle);t=np.asarray(teach);v=np.asarray(valid);dec=p!=0
    if np.any(dec&(p!=o)):raise AssertionError('false strict finite kernel rank')
    def s(mask):
        z=mask&v;sel=z&dec
        return dict(n=int(z.sum()),decided=int(sel.sum()),correct=int(np.sum(sel&(p==t))),
          coverage=weighted_average(dec.astype(float),g,z),accuracy_decided=weighted_average((p==t).astype(float),g,sel),
          exact_accuracy_same=weighted_average((o==t).astype(float),g,sel),exact_accuracy_all=weighted_average((o==t).astype(float),g,z),
          correct_fraction=weighted_average((dec&(p==t)).astype(float),g,z))
    r=s(np.ones(len(g),bool));r['known']=s(~omit_mask);r['omitted']=s(omit_mask)
    r['per_actor']={str(int(a)):s(g==a)for a in np.unique(g)}
    # Strict certification is independently measurable without actual source teacher.
    r['all_kernel']=dict(n=len(g),decided=int(dec.sum()),coverage=weighted_average(dec.astype(float),g),
      per_actor={str(int(a)):float(np.mean(dec[g==a]))for a in np.unique(g)})
    return r

def phase_rows(view,T,sc,role,omega):
    x=view.values[:,role]/sc[role]
    p=(x@omega.T)/TAU;a,b,c=T.T
    return p[a],p[b],p[c]

def exact_rows(q,a,b):
    ra,rb=exact(q,a),exact(q,b)
    return ra,rb,np.sign(ra-rb).astype(np.int8)

def fit_role(fit,cal,Tf,Tc,gf,gc,sc,role,seed,m,fa,fb,ca,cb):
    ts,vs=teacher(fa[:,1-role],fb[:,1-role]);tc,vc=teacher(ca[:,1-role],cb[:,1-role])
    omega=bank('random',m,seed);choices=[]
    for h in BANDWIDTHS:
        om=omega/h;q,a,b=phase_rows(cal,Tc,sc,role,om);ra,rb,p=exact_rows(q,a,b)
        acc=weighted_average((p==tc).astype(float),gc,vc);choices.append((float(acc),h))
    acc,h=max(choices,key=lambda x:(x[0],-x[1]));om=omega/h
    fq,fx,fy=phase_rows(fit,Tf,sc,role,om);fr,fs,p=exact_rows(fq,fx,fy)
    norm=max(float(group_weights(gf)@(2-fr-fs)),1e-10)
    plain,mar=allocation_costs(fq[vs],fx[vs],fy[vs],gf[vs],ts[vs])
    modes={b:fit_allocations(om,plain,mar,b,seed+7919)for b in BUDGETS}
    rec=dict(h=h,h_choices=choices,norm=norm,bank_seed=seed,bank_bytes=om.nbytes,scale_bytes=sc[role].nbytes,book_bits=3*m,book_array_bytes=next(iter(modes[3].values())).nbytes,fit_teacher_count=int(vs.sum()),
      allocations={str(b):{k:v.tolist()for k,v in modes[b].items()}for b in BUDGETS})
    return dict(omega=om,norm=norm,alloc=modes,records=rec)

def high_precision_spot(q,c,k,lo,hi):
    """Independent 70-digit cosine extremum spot, not formal interval libm proof."""
    import mpmath as mp
    count=0
    with mp.workdps(70):
        for j in range(len(q)):
            a=mp.mpf(float(q[j]));a=a-mp.floor(a)
            L=1<<int(k[j]);center=(mp.mpf(int(c[j]))+mp.mpf('.5'))/L;r=mp.mpf('.5')/L
            d=a-center+mp.mpf('.5');d=abs(d-mp.floor(d)-mp.mpf('.5'))
            l=mp.cos(2*mp.pi*min(mp.mpf('.5'),d+r));h=mp.cos(2*mp.pi*max(mp.mpf(0),d-r))
            if mp.mpf(float(lo[j]))>l or mp.mpf(float(hi[j]))<h:raise AssertionError('independent high precision arc extremum not contained')
            count+=1
    return count

def evaluate_role(q,a,b,alloc,mean_bits,oracle_a,oracle_b,high_precision=False):
    all_modes={};m=q.shape[1];total=mean_bits*m
    for name in MODES:
        start=time.perf_counter()
        if name=='query_greedy':
            al,ah,ac,ak=progressive_read(q,a,total);bl,bh,bc,bk=progressive_read(q,b,total)
        else:
            k=alloc[name];al,ah,ac=static_read(q,a,k);bl,bh,bc=static_read(q,b,k);ak=bk=k
        ms=(time.perf_counter()-start)*1e3
        error=max(float(np.max(al-oracle_a)),float(np.max(oracle_a-ah)),float(np.max(bl-oracle_b)),float(np.max(oracle_b-bh)))
        if error>0:raise AssertionError('exact finite phase score escaped guard')
        # Literal reference packing per first candidate, used also for progressive
        # final code diagnostic (not a query protocol wire).
        book=ak[0]if ak.ndim==2 else ak
        raw=pack(ac[0],book)
        if not np.array_equal(unpack(raw,book),ac[0]):raise AssertionError('bit payload roundtrip')
        p=rank(al,ah,bl,bh);oracle=np.sign(oracle_a-oracle_b).astype(np.int8)
        if np.any((p!=0)&(p!=oracle)):raise AssertionError('false strict role ranking')
        high=0
        if high_precision:
            k2=bk[0]if bk.ndim==2 else bk
            for cc,kk in ((ac[0],book),(bc[0],k2)):
                l,h=read_bounds(q[:1],cc[None,:],kk);high+=high_precision_spot(q[0],cc,kk,l[0],h[0])
        all_modes[name]=dict(al=al,ah=ah,bl=bl,bh=bh,pred=p,record=dict(score_intervals=2*len(q),false_containment=0,false_rank=0,
          mean_width=float(np.mean(ah-al+bh-bl)/2),max_escape=error,compute_ms=ms,high_precision_planes=high,
          bits_per_candidate=total,logical_bytes=len(raw),code_matrix_bytes=ac.nbytes,allocation_matrix_bytes=ak.nbytes,
          progressive_extra_requests=total-m if name=='query_greedy'else 0))
    return all_modes

def evaluate(view,T,g,sc,models,omit,target_future=None,spot=False):
    a,b=deltas(view,T,sc);qix,ix,jx=T.T;om=view.activities[qix]==omit
    if target_future is not None:
        y=np.asarray(target_future,float);tt,tv=teacher(y[ix]-y[qix],y[jx]-y[qix])
    out={}
    for dim,roles in models.items():
        rr=[];role_truth=[];role_exact=[];norms=[]
        for role,model in enumerate(roles):
            q,x,y=phase_rows(view,T,sc,role,model['omega']);ra,rb,p=exact_rows(q,x,y)
            # Raw finite bank kernel parity, same observed real coordinates.
            ea=finite_distance(a[:,role],model['omega']);eb=finite_distance(b[:,role],model['omega'])
            parity=float(max(np.max(abs((2-2*ra)-ea)),np.max(abs((2-2*rb)-eb))))
            if parity>1e-10:raise AssertionError('stored explicit phase finite kernel mismatch')
            ts,vs=teacher(a[:,1-role],b[:,1-role]);role_truth.append((ts,vs));role_exact.append((ra,rb,p));norms.append(model['norm'])
            rr.append(dict(per_budget={k:evaluate_role(q,x,y,model['alloc'][k],k,ra,rb,spot and k==3)for k in BUDGETS},parity=parity))
        r={}
        for k in BUDGETS:
            er=(role_exact[0][0]/norms[0]+role_exact[1][0]/norms[1]);es=(role_exact[0][1]/norms[0]+role_exact[1][1]/norms[1]);eo=np.sign(er-es).astype(np.int8)
            modes={}
            for name in MODES:
                z=[rr[j]['per_budget'][k][name]for j in (0,1)]
                src=[measure(z[j]['pred'],role_exact[j][2],*role_truth[j],g,om)for j in (0,1)]
                # Positive scaling and outward pad guard combined sum.
                lo1=sum(z[j]['al']/norms[j]for j in (0,1))-1e-10;hi1=sum(z[j]['ah']/norms[j]for j in (0,1))+1e-10
                lo2=sum(z[j]['bl']/norms[j]for j in (0,1))-1e-10;hi2=sum(z[j]['bh']/norms[j]for j in (0,1))+1e-10
                if np.any((lo1>er)|(hi1<er)|(lo2>es)|(hi2<es)):raise AssertionError('combined phase oracle escaped')
                pred=rank(lo1,hi1,lo2,hi2)
                if np.any((pred!=0)&(pred!=eo)):raise AssertionError('false strict combined kernel rank')
                modes[name]=dict(source=src,combined_kernel=measure(pred,eo,eo,np.ones(len(g),bool),g,om),
                   target=measure(pred,eo,tt,tv,g,om)if target_future is not None else None,
                   roles=[z0['record']for z0 in z])
            r[str(k)]=modes
        out[dim]=dict(budgets=r,oracle_role_distance_parity=[v['parity']for v in rr])
    return out

def fit_context(fit,cal,seed,model_seed):
    sc=source_scale(fit);Tf,gf=triplets(fit,96,seed+7);Tc,gc=triplets(cal,96,seed+17)
    fa,fb=deltas(fit,Tf,sc);ca,cb=deltas(cal,Tc,sc)
    models={str(d):[fit_role(fit,cal,Tf,Tc,gf,gc,sc,role,model_seed+role*7919,d//2,fa,fb,ca,cb)for role in (0,1)]for d in DIMS}
    return sc,models,Tc,gc

def aggregate(contexts,split,dim,b,mode):
    row=[c[split][str(dim)]['budgets'][str(b)][mode]for c in contexts]
    s=[v for x in row for v in x['source']]
    avg=lambda z:float(np.mean([x for x in z if x is not None]))if any(x is not None for x in z)else None
    actors=sorted(set(a for x in s for a in x['all_kernel']['per_actor']))
    r=dict(role_coverage=avg([v['all_kernel']['coverage']for v in s]),role_teacher_coverage=avg([v['coverage']for v in s]),
       role_teacher_accuracy_decided=avg([v['accuracy_decided']for v in s]),role_actor={a:avg([x['all_kernel']['per_actor'].get(a)for x in s])for a in actors},
       combined_coverage=avg([x['combined_kernel']['coverage']for x in row]),combined_decided=sum(x['combined_kernel']['decided']for x in row),
       interval_count=sum(z['score_intervals']for x in row for z in x['roles']),high_precision_planes=sum(z['high_precision_planes']for x in row for z in x['roles']),
       mean_width=avg([z['mean_width']for x in row for z in x['roles']]),compute_ms=sum(z['compute_ms']for x in row for z in x['roles']))
    if split=='held':
        tt=[x['target']for x in row]
        r['target']={k:avg([x[k]for x in tt])for k in ('coverage','accuracy_decided','exact_accuracy_same','exact_accuracy_all','correct_fraction')}
        r['target'].update(teacher_count=sum(x['n']for x in tt),decided=sum(x['decided']for x in tt),
          omitted_teacher_count=sum(x['omitted']['n']for x in tt),omitted_decided=sum(x['omitted']['decided']for x in tt))
    return r

def panel(p,eligible,seed,omit):
    start=time.perf_counter();sel=np.random.default_rng(seed).permutation(eligible)
    fm=np.isin(p.actor,sel[:3])&(p.activity!=omit);cm=np.isin(p.actor,sel[3:5])&(p.activity!=omit);hm=np.isin(p.actor,sel[5:])
    def source(mask,target):return source_poison(p.current[mask],p.actor[mask],p.activity[mask],p.start[mask],target)
    ctx=[];fit_objs=[]
    for target in range(3):
        fv=source(fm,target);cv=source(cm,target);hv=source(hm,target)
        t=time.perf_counter();sc,models,Tc,gc=fit_context(fv,cv,seed,seed+target*10007);fit_ms=(time.perf_counter()-t)*1e3
        cal=evaluate(cv,Tc,gc,sc,models,omit)
        ctx.append(dict(target=ROLES[target],fit_digest=fv.digest,cal_digest=cv.digest,held_digest=hv.digest,source_scales=sc.tolist(),fit_ms=fit_ms,
          fit_records={k:[x['records']for x in v]for k,v in models.items()},cal=cal,fit_cal_poison_rows=len(fv.actors)+len(cv.actors),held_poison_rows=len(hv.actors)))
        fit_objs.append((hv,sc,models))
    # Freeze CAL control before reading any target future.
    frozen={str(d):{str(b):max(CONTROLS,key=lambda n:aggregate(ctx,'cal',d,b,n)['role_coverage'])for b in BUDGETS}for d in DIMS}
    for target,(hv,sc,models)in enumerate(fit_objs):
        Th,gh=triplets(hv,128,seed+27)
        ctx[target]['held']=evaluate(hv,Th,gh,sc,models,omit,p.future[hm,target],spot=True)
        ctx[target]['held_triples']=Th.tolist()
    if any(v['held_triples']!=ctx[0]['held_triples']for v in ctx[1:]):raise AssertionError('same held relation inventory')
    summary={};gates={}
    for d in DIMS:
        summary[str(d)]={};gates[str(d)]={}
        for b in BUDGETS:
            r={n:{sp:aggregate(ctx,sp,d,b,n)for sp in ('cal','held')}for n in MODES};summary[str(d)][str(b)]=r
            ctrl=frozen[str(d)][str(b)];gg={}
            for sp,need in [('cal',2),('held',2)]:
                l=r['learned_margin'][sp];c=r[ctrl][sp]
                gain=l['role_coverage']-c['role_coverage'];actors=sum(l['role_actor'][k]>c['role_actor'][k]+1e-12 for k in c['role_actor'])
                gg[sp]=dict(gain=gain,actors_improved=actors,pass_gate=bool(gain>=.03 and actors>=need))
            gates[str(d)][str(b)]=dict(control=ctrl,**gg,joint=gg['cal']['pass_gate']and gg['held']['pass_gate'])
    return dict(seed=seed,omit=omit,fit=sel[:3].tolist(),cal=sel[3:5].tolist(),held=sel[5:].tolist(),contexts=ctx,summary=summary,gates=gates,wall_seconds=time.perf_counter()-start)

def main():
    a=argparse.ArgumentParser();a.add_argument('--cohort',required=True);a.add_argument('--out',required=True);a.add_argument('--panel',type=int);a.add_argument('--resume',action='store_true');args=a.parse_args()
    p=read_cohorts(args.cohort,COHORT_SHA)['pamap2'];eligible,_=eligible_groups(p)
    rows=[]
    if args.resume:
        prior=json.loads(Path(args.out).read_text());rows=prior['panels']
        if prior['cohort']!=COHORT_SHA or [(x['seed'],x['omit'])for x in rows]!=list(PANELS[:len(rows)]):raise ValueError('resume inventory')
    for j,(seed,omit)in enumerate(PANELS):
        if j<len(rows)or(args.panel is not None and j!=args.panel):continue
        r=panel(p,eligible,seed,omit);rows.append(r)
        tmp=Path(args.out+'.tmp');tmp.write_text(json.dumps(dict(source=PAMAP2_SHA,cohort=COHORT_SHA,panels=rows),separators=(',',':'),allow_nan=False));tmp.replace(args.out)
        print(j,r['wall_seconds'],r['gates']['64']['3'],r['gates']['256']['3'],flush=True)
if __name__=='__main__':main()
