"""Independent-seed observed-operator acquisition benchmark, CPU reference.

Each arm sees identical FIT/CAL/HELD source rows and output-noise draws.
No native physical ticks. Dense unitary arms are capacity/cost controls,
not claimed to be parameter matched. A constrained CAL policy (<=64 Lie
DOF and <=64 complex products per transition) compares the eligible family.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .phasors import PhasePermutation
from .learn_phase import acquire, relative_error
from .local_unitary import LocalUnitary, acquire_local_pairs, acquire_local_pairs_witnessed, fit_known_blocks, role_groups, givens
from .benchmark_phasors import cleanup, median_us


WIDTH=32
ROLES=(12,12,8)
SEEDS=(12611,12613,12619,12637,12641,12647,12653,12659)
LAWS=("pair","weak_pair","monomial","dense_role","dense_global","mixed")
NOISE=(0.,.10,.25,.50)
FIT,CAL,HELD=64,32,128
FAMILIES=("monomial","pairs","pairs_witnessed","dense_role","dense_global")


def random_unitary(rng,n):
    x=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    q,r=np.linalg.qr(x)
    return q*(np.diag(r)/np.maximum(abs(np.diag(r)),1e-300)).conj()


def pair_law(rng,weak=False):
    groups=[]; mats=[]
    for role in role_groups(ROLES):
        for pair in rng.permutation(role).reshape(-1,2):
            groups.append(tuple(sorted(pair)))
            theta=rng.uniform(.02,.07)if weak else rng.uniform(.40,1.10)
            # General U(2), not only real rotations: left/right diagonal phase.
            a=np.exp(1j*rng.uniform(-np.pi,np.pi,2));b=np.exp(1j*rng.uniform(-np.pi,np.pi,2))
            mats.append(a[:,None]*givens(theta,rng.uniform(-np.pi,np.pi))*b)
    return LocalUnitary(tuple(groups),tuple(mats))


def law(rng,name):
    if name in ("pair","weak_pair"):return pair_law(rng,name=="weak_pair")
    if name=="monomial":
        p=np.concatenate([rng.permutation(r)for r in role_groups(ROLES)])
        return PhasePermutation(p,rng.uniform(-np.pi,np.pi,WIDTH))
    if name=="dense_role":
        groups=role_groups(ROLES)
    elif name=="dense_global":
        groups=(tuple(range(WIDTH)),)
    else:
        raise ValueError(name)
    return LocalUnitary(groups,tuple(random_unitary(rng,len(g)) for g in groups))


def addnoise(rng,z,sigma):
    n=rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)
    return z+sigma*np.linalg.norm(z)/np.linalg.norm(n)*n


def fit_family(name,x,y,cx,cy):
    start=perf_counter()
    if name=="pairs":
        r=acquire_local_pairs(x,y,cx,cy,ROLES)
    elif name=="pairs_witnessed":
        r=acquire_local_pairs_witnessed(x,y,cx,cy,ROLES)
    elif name=="monomial":
        r=acquire(x,y,cx,cy,min_gap=.08,max_cal_error=.35,fit_gain=False)
    elif name=="dense_role":
        r=fit_known_blocks(x,y,cx,cy,role_groups(ROLES))
    elif name=="dense_global":
        r=fit_known_blocks(x,y,cx,cy,(tuple(range(WIDTH)),))
    else: raise ValueError(name)
    elapsed=perf_counter()-start
    op=r.operator
    dof=WIDTH if name=="monomial" else r.dof
    return op,{'status':r.status,'cal_error':getattr(r,"cal_error",getattr(r,"calibration_error",None)),
        'fit_error':getattr(r,"fit_error",None),'assignment_gap':r.assignment_gap,
        'min_sv_ratio':getattr(r,"min_sv_ratio",None),'dof':dof,'complex_products':dof,
        'fit_ms':elapsed*1e3}


def comp(op1,op2,x):
    return op2.apply(op1.apply(x))


def test_path(a,b,truth_a,truth_b,h):
    if a is None or b is None:return {'status':'abstain','held_rows':len(h)*2,'cleanup_correct':0}
    p_ab=comp(a,b,h);p_ba=comp(b,a,h)
    t_ab=comp(truth_a,truth_b,h);t_ba=comp(truth_b,truth_a,h)
    inv=a.inverse().apply(b.inverse().apply(p_ab))
    return {'status':'qualified','held_rows':2*len(h),'cleanup_correct':cleanup(p_ab,t_ab)+cleanup(p_ba,t_ba),
       'relative_error_ab':relative_error(t_ab,p_ab),'relative_error_ba':relative_error(t_ba,p_ba),
       'correct_order_ab':int(np.sum(np.linalg.norm(p_ab-t_ab,axis=1)<np.linalg.norm(p_ab-t_ba,axis=1))),
       'correct_order_ba':int(np.sum(np.linalg.norm(p_ba-t_ba,axis=1)<np.linalg.norm(p_ba-t_ab,axis=1))),
       'inverse_relative_error':relative_error(h,inv),
       'pair_truth_relative_separation':relative_error(t_ab,t_ba),
       'gram_relative_error':relative_error(h@h.conj().T,p_ab@p_ab.conj().T)}


def choose_budgeted(records,budget=64,tolerance=.02):
    """Lowest CAL error; prefer lower DOF if within tolerance, only qualified."""
    good=[(name,op,rec)for name,(op,rec)in records.items() if op is not None and
          rec["dof"]<=budget and rec["complex_products"]<=budget]
    if not good:return None,None
    best=min(rec["cal_error"]for _,_,rec in good)
    chosen=min((entry for entry in good if entry[2]["cal_error"]<=best+tolerance),
               key=lambda e:(e[2]["dof"],e[2]["cal_error"],e[0]))
    return chosen[0],chosen[1]


def choose_order_capable(fa,fb,cal_x,budget=64,min_separation=.02,tolerance=.02):
    """Output-order-demanding *control contract*, no composite truth observed.

    Require each transition to qualify from CAL and combined operators to
    produce a measurable AB/BA separation on CAL source inputs. This guards
    against a known commutative collapse; it cannot prove the ground-truth
    semantics of an unseen composite. Only use when ordered signal required.
    """
    eligible=lambda r:[(k,o,e)for k,(o,e) in r.items()if o is not None and
        e["dof"]<=budget and e["complex_products"]<=budget]
    candidates=[]
    for ka,oa,ra in eligible(fa):
        for kb,ob,rb in eligible(fb):
            ab=comp(oa,ob,cal_x); ba=comp(ob,oa,cal_x)
            sep=relative_error(ab,ba)
            if sep>=min_separation:
                candidates.append((ra["cal_error"]+rb["cal_error"],ra["dof"]+rb["dof"],ka,kb,oa,ob,sep))
    if not candidates:return None,None,None,None,None
    best=min(v[0]for v in candidates)
    _,_,ka,kb,oa,ob,sep=min((v for v in candidates if v[0]<=best+tolerance),key=lambda v:(v[1],v[0],v[2],v[3]))
    return ka,kb,oa,ob,sep



def topology_edges(op):
    return {tuple(sorted(g)) for g in op.groups if len(g)==2} if isinstance(op,LocalUnitary) else set()


def memory(op):
    if isinstance(op,PhasePermutation):
        return {'parameter_bytes':op.permutation.nbytes+op.phase.nbytes+op.gain.nbytes,'cache_bytes':op.compile().additional_bytes}
    return {'parameter_bytes':op.parameter_nbytes,'cache_bytes':op.cache_nbytes}


def run(seed):
    rng=np.random.default_rng(seed)
    rows=[]
    for name in LAWS:
        # A and B have independent laws; mixed case uses pair and dense role.
        a=law(rng,"pair"if name=="mixed"else name)
        b=law(rng,"dense_role"if name=="mixed"else name)
        z=rng.normal(size=(FIT+CAL+HELD,WIDTH))+1j*rng.normal(size=(FIT+CAL+HELD,WIDTH))
        x,c,h=z[:FIT],z[FIT:FIT+CAL],z[FIT+CAL:]
        clean_a=a.apply(z[:FIT+CAL]);clean_b=b.apply(z[:FIT+CAL])
        for sigma in NOISE:
            obs_a=addnoise(rng,clean_a,sigma);obs_b=addnoise(rng,clean_b,sigma)
            fa={};fb={}
            for family in FAMILIES:
                fa[family]=fit_family(family,x,obs_a[:FIT],c,obs_a[FIT:])
            a_before={family:op.apply(h).copy()for family,(op,rec)in fa.items()if op is not None}
            for family in FAMILIES:
                fb[family]=fit_family(family,x,obs_b[:FIT],c,obs_b[FIT:])
            rec={'law':name,'output_noise_relative':sigma,'families':{}}
            qa,pa=choose_budgeted({k:v for k,v in fa.items()if k!="pairs_witnessed"}); qb,pb=choose_budgeted({k:v for k,v in fb.items()if k!="pairs_witnessed"})
            rec['budget64_CAL_policy']={'selected_A':qa,'selected_B':qb,**test_path(pa,pb,a,b,h)}
            # A/B family choice still based only on CAL single-step error;
            # composition order is an independent HELD test.
            wa,oa=choose_budgeted({k:v for k,v in fa.items()if k!="pairs"}); wb,ob=choose_budgeted({k:v for k,v in fb.items()if k!="pairs"})
            rec['budget64_witnessed_policy']={'selected_A':wa,'selected_B':wb,**test_path(oa,ob,a,b,h)}
            if wa is not None:
                rec['budget64_witnessed_policy']['unchanged_A_rows_before_after_B']=int(np.sum(np.all(oa.apply(h)==a_before[wa],axis=1)))
            ka,kb,pa2,pb2,sep=choose_order_capable(
                {k:v for k,v in fa.items()if k!="pairs"},{k:v for k,v in fb.items()if k!="pairs"},c)
            rec['budget64_order_capable_policy']={'selected_A':ka,'selected_B':kb,'cal_commutator_separation':sep,
                **test_path(pa2,pb2,a,b,h)}
            # Retention is independently stored layer, not a proof of
            # continual SNN learning. Compare actual A output before B fit.
            if qa is not None:
                rec['budget64_CAL_policy']['unchanged_A_rows_before_after_B']=int(np.sum(np.all(pa.apply(h)==a_before[qa],axis=1)))
            for family in FAMILIES:
                aa,ra=fa[family]; bb,rb=fb[family]
                path=test_path(aa,bb,a,b,h)
                if aa is not None:
                    path['unchanged_A_rows_before_after_B']=int(np.sum(np.all(aa.apply(h)==a_before[family],axis=1)))
                if aa is not None and family in ("pairs","pairs_witnessed"):
                    ra['correct_pair_edges']=len(topology_edges(aa)&topology_edges(a))
                    ra['truth_pair_count']=len(topology_edges(a))
                if bb is not None and family in ("pairs","pairs_witnessed"):
                    rb['correct_pair_edges']=len(topology_edges(bb)&topology_edges(b))
                    rb['truth_pair_count']=len(topology_edges(b))
                if aa is not None:
                    ra['actual_memory']=memory(aa)
                    # only clean case timing to avoid repeated benchmarking
                    if sigma==0:
                        ra['single_apply_us']=median_us(lambda:aa.apply(h[0]),31)
                        if isinstance(aa,PhasePermutation):
                            comp=aa.compile()
                            ra['single_compiled_apply_us']=median_us(lambda:comp.apply(h[0]),31)
                rec['families'][family]={'A':ra,'B':rb,'path':path}
            rows.append(rec)
    # Under-supported dense fit; data intentionally fewer independent rows
    # than full width. Role-dense needs at least12; global requires32.
    op=law(rng,"dense_global")
    z=rng.normal(size=(32,WIDTH))+1j*rng.normal(size=(32,WIDTH)); y=op.apply(z)
    under=fit_known_blocks(z[:16],y[:16],z[16:],y[16:],(tuple(range(WIDTH)),))
    return {'seed':seed,'conditions':rows,'under_rank_global_status':under.status}


def weak_scale(seed):
    """Fresh-source sample scaling for the witnessed weak pair failure."""
    rng=np.random.default_rng(seed)
    a=law(rng,"weak_pair"); b=law(rng,"weak_pair")
    grid=((64,32),(256,128),(1024,512))
    x=rng.normal(size=(1024,WIDTH))+1j*rng.normal(size=(1024,WIDTH))
    c=rng.normal(size=(512,WIDTH))+1j*rng.normal(size=(512,WIDTH))
    h=rng.normal(size=(HELD,WIDTH))+1j*rng.normal(size=(HELD,WIDTH))
    rows=[]
    for sigma in [.10,.25]:
        ax=addnoise(rng,a.apply(x),sigma);ac=addnoise(rng,a.apply(c),sigma)
        bx=addnoise(rng,b.apply(x),sigma);bc=addnoise(rng,b.apply(c),sigma)
        for n,m in grid:
            aa,ra=fit_family("pairs_witnessed",x[:n],ax[:n],c[:m],ac[:m])
            bb,rb=fit_family("pairs_witnessed",x[:n],bx[:n],c[:m],bc[:m])
            ma,mra=fit_family("monomial",x[:n],ax[:n],c[:m],ac[:m])
            mb,mrb=fit_family("monomial",x[:n],bx[:n],c[:m],bc[:m])
            da,dra=fit_family("dense_role",x[:n],ax[:n],c[:m],ac[:m])
            db,drb=fit_family("dense_role",x[:n],bx[:n],c[:m],bc[:m])
            wa,oa=choose_budgeted({"pairs_witnessed":(aa,ra),"monomial":(ma,mra)})
            wb,ob=choose_budgeted({"pairs_witnessed":(bb,rb),"monomial":(mb,mrb)})
            if aa is not None:ra["correct_pair_edges"]=len(topology_edges(aa)&topology_edges(a))
            if bb is not None:rb["correct_pair_edges"]=len(topology_edges(bb)&topology_edges(b))
            ka,kb,pa2,pb2,sep=choose_order_capable({"pairs_witnessed":(aa,ra),"monomial":(ma,mra)},
                {"pairs_witnessed":(bb,rb),"monomial":(mb,mrb)},c[:m])
            rows.append({"output_noise_relative":sigma,"n_fit":n,"n_cal":m,
              "pairs_witnessed":{"A":ra,"B":rb,"path":test_path(aa,bb,a,b,h)},
              "monomial":{"A":mra,"B":mrb,"path":test_path(ma,mb,a,b,h)},
              "dense_role":{"A":dra,"B":drb,"path":test_path(da,db,a,b,h)},
              "budget64_witnessed_policy":{"selected_A":wa,"selected_B":wb,**test_path(oa,ob,a,b,h)},
              "budget64_order_capable_policy":{"selected_A":ka,"selected_B":kb,"cal_commutator_separation":sep,
                  **test_path(pa2,pb2,a,b,h)}})
    return {"seed":seed,"conditions":rows}



def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    parser.add_argument("--output",type=Path,default=Path(__file__).with_name("unitary_evidence.json"))
    parser.add_argument("--scale",action="store_true",help="weak pair sample scaling; specify fresh seeds")
    args=parser.parse_args()
    if args.scale:
        rows=[weak_scale(s)for s in args.seeds]
        args.output.write_text(json.dumps({"method":"weak pair observed transition scaling, fixed HELD","seeds":rows},indent=2,allow_nan=False)+"\n")
        print(f"{len(rows)} scale seeds, {sum(len(s['conditions'])for s in rows)} trials; {args.output}")
        return
    rows=[run(s)for s in args.seeds]
    args.output.write_text(json.dumps({'method':'detached observed transitions, all modes same 64-real width','fit_rows':FIT,'cal_rows':CAL,
        'held_rows':HELD,'qualification_cal_error_max':.35,'budget_real_dof_and_products':64,'seeds':rows},indent=2,allow_nan=False)+'\n')
    print(f"{len(rows)} seeds, {sum(len(s['conditions'])for s in rows)} trials; {args.output}")

if __name__=="__main__":main()
