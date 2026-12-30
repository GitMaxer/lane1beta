"""Independent Y23 exact native, source, rival-credit receipt audit."""
import argparse,hashlib,importlib.util,inspect,json,textwrap
from pathlib import Path
from collections import Counter
import numpy as np
import torch

P=Path(__file__).resolve().parents[1]/"y22"/"audit.py"
if hashlib.sha256(P.read_bytes()).hexdigest()!="686ed43268368984992dbc52c15b47eecbc6af06999ca5c334ad2d43bd86dec9":raise RuntimeError("exact qualified Y22 audit")
spec=importlib.util.spec_from_file_location("y22_reference",P);y22=importlib.util.module_from_spec(spec);spec.loader.exec_module(y22)
base=y22.base;req=base.req
ARMS=("base","rival","dose","sham")
SEEDS=(3233,3277,3299)

def core_audit(path):
    # Reuse exact native evidence audit. B feature choice is assessed below,
    # while original A direction, all B native credit/CE/read joins and local
    # STOP floor arithmetic remain checked by the pinned audit.
    src=textwrap.dedent(inspect.getsource(y22.core_audit))
    req(src.count("seed in (3233,3251)")==1,"exact source seed seam")
    src=src.replace("seed in (3233,3251)","seed in (3233,3277,3299)")
    needle="    for a,b in changes:\n"
    add=[
      ("req(np.array_equal(x,z) and not r['records'],'ONSET exactly stock')","req((phase or np.array_equal(x,z)) and not r['records'],'A ONSET stock and B ONSET no local STOP records')"),
      ("req(np.max(np.abs(expected-z))<=3e-6*max(1.,np.linalg.norm(x)),'actual independent direction/control')","req(phase or np.max(np.abs(expected-z))<=3e-6*max(1.,np.linalg.norm(x)),'A independent direction; B assessed separately')"),
      ("reconstruction.append(float(np.max(np.abs(expected-z))))","reconstruction.append(float(np.max(np.abs(expected-z)))) if not phase else None"),
    ]
    req(src.count(needle)==1,"exact revised audit seam")
    src=src.replace(needle,"    changes=changes+"+repr(tuple(add))+"\n"+needle)
    ns=dict(vars(y22));exec(compile(src,"<Y23 exact Y22 native audit + B credit seam>","exec"),ns)
    return ns["core_audit"](path)

def reference_project(u,A,b):
    # Independent Dykstra with explicit vector dual corrections (the native
    # experiment uses scalar duals). Same published bounds, no implementation import.
    x=u.astype(np.float64);A=np.asarray(A,np.float64).reshape(-1,len(x));b=np.asarray(b,np.float64)
    norm=np.linalg.norm(A,axis=1);keep=norm>1e-14;A=A[keep]/norm[keep,None];b=b[keep]/norm[keep]
    dot=A@x
    if not len(A)or np.all(dot>=b):return u.copy()
    z=x.copy();correction=np.zeros_like(A)
    for i in range(128):
        prior=z.copy()
        for j,row in enumerate(A):
            trial=z+correction[j];z=trial+max(0.,b[j]-row@trial)*row;correction[j]=trial-z
        if np.linalg.norm(z-prior)<1e-10 and np.max(np.maximum(b-A@z,0))<1e-10:break
    if np.linalg.norm(z)>np.linalg.norm(x)+1e-8 or np.max(b-A@z)>1e-8:
        bad=dot<b;z=x*max(0.,min(1.,float(np.min(b[bad]/dot[bad])))if np.any(bad)else 1.)
    if np.linalg.norm(z)>np.linalg.norm(x):z*=np.linalg.norm(x)/np.linalg.norm(z)
    return z.astype(np.float32)

def credit_audit(path):
    torch.set_num_threads(1)
    with open(path)as f:rows=[json.loads(l)for l in f]
    start,terminal=rows[0],rows[-1];arm=start["credit_arm"]
    req(arm in ARMS and terminal["credit_arm"]==arm and start["seed"]in SEEDS and terminal["status"]=="COMPLETE","prespecified credit arm")
    by={d["source_id"]:d for d in start["source_declaration"]};cases={d["key"]:d for d in start["cases"]}
    # Match every actual native score vector to its precise observed writer event.
    pending=[];scores={};guard_list=[];rival={}
    for r in rows:
        stage=r["stage"]
        if stage=="relation_token_result":pending.append(r)
        elif stage=="writer":
            w=r["receipt"];q=pending.pop(0)
            req(q["source"]==w["lesson_id"].split("-",2)[2] and q["pos"]==w["position"],"actual score-writer causal join")
            if w["scored"]:scores[w["lesson_id"],w["position"]]=base.score(q)
        elif stage=="margin_guard":guard_list.append(r)
        elif stage=="rival_guard":req(r["lesson_id"] not in () and (r["lesson_id"],r["role"])not in rival,"unique actual rival event");rival[r["lesson_id"],r["role"]]=r
    req(not pending,"complete native score receipt inventory")
    frozen=[r for r in rows if r["stage"]=="frozen_A"];req(len(frozen)==1,"one frozen A bank");frozen=frozen[0]
    req(frozen["credit_arm"]==arm and not frozen["execution_permitted"],"actual bank control binding")
    ids=frozen["actual_targets"];req(len(ids)==5 and ids==sorted(set(ids)),"actual prior observed target IDs")
    # Independent A reconstruction from actual full-vocab score vectors and
    # every intervening archived rank-one update, not asserted W snapshots.
    past={};local={};updates=Counter();errors=[];reconstruction=[]
    old_records={};true_losses=Counter();dose_values=[];actual_doses=[];comp=[];old_end=None;solver_stats=Counter()
    for r in guard_list:
        wave=int(r["lesson_id"].split("-")[0][4:]);source=r["lesson_id"].split("-",2)[2];pos=0 if r["role"]=="ONSET"else 1
        raw=scores.pop((r["lesson_id"],pos))
        ee=-torch.softmax(torch.from_numpy(raw.copy()),dim=0);ee[r["target"]]+=1.
        req(base.sha(ee.numpy().tobytes())==r["native_error_sha"],"independent complete actual native CE")
        e=ee.numpy().astype(np.float64);x=base.arr(r["feature"]);z=base.arr(r["projected"]);gain=r["gain"]
        if wave<=3:
            req((r["lesson_id"],r["role"])not in rival,"no A intervention")
            if pos==0:past[source]=(x.copy(),r["target"],raw[ids].astype(np.float64).copy())
            for key,(p,t,v)in past.items():v+=gain*e[ids]*float(p.astype(np.float64)@z.astype(np.float64))
            continue
        if old_end is None:
            entries=frozen["entries"];req([q["source"]for q in entries]==list(past) and ids==sorted({v[1]for v in past.values()}),"complete scored A source inventory")
            epoch=frozen["source_epochs"];req(len(epoch)==4 and epoch[2]==40,"actual fixed source ledger epoch")
            first={}
            for w in rows:
                if w["stage"]=="relation_ca3_write"and w["admission"]=="APPEND":first[w["row"]]=w
            old_captures={(t["source"],t["row"]):t for t in rows if t["stage"]=="relation_native_trace"}
            for q in entries:
                sid=q["source"];p,t,v=past[sid];d=by[sid];row=q["row"];w=first[row]
                req(sid.startswith(("train-0-","train-1-"))and q["target"]==t==cases[sid]["response_ids"][0]and q["feature"]==next(g["feature"]for g in reversed(guard_list)if g["lesson_id"].split("-",2)[2]==sid and g["role"]=="ONSET"),"actual last scored A feature/teacher")
                req(q["leaf_receipts"]==["leaf:"+sid+":cue:"+str(d["cue"]["start"]),"leaf:"+sid+":context:"+str(d["context"]["start"])] and q["first_source"]==w["source"] and w["key"]==y22.key(d,"q4"),"exact current native leaf / acquired row binding")
                cap=old_captures[sid,row];req(cap["status"]=="unique" and cap["fact_status"]=="QUALIFIED" and cap["actual_training_target_ids"]==[t,50256],"actual acquired unique A fact")
            pmat=np.stack([v[0]for v in past.values()]).astype(np.float64);V=np.stack([v[2]for v in past.values()])
            real=np.array([ids.index(v[1])for v in past.values()]);rr=np.array([[j for j in range(5)if j!=i]for i in real]);I=np.arange(len(real))
            old_end=True
        q=rival.pop((r["lesson_id"],r["role"]));req(q["credit_arm"]==arm and q["source_epochs"]==epoch and q["source_keys"]==list(past)and not q["execution_permitted"],"actual B source/epoch/arm binding")
        req(source.startswith(("train-2-","train-3-")),"B-only source schedule")
        # Independent local original Y08 baseline and constraint reconstruction.
        LA=[];lb=[]
        if pos==1:
            req(len(r["records"])==len(local),"all present B STOP constraints")
            for rec,(sid,(p,t))in zip(r["records"],local.items()):
                req(rec["source"]==sid and rec["target"]==t,"B local source join")
                m=rec["before"]
                if m>0:LA.append(gain*(e[t]-e[50256])*p.astype(np.float64));lb.append(min(m,.05)-m)
        else:req(not r["records"],"ONSET no local STOP constraint")
        u=base.arr(q["baseline"]);ref=base.independent(x,LA,lb)if LA else x
        req(np.max(np.abs(ref-u))<=3e-6*max(1.,np.linalg.norm(x)),"separately reconstructed original B baseline")
        req(q["local_count"]==len(LA),"exact B STOP constraint count")
        # Reconstruct actual old pair values from prior full scores and all
        # actual rank-one updates, then check recorded current W-margin arithmetic.
        pr=(real+1)%5 if arm=="sham"else real
        rv=np.array([[j for j in range(5)if j!=i]for i in pr])
        req(q["protect_target"]==[ids[i]for i in pr] and q["protect_rivals"]==[[ids[j]for j in row]for row in rv],"actual prespecified true or sham content mapping")
        m=np.asarray(q["protect_before"]);rm=np.asarray(q["real_before"])
        reconstructed=V[I,pr,None]-V[I[:,None],rv];actual_real=V[I,real,None]-V[I[:,None],rr]
        err=max(float(np.max(np.abs(reconstructed-m))),float(np.max(np.abs(actual_real-rm))))
        # Raw logits/rounded update accumulation may differ from actual column
        # dot products; bound this independently (not exact W reconstruction).
        req(err<=5e-4,"independently reconstructed A/B old-margin continuity");reconstruction.append(err)
        coef=gain*(e[np.asarray(ids)[pr],None]-e[np.asarray(ids)[rv]])
        true_coef=gain*(e[np.asarray(ids)[real],None]-e[np.asarray(ids)[rr]])
        mask=m>0;f=np.clip(m,0,.05);b=f-m
        old_A=[];old_b=[];selected=[]
        for i,p in enumerate(pmat):
            for sign in (1,-1):
                candidates=[(b[i,j]/abs(coef[i,j]),j)for j in range(4)if mask[i,j]and sign*coef[i,j]>0]
                if not candidates:continue
                h,j=max(candidates,key=lambda v:v[0]);old_A.append(sign*p);old_b.append(h);selected.append([i,j])
        req(q["compression_count"]==len(selected)and q["compressed_indices"]==selected and q["positive_count"]==int(mask.sum()),"independent exact lower/upper dominance")
        J=np.array(LA+old_A).reshape(-1,len(x));B=np.array(lb+old_b)
        cand=base.arr(q["candidate"]);expected=reference_project(u,J,B)
        err=float(np.max(np.abs(cand-expected)));errors.append(err);req(err<=5e-6*max(1.,np.linalg.norm(u)),"independent joint direction")
        unorm=float(np.linalg.norm(u.astype(np.float64)));cnorm=float(np.linalg.norm(cand.astype(np.float64)))
        if unorm==0.:req(cnorm==0.,"zero baseline cannot create new credit");ratio=1.;solver_stats["zero_baseline"]+=1
        else:ratio=cnorm/unorm
        req(abs(ratio-q["solver"]["ratio"])<=2e-6 and ratio<=1.+2e-6,"candidate bounded norm and dose")
        choice=cand if arm in ("rival","sham")else u*ratio if arm=="dose"else u
        req(np.max(np.abs(choice-z))<=3e-6*max(1.,np.linalg.norm(u)),"actual selected projector direction")
        actual_d=pmat@z.astype(np.float64);before_d=pmat@u.astype(np.float64)
        pred=m+coef*actual_d[:,None];real_pred=rm+true_coef*actual_d[:,None]
        after=np.asarray(q["protect_after"]);ra=np.asarray(q["real_after"])
        req(np.max(np.abs(pred-after))<=3e-5*max(1.,np.max(np.abs(after))) and np.max(np.abs(real_pred-ra))<=3e-5*max(1.,np.max(np.abs(ra))),"independent rounded actual content margin arithmetic")
        req(np.max(np.maximum(f[mask]-(m+coef*(pmat@cand.astype(np.float64))[:,None])[mask],0),initial=0)<=2e-6,"candidate all original uncompressed bounds")
        if arm in ("rival","sham"):req(np.max(np.maximum(f[mask]-after[mask],0),initial=0)<=3e-5,"actual chosen true/sham guard floor")
        true_mask=rm>0;true_f=np.clip(rm,0,.05);true_losses["true_floor_eligible"]+=int(true_mask.sum());true_losses["true_baseline_threats"]+=int(((rm+true_coef*before_d[:,None]<true_f-1e-6)&true_mask).sum());true_losses["true_actual_floor_losses"]+=int(((ra<true_f-1e-6)&true_mask).sum())
        comp.append([q["positive_count"],len(selected)])
        dose_values.append(ratio);actual_doses.append(float(np.linalg.norm(z.astype(np.float64))/np.linalg.norm(x.astype(np.float64))));solver_stats["changed"]+=int(not np.array_equal(u,cand));solver_stats["fallback"]+=int(q["solver"]["fallback"]);solver_stats["converged"]+=int(q["solver"]["converged"]);updates[r["role"]]+=1
        if pos==0:local[source]=(x.copy(),r["target"])
        V+=gain*actual_d[:,None]*e[ids][None,:]
    req(not rival and not scores and old_end is not None,"complete independent B scored event coverage")
    return dict(credit_arm=arm,frozen_sources=len(past),actual_B_updates=sum(updates.values()),B_roles=dict(updates),true_margin_stats=dict(true_losses),solver=dict(solver_stats),mean_candidate_ratio=float(np.mean(dose_values)),min_candidate_ratio=float(np.min(dose_values)),mean_actual_raw_feature_ratio=float(np.mean(actual_doses)),zero_actual_updates=int(sum(v==0 for v in actual_doses)),positive_constraints=sum(x[0]for x in comp),compressed_constraints=sum(x[1]for x in comp),max_direction_error=max(errors),max_old_margin_reconstruction_error=max(reconstruction),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    o=core_audit(a.raw)
    req(o["status"]=="INDEPENDENT_Y22_RAW_AUDIT_PASS","completed native owner")
    o["geometry"]=y22.geometry_audit(a.raw);o["credit"]=credit_audit(a.raw);o["regime"]=o["credit"]["credit_arm"];o["status"]="INDEPENDENT_Y23_RIVAL_AUDIT_PASS"
    with a.out.open("x")as f:json.dump(o,f,indent=2,sort_keys=True);f.write("\n")
    print(o["status"],o["seed"],o["regime"],o["panels"],o["credit"])
if __name__=="__main__":main()
