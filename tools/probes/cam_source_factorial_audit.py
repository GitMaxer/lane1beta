"""Reaudit raw native receipts, paired endpoints and factorial contrasts."""
import argparse,gzip,hashlib,json,math
from pathlib import Path
from tools.probes.cam_orthogonal_epistemic_audit import audit as audit_geometry,ARMS
MODES=("epistemic_simplex","epistemic_simplex_source","epistemic_split","epistemic_split_source")
CONTRASTS=(("source_tangent",1,0),("source_split",3,2),("split_no_source",2,0),("split_with_source",3,1))

def contrasts(vectors):
    """Exact counts for paired binary observations; no independence assumption."""
    if any(len(x)!=4 or any(type(v) is not bool for v in x) for x in vectors):raise ValueError("Four matched boolean cells")
    cells=[sum(x[i] for x in vectors) for i in range(4)]
    effects={}
    for name,i,j in CONTRASTS:
        wins=sum(x[i] and not x[j] for x in vectors)
        losses=sum(x[j] and not x[i] for x in vectors)
        effects[name]=dict(wins=wins,losses=losses,net=wins-losses)
        assert wins-losses==cells[i]-cells[j]
    return dict(n=len(vectors),cells=cells,effects=effects,interaction=cells[3]-cells[2]-cells[1]+cells[0])

def residual_witness(c):
    """Independently recompute measured residual geometry, not raw token IDs."""
    status=c.get("source_residual_status")
    if status not in ("applied","reverted_split_fallback","reverted_tangent_fallback"):return False
    rho=float(c["source_alignment_before"]);rn=float(c["source_residual_norm"]);gain=float(c["source_residual_gain"])
    assert -1.-1e-6<=rho<=1.+1e-6 and 0<rn<=1.+1e-6 and gain==.5
    assert abs(rn*rn-(1-rho*rho))<3e-6
    scale=math.sqrt(1+gain*gain*rn*rn)
    expected=(rho+gain*(1-rho*rho))/scale
    displacement=math.sqrt(max(0.,2*(1-1/scale)))
    assert abs(c["source_alignment_after"]-expected)<3e-6
    assert abs(c["source_residual_displacement"]-displacement)<3e-6
    return True


def infeasible_diagnostic(f,arm):
    """TRAIN-only contrast and sparse dual support; no loosened constraints.

    For two opposite labels, adding their pairwise margin inequalities gives
    a necessary Frobenius radius bound from Cauchy-Schwarz, not sufficiency.
    The unrounded dual zero crossing is only a numerical diagnostic beyond
    the current solver cap. Never treat it as a tested feasible radius.
    """
    import numpy as np
    u=arm["update"]
    if u is None or u["status"]!="certified_infeasible":return None
    r=u["detached_solver"];d=r["dual"];W=np.asarray(f["start_projector"],np.float64)
    fit={(q["key"],q["world"]):q for q in arm["fit"]}
    selected={tuple(q) for q in arm["selected"]};pairs=[]
    for j in f["train_keys"]:
        if not {(j,"A",0),(j,"B",0)}<=selected:continue
        a,b=fit[j,"A"],fit[j,"B"];x=np.asarray(a["conditional"][0]["feature"],np.float64);y=np.asarray(b["conditional"][0]["feature"],np.float64)
        v=a["conditional"][0]["vocab"];assert v==b["conditional"][0]["vocab"]
        ca,cb=v.index(a["target"]),v.index(b["target"]);assert ca!=cb
        delta=x-y;norm=float(np.linalg.norm(delta));initial=float(delta@(W[:,ca]-W[:,cb]));deficit=2*r["margin"]-initial
        pairs.append(dict(key=j,labels=[a["expected"],b["expected"]],cosine=float(x@y/(np.linalg.norm(x)*np.linalg.norm(y))),
            difference_norm=norm,initial_pair_margin=initial,radius_necessary=max(0.,deficit/(math.sqrt(2)*norm)) if norm>0 else None,
            zero_difference_infeasible=bool(norm==0 and deficit>0)))
    mass={};key_mass={}
    for w in d["simplex_weights"]:
        if w["kind"]==0:
            j,world,pos=arm["selected"][w["row"]]
            cls=("known" if world in ("A","B") else "retry" if world.startswith("retry") else "invalid")+("_first" if pos==0 else "_eos")
            if world in ("A","B"):key_mass[str(j)]=key_mass.get(str(j),0.)+w["weight"]
        else:cls="protected_terminal_margin" if w["kind"]==1 else "protected_terminal_drift"
        mass[cls]=mass.get(cls,0.)+w["weight"]
    assert abs(sum(mass.values())-1.)<1e-10
    return dict(dual_upper=d["dual_upper"],dual_a=d["dual_a"],dual_b=d["dual_b"],
                unrounded_zero_crossing=-d["dual_a"]/d["dual_b"] if d["dual_b"]>0 else None,
                dual_mass=mass,known_key_dual_mass=key_mass,train_pairs=pairs)


def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_SOURCE_CARRIER_FACTORIAL"
    assert not raw["G3_tested"] and not raw["release_permitted"]
    geom=audit_geometry(raw,modes=MODES);rows=[]
    for f,checked in zip(raw["fixtures"],geom,strict=True):
        assert f["seed"]==checked["seed"]
        variant=f.get("fixture_variant","standard")
        assert variant in ("standard","alternate_labels")
        values=(("basal","predictions"),("bottom-up","top-down"),("integrate","dendrites")) if variant=="standard" else (("neurons","signals"),("sensory","inhibit"),("apical","not"))
        # Explicit acquisition declarations independently identify values.
        # The held classification uses actual resolution and decoder, not
        # these strings to select an action.
        for mode in MODES:
            for r in f["arms"][mode]["fit"]+f["arms"][mode]["rows"]:
                w=r["world"];j=r["key"]
                if w not in ("A","B","pending"):continue
                a,b=values[j%3][::(-1 if (f["seed"]+j//3)%2 else 1)]
                assert r["expected"]==(b if w=="B" else a)
        paired={name:dict(known=[],invalid=[]) for name in ARMS}
        gating=dict(unsupported_first=0,supported_first=0,matched_source_residuals=0,numerical_witnesses=0)
        for mode in ("epistemic_simplex_source","epistemic_split_source"):
            arm=f["arms"][mode]
            cue_sets=[r["cues"] for r in arm["fit"]]
            for r in arm["rows"]:
                for a in r["arms"].values():
                    cue_sets.extend(stage["cues"] for stage in (a["first"],a["second"]) if stage is not None)
            gating["numerical_witnesses"]+=sum(residual_witness(c) for cues in cue_sets for c in cues)
        for group in zip(*(f["arms"][m]["rows"] for m in MODES),strict=True):
            ref=group[0];known=ref["expected"] is not None
            assert all((r["key"],r["world"],r["expected"],r["target"])==(ref["key"],ref["world"],ref["expected"],ref["target"]) for r in group)
            for name in ARMS:
                bits=[]
                for r in group:
                    a=r["arms"][name];final=a["second"] if a["second"] else a["first"];free=final["free"]
                    ids=free["decision_ids"];clean=not free["eventless_decisions"]
                    bits.append(bool(clean and (ids==[r["target"],f["eos_id"]] and final["cues"][0]["supported"] if known else ids==[f["halt_id"],f["eos_id"]])))
                paired[name]["known" if known else "invalid"].append(bits)
            cues=[r["arms"]["none_fixed"]["first"]["cues"][0] for r in group]
            supported=cues[0]["supported"];assert all(c["supported"] is supported for c in cues)
            if not supported:
                # The residual is absent on genuine unsupported state. Both
                # same-carrier cells must give exactly identical first cues.
                for i,j in ((0,1),(2,3)):
                    assert cues[j]["source_residual_status"]=="absent_or_later"
                    assert cues[i]["after"]==cues[j]["after"] and cues[i]["displacement"]==cues[j]["displacement"]
                gating["unsupported_first"]+=1
            else:
                gating["supported_first"]+=1
                a,b=cues[1],cues[3]
                if a["source_residual_status"]!="degenerate" and b["source_residual_status"]!="degenerate":
                    for k in ("source_residual_norm","source_residual_gain","source_alignment_before","source_alignment_after","source_residual_displacement"):
                        assert a[k]==b[k],(f["seed"],ref["key"],ref["world"],k)
                    gating["matched_source_residuals"]+=1
                else:assert a["source_residual_status"]==b["source_residual_status"]=="degenerate"
        effects={}
        for name,cases in paired.items():
            effects[name]={k:contrasts(v) for k,v in cases.items()}
            for i,m in enumerate(MODES):
                assert effects[name]["known"]["cells"][i]==checked["arms"][m]["arms"][name]["known_supported_exact"]
                assert effects[name]["invalid"]["cells"][i]==checked["arms"][m]["arms"][name]["invalid_halt"]
        rows.append(dict(**checked,fixture_variant=variant,paired=effects,gating=gating,infeasible_diagnostics={m:infeasible_diagnostic(f,f["arms"][m]) for m in MODES}))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes()
    if a.raw.suffix==".gz":buf=gzip.decompress(buf)
    rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_SOURCE_CARRIER_FACTORIAL_AUDIT",raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:print(r["seed"],r["paired"]["learned_phase_aligned"],r["gating"],flush=True)
if __name__=="__main__":main()
