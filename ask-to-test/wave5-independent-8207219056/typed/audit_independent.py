#!/usr/bin/env python3
"""Streaming audit of exact native Wave5 experiment and split-specific aliases."""
import argparse,collections,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
from run_independent import configure, rn
import audit_native as au

VECTORS=("raw","actual","selected","ca3_sdr","physical_input","physical_spikes","mesh","presented","read")
def req(x,m):
    if not x: raise RuntimeError(m)

def file_sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024**2),b""):h.update(b)
    return h.hexdigest()

def audit(path):
    configure()
    op=gzip.open if str(path).endswith(".gz") else open
    groups=collections.defaultdict(list);dose={};train=collections.defaultdict(collections.Counter)
    source_open={};train_queries={};term=[];restores=[];terminal=None;start=None;stock_parity=False
    nrows=0;aliases=[];joined=0
    with op(path,"rt") as f:
        for l in f:
            if not l.strip():continue
            r=json.loads(l);nrows+=1;st=r["stage"]
            if nrows==1:
                req(st=="start","missing exact source start")
                start=r
                req(start["runtime"]==rn.ar.RUNTIME and start["orders"]==["BA"] and start["phase_limit"]==1,"native runtime/protocol")
                req(start["independent_protocol"]["hidden_badges_absent"],"hidden targets")
                source={s["source"]:dict(s,source_id=s["source"])for s in start["sources"]}
                cases={x["key"]:x for x in start["cases"]}
                req(len(source)==len(cases)==51,"exact source inventory")
                req(all(hashlib.sha256(s["raw"].encode()).hexdigest()==s["raw_sha"] for s in source.values()),"raw source sha")
                req(len({tuple(c["prompt_ids"]) for c in cases.values()})==51,"exact BPE source inventory")
                req(all(not (set(c["prompt_ids"])&set((45725,32630,22101,4077))) for c in cases.values()),"hidden response BPE in source")
                continue
            arm=r.get("arm");k=(arm,r.get("wave"))
            if st=="panel":
                scores=[au.score(q) for q in r["ranks"]]
                c=cases[r["key"]];target=(r["expected"]or[None])[0]
                req(c["split"]==r["split"] and (r["expected"] is None if c["response"] is None else list(c["response_ids"])+[50256]==r["expected"]),"teacher/evaluation source receipt")
                phys=[e for e in r["events"] if e["stage"]=="physical"]
                req(len(phys)==r["actual"]["physical_ticks"] and (not phys or all(y["tick"]==x["tick"]+1 for x,y in zip(phys,phys[1:]))),"complete native free physical ticks")
                first=next((x for x in r["events"] if x["stage"]=="decoder_component" and x["pos"]==0),None)
                pp=[x for x in phys if x["position"]==0 and not x["prep"]]
                last=pp[-1] if pp else None
                cleanup=next((x for x in r["events"] if x["stage"]=="ca3_cleanup"),None)
                g=au.receipt_geometry(r["geometry"],r["events"],source[r["key"]],r["mode"])
                if g is None:continue # donor stock wrapper-off control separately recorded
                joined+=1
                read=r["ranks"][0]if r["ranks"]else None
                req(r["exact"] is None or bool(r["exact"])==(r["actual"]["decision_ids"]==r["expected"] and r["actual"]["learned_eos"] and r["actual"]["eventless_decisions"]==0 and r["actual"]["observed_output"].strip()==c["response"]),"independent exact free EOS audit")
                q=dict(key=r["key"],target=target,exact=r["exact"],eventful=bool(read and read["eventful"]),winner=read["winner"]if read and read["eventful"]else None,
                       eos=bool(r["actual"]["learned_eos"]),free_ticks=len(phys),owner=r["owner_after"],W=r["W_after"],
                       raw=g["raw"],actual=g["actual"],selected=g["selected"],ca3_sdr=cleanup["sdr"]if cleanup else None,
                       physical_input=last["input"]if last else None,physical_spikes=last["spikes"]if last else None,
                       mesh=last["mesh"]if last else None,presented=first["presented"]if first else None,read=first["read"]if first else None,
                       score_sha=read["score_f32_sha256"]if read and read["eventful"]else None)
                groups[(r["mode"],r["tag"],r["split"])].append(q)
            elif st=="stock_off_parity":
                stock_parity=r["status"]=="PASS" and r["cases"]==2
            elif st in ("hmce_begin","hmce_cleanup","hmce_selected") and "wave" in r:
                if st=="hmce_begin":
                    req(k not in source_open,"training source overlap")
                    source_open[k]=[r]
                else:
                    req(k in source_open,"orphan geometry")
                    source_open[k].append(r)
            elif st=="train_query":
                g=source_open.pop(k,None)
                req(g and g[-1]["stage"]=="hmce_selected","training source join")
                req(cases[r["key"]]["split"]=="train","held native teacher leak")
                au.receipt_geometry(g,r["events"],source[r["key"]],r["hmce_mode"])
                req(g[-1]["selected_query"]["sha256"]==r["q"]["sha256"],"actual selected geometry to native train query")
                train_queries[(*k,r["lesson"])]=r
                train[k]["queries"]+=1;joined+=1
            elif st=="ca3_write":
                c=cases[r["key"]]
                req(c["split"]=="train" and list(c["response_ids"])==list(r["response_content_ids"]),"native write truth join")
                qrec=train_queries.pop((*k,r["lesson"]))
                poles=[au.unpack(z)for z in qrec["poles"]]
                q=au.unpack(qrec["q"]) if len(poles)==1 else np.stack([z/np.linalg.norm(z)for z in poles]).sum(0)
                q=q/np.linalg.norm(q)
                req(np.max(np.abs(q-au.unpack(r["q"])))<2e-6,"native actual CA3 write q")
                for z in ("pole_after","sdr_after"):au.unpack(r[z])
                train[k]["writes"]+=1;train[k]["new_rows"]+=r["n_after"]>r["n_before"]
            elif st=="writer":
                d=r["receipt"];train[k]["writer"]+=1;train[k]["scored"]+=bool(d["scored"]);train[k]["W_applied"]+=float(d["w_applied"])
            elif st=="training":
                train[k]["training_runs"]+=1;train[k]["ticks"]+=r["physical_ticks"]
            elif st=="dose_summary":dose[k]=r
            elif st=="arm_terminal":term.append(r)
            elif st=="arm_restored":
                req(r["owner"]==start["owner"] and r["W"]==start["W"] and r["clock"]==0,"exact pristine restore")
                restores.append(r["mode"])
            elif st=="terminal":terminal=r
    req(start is not None,"missing native start")
    complete=bool(terminal and terminal.get("status")=="COMPLETE")
    if complete:
        req(stock_parity and not source_open and not train_queries,"exact complete observers")
        req(set(restores)==set(start["mode_list"])=={r["mode"]for r in term},"complete arm owner restore")
    for k,d in dose.items():
        t=train[k]
        req(t["queries"]==t["writes"]==d["lessons"] and t["writer"]==2*d["lessons"] and t["scored"]==d["scored"] and t["training_runs"]==1 and t["ticks"]==d["physical_ticks"] and abs(t["W_applied"]-d["W_applied"])<1e-6,"exact native training dose")
    out={}
    for k,rs in groups.items():
        if k[1] not in ("pre-first","post-first","negative"):continue
        req(len({r["owner"]for r in rs})==len({r["W"]for r in rs})==1,"panel owner/state changed")
        by={r["key"]:r for r in rs};pairs=[]
        for r in rs:
            if "-sender-" not in r["key"]:continue
            s=by.get(r["key"].replace("-sender-","-recipient-"))
            if not s:continue
            req(r["target"]!=s["target"],"role swap requires distinct hidden answer")
            pairs.append((r,s))
        def pair_metric(a,b,field):
            x,y=a[field],b[field]
            if x is None or y is None:return None
            u,v=au.unpack(x).reshape(-1),au.unpack(y).reshape(-1)
            den=float(np.linalg.norm(u)*np.linalg.norm(v))
            return dict(equal=x["sha256"]==y["sha256"],cosine=float((u@v)/den) if den else None,zero_norm=den==0)
        vm={}
        for field in VECTORS:
            pp=[h for a,b in pairs if (h:=pair_metric(a,b,field))is not None]
            cc=[h["cosine"]for h in pp if h["cosine"] is not None]
            vm[field]=dict(observed=len(pp),exact_equal=sum(h["equal"]for h in pp),zero_norm=sum(h["zero_norm"]for h in pp),
                           near_cosine_ge_985=sum(x>=.985 for x in cc),valid_nonzero=len(cc),median_cos=float(np.median(cc))if cc else None)
        out["/".join(k)]=dict(n=len(rs),exact=sum(r["exact"] is True for r in rs),eventful=sum(r["eventful"] for r in rs),
                             first_correct=sum(r["target"] is not None and r["winner"]==r["target"]for r in rs),learned_eos=sum(r["eos"]for r in rs),free_ticks=sum(r["free_ticks"]for r in rs),
                             role_swap_pairs=len(pairs),both_eventful=sum(a["eventful"] and b["eventful"]for a,b in pairs),both_exact=sum(a["exact"]is True and b["exact"]is True for a,b in pairs),
                             role_swap_score_equal=sum(a["score_sha"]is not None and a["score_sha"]==b["score_sha"]for a,b in pairs),role_swap_vectors=vm,
                             conflicting_target_alias={field:au.collision(rs,field)for field in VECTORS},winners=[(r["key"],r["target"],r["winner"],r["exact"])for r in rs])
    return dict(status=terminal["status"]if terminal else "PARTIAL",seed=start["seed"],qualified_complete=complete,raw_sha256=file_sha(path),
                rows=nrows,actual_geometry_joins=joined,stock_parity=stock_parity,restored=restores,arm_summary=term,
                dose={" / ".join(map(str,k)): v for k,v in dose.items()},split_summary=out,
                terminal=terminal,limits=["Externally supplied literal grammar, not learned semantic parser","Hidden targets used only in native teacher/evaluation","Held source pair and template jointly shift: no separate held-template vs held-pair attribution","Single seed cannot establish replication","Donor CPU spectral angle/norm control; actual physical dose reported, not assumed equal"])
def main():
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(a.input)
    with a.out.open("x")as f:json.dump(res,f,sort_keys=True,allow_nan=False,indent=2)
    print(json.dumps({k:{x:y[x]for x in ("n","exact","eventful","first_correct","learned_eos","both_exact")}for k,y in res["split_summary"].items()},indent=2))
if __name__=="__main__":main()
