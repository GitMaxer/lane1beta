"""Independent native Q10 receipts, unchanged Q8 chart, held and authority audit."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
P=Path(__file__).resolve().parents[1]/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("q8_reference",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
b=q.base;req,arr,st=b.req,b.arr,b.st
C=q.CONTEXTS+("garden archive","river archive");VERSION="q8-conditional-frame-v1"
def sha(x):return hashlib.sha256(x).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
def key(d):
    k=list(d["address"]);k[0]+="|geometry:"+("octonion-v1"if C.index(d["context"]["literal"])<8 else VERSION)+"|operation:"+d["operation"]+"|event_context:"+d["context"]["literal"];return k
def keys(a,z):return [f"held-{c}-{i}-giver"for c in range(a,z)for i in range(11)]
def ref(a,k,d,i):
    old=np.stack([q.action(a,j)for j in range(8)])
    if i<8:return old[i]
    norm=float(np.linalg.norm(a.astype(np.float64)));Q=[v[:24].astype(np.float64)/norm for v in old]
    for axis in range(8,i+1):
        j=d["pivots"][axis-8]
        if j<8:
            h=hashlib.sha256(canon(k)+b"\0"+VERSION.encode()+bytes((axis,j))).digest()
            v=np.array([1. if h[l]&1 else -1. for l in range(24)])/np.sqrt(24.)
        else:v=np.eye(24)[j-8]
        for _ in range(2):
            for u in Q:v-=float(v@u)*u
        n=float(np.linalg.norm(v));req(n>=.1,"independent pinned frame residual");v/=n;Q.append(v)
    out=np.zeros(64,np.float32);out[:24]=(norm*v).astype(np.float32);return out
def audit(path):
    H=hashlib.sha256();rows=[]
    with path.open("rb")as f:
        for l in f:H.update(l);rows.append(json.loads(l))
    start,t=rows[0],rows[-1];mode=start["regime"];waves=t["waves_per_phase"]
    req(t["status"]=="COMPLETE"and mode==t["regime"]in ("frame10","reuse8")and start["seed"]==t["seed"]and start["geometry_version"]==t["geometry_version"]==VERSION and waves in (1,3),"complete actual Q10 owner")
    cases={x["key"]:x for x in start["cases"]};decl={x["source_id"]:x for x in start["source_declaration"]}
    req(len(cases)==len(decl)==225 and len(start["fact_declaration"])==220 and t["rows"]==110 and t["train_ticks"]==1100*waves,"actual fixture and matched dose")
    charts={};stored={};pending={};row_source={};actual_axes={};trace=set();pairs=set();inv=Counter();early=hashlib.sha256()
    def cleanup(r,train):
        f=r["event_leaf"];sid=r["source"];d=decl[sid]
        req(f["binding"]==mode and f["training"]==train and not f["execution_permitted"],"actual fixed chart mode")
        if not r["source_proposal"]:
            req(not r["authority"] and f["anchor"]is None and f["geometry"]is None,"rejected source has no chart authority");return
        k=d["address"];ctx=d["context"]["literal"];idx=C.index(ctx);a=arr(f["anchor"]);v=arr(f["geometry"]);desc=charts[tuple(k)]
        req(d["source_status"]=="witnessed"and d["operation"]=="partner"and f["stable_key"]==k and f["leaf_key"]==key(d)and desc["anchor_sha"]==sha(a.tobytes())and desc["source_key_sha"]==sha(canon(k)),"exact versioned source and pinned anchor")
        req(f["leaf_receipt"]=="leaf:"+sid+":cue:"+str(d["cue"]["start"]),"exact source occurrence")
        req(data_sha256(torch.from_numpy(a.copy()))==r["anchor_sha"]and data_sha256(torch.from_numpy(v.copy()))==r["actual_q_sha"],"actual typed geometry identity")
        i=idx if mode=="frame10" else idx%8;z=ref(a,k,desc,i)
        if i<8:req(v.tobytes()==z.tobytes(),"existing independent Q8 bytes")
        else:req(np.max(np.abs(v-z))<5e-8,"independent conditional frame")
        req(f["rotated"]==(i!=0),"physical mode")
        inv["valid_geometry"]+=1;inv["first8"if idx<8 else"extra_axes"]+=1
        if r["authority"]:req(r["row"]in f["eligible"],"actual current eligible row")
        if train:
            actual_axes.setdefault(tuple(k),{})[ctx]=v
            selected=torch.from_numpy(stored[r["row"]].copy()) if r["authority"]else torch.nn.functional.normalize(torch.from_numpy(v.copy()),dim=0)
            req(data_sha256(selected)==r["selected_sha"],"actual selected pole bytes")
            pending.setdefault(sid,[]).append(data_sha256(torch.nn.functional.normalize(selected,dim=0)))
    for r in rows:
        stage=r["stage"]
        if stage=="frame_descriptor":
            k=tuple(r["stable_key"]);d=r["descriptor"];req(k not in charts and r["actual_training"]and not r["execution_permitted"]and d["version"]==VERSION and len(d["pivots"])==16 and all(type(x)is int and 0<=x<32 for x in d["pivots"]),"training-only immutable chart descriptor");charts[k]=d
        elif stage=="relation_cleanup":cleanup(r,True)
        elif stage=="panel":
            for e in r["scoped"]:
                if e["stage"]=="relation_cleanup":cleanup(e,False)
        elif stage=="relation_ca3_write":
            sid=r["source"];req(r["q_sha"]in pending.pop(sid,[])and r["key"]==key(decl[sid])and r["stable_key"]==decl[sid]["address"],"actual normalized geometry and row join")
            if sid in row_source:req(row_source[sid]==r["row"]and r["admission"]=="MERGE","same contextual source row")
            else:req(r["row"]not in row_source.values()and r["admission"]=="APPEND","distinct native row");row_source[sid]=r["row"]
            inv["writer"]+=1
        elif stage=="ca3_write":stored[r["selected"]]=arr(r["pole_after"])
        elif stage=="relation_native_trace":
            req(r["event_id"]not in trace and r["row"]==row_source[r["source"]]and r["actual_training_target_ids"]==cases[r["source"]]["response_ids"]+[50256]and r["status"]=="unique"and r["fact_status"]=="QUALIFIED","exact actual source-local acquisition");trace.add(r["event_id"])
        elif stage=="native_pair_credit":
            sid=r["lesson_id"].split("-",2)[2];targets=cases[sid]["response_ids"]+[50256]
            req(r["pair_id"]not in pairs and all(a["pair_id"]==r["pair_id"]and a["target_token_id"]==targets[i]and a["prefix_ids"]==targets[:i]for i,a in enumerate(r["actual"])),"actual native credit pair");pairs.add(r["pair_id"])
        elif stage=="wave_anchor":req(not pending,"all actual geometry joined")
    req(len(charts)==t["descriptor_count"]==len(actual_axes)==11 and all(len(v)==10 for v in actual_axes.values())and len(row_source)==len(stored)==110 and len(trace)==len(pairs)==inv["writer"]==110*waves,"complete actual source chart and row inventory")
    # Independent first-eight preservation, within-anchor orthogonality and global overlap.
    X=np.stack([actual_axes[k][c]for k in sorted(actual_axes)for c in C]).astype(np.float64);X/=np.linalg.norm(X,axis=1,keepdims=True)
    G=X@X.T;i,j=np.triu_indices(110,1);same=i//10==j//10
    same_max=float(np.abs(G[i[same],j[same]]).max());req(same_max<1e-6 if mode=="frame10"else same_max>0.999999,"actual native extra-axis geometry distinction")
    anchors=st(rows,"wave_anchor");train=st(rows,"training");req(len(anchors)==len(train)==5*waves,"actual sequential training inventory")
    for n,(w,a)in enumerate(zip(train,anchors),1):
        p=(n-1)//waves;cursor=p*3+(n-1)%waves+1
        schedule=sorted([k for k,d in decl.items()if cases[k]["split"]=="train"and C.index(d["context"]["literal"])//2==p],key=lambda k:(decl[k]["cue"]["literal"],decl[k]["wrapper"],C.index(decl[k]["context"]["literal"])))
        off=5*cursor%22;schedule=schedule[off:]+schedule[:off]
        req(w["lessons"]==schedule and w["physical_ticks"]==220 and a["clock"]==w["end_tick"]==220*n and a["schedule_cursor"]==cursor,"fixed prospective actual source schedule")
        if p<4:early.update(canon({k:a[k]for k in ("wave","bank","sidecar","descriptors","fact_counts","index_counts")}))
    panels=st(rows,"panel");p={(x["tag"],x["key"]):x for x in panels}
    initial=keys(0,10)if waves==3 else keys(0,1)[:4]
    expected={("stock-initial",k)for k in initial}|{(f"phase-{n}",k)for n in range(1,6)for k in keys(0,2*n)}|{(f"future-{n}",f"held-{c}-0-giver")for n in range(1,5)for c in (2*n,2*n+1)}|{("negative",k)for k,v in cases.items()if v["split"]=="negative"}|{("query-revoked",k)for k in ("held-8-0-giver","held-0-0-giver")}|{("stored-revoked",k)for k in ("held-9-1-giver","held-1-1-giver")}
    req(len(p)==len(panels)and set(p)==expected,"complete native held and negative inventory")
    exact={};denials=0
    for (tag,k),r in p.items():
        a=r["actual"];want=cases[k]["response_ids"]+[50256]
        val=(a["decision_ids"]==want and a["learned_eos"]and a["eventless_decisions"]==0 and a["observed_output"].strip()==cases[k]["response"]) if cases[k]["response"] is not None else None
        req(val==r["exact"],"actual independent complete native speech");exact[tag,k]=bool(val)
        for rk,rc,d in zip(r["ranks"],r["receipts"],a["raw_decisions"]):
            s=b.score(rk);req(rk["eventful"]==rc["eventful"]==d["eventful"],"actual event")
            if rk["eventful"]:req(int(s.argmax())==rk["winner"]==rc["argmax"]==d["argmax"],"independent full vocabulary winner")
        deny=tag.startswith("future-")or tag=="negative"or (tag,k)in (("query-revoked","held-8-0-giver"),("stored-revoked","held-9-1-giver"))
        if deny:
            req(not any(x["stage"]=="relation_selected"and x["authority"]or x["stage"]=="relation_apical"and x["trace_status"]=="unique"for x in r["scoped"]),"future unknown revoked cannot receive source authority");denials+=1
        if tag in ("stock-initial","phase-1","phase-2","phase-3","phase-4","future-1","future-2","future-3","future-4"):
            obj={k:r[k]for k in ("tag","key","actual","ranks","events","receipts","scoped","sidecar_after")}
            for e in obj["scoped"]:
                if e["stage"]=="relation_cleanup":e["event_leaf"]["binding"]="normalized"
            early.update(canon(obj))
    phases=[]
    for n in range(1,6):
        tag=f"phase-{n}";prior=keys(0,2*(n-1));new=keys(2*(n-1),2*n);before=f"phase-{n-1}"
        phases.append(dict(phase=n,prior_exact=sum(exact[before,k]for k in prior),retained=sum(exact[before,k]and exact[tag,k]for k in prior),old_after=sum(exact[tag,k]for k in prior),new_after=sum(exact[tag,k]for k in new),all_after=sum(exact[tag,k]for k in prior+new),possible=len(prior+new),complete_sets=sum(all(exact[tag,f"held-{c}-{i}-giver"]for c in range(2*n))for i in range(11)),per_context=[sum(exact[tag,k]for k in keys(c,c+1))for c in range(2*n)]))
    req(phases==t["phases"]and phases[-1]["all_after"]==t["final_exact"]and phases[-1]["complete_sets"]==t["ten_context_sets"],"independent actual phase metrics")
    return dict(status="INDEPENDENT_Y34_AUDIT_PASS",seed=t["seed"],mode=mode,waves=waves,phases=phases,checks=inv,same_anchor_abs_max=same_max,cross_anchor_abs_max=float(np.abs(G[i[~same],j[~same]]).max()),rank=int(np.linalg.matrix_rank(X)),authority_denials=denials,early_evidence_sha=early.hexdigest(),descriptor_digest=t["descriptor_digest"],raw_sha256=H.hexdigest(),raw_bytes=path.stat().st_size,typed_arrays=sum(b.check_nested(r)for r in rows),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    r=audit(a.raw)
    with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps(r,sort_keys=True))
if __name__=="__main__":main()
