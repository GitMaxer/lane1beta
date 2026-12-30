#!/usr/bin/env python3
"""Independent raw receipt audit and conservative collision/accounting summary."""
from __future__ import annotations
import argparse,base64,collections,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
from source_panel import parse

EOS=50256
def req(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def unpack(t):
    if t is None:return None
    b=base64.b64decode(t["b64"],validate=True)
    req(sha(b)==t["sha256"],"tensor receipt hash mismatch")
    v=np.frombuffer(b,dtype=np.dtype(t["dtype"]))
    req(v.size==math.prod(t["shape"]) and np.isfinite(v).all(),"tensor receipt shape/finite mismatch")
    return v.reshape(t["shape"]).astype(np.float64)
def score(r):
    b=base64.b64decode(r["score_f32_b64"],validate=True)
    req(sha(b)==r["score_f32_sha256"],"actual full-vocab score bytes hash")
    a=np.frombuffer(b,dtype="<f4")
    req(a.shape==(50257,) and np.isfinite(a).all() and r["full_vocabulary_count"]==50257,"actual full vocab")
    if r["eventful"]:req(int(a.argmax())==r["winner"],"actual native winner mismatch")
    return a
def receipt_geometry(geom,events,source,mode):
    if not geom:return None
    beg=[x for x in geom if x["stage"]=="hmce_begin"]
    sel=[x for x in geom if x["stage"]=="hmce_selected"]
    cl=[x for x in geom if x["stage"]=="hmce_cleanup"]
    native=[x for x in events if x["stage"]=="ca3_cleanup"]
    req(len(beg)==len(sel)==1 and len(cl)==len(native)==sel[0]["cleanup_calls"],"geometry/native cleanup cardinality")
    b,s=beg[0],sel[0]
    req(b["raw_sha"]==source["raw_sha"] and b["source"]==source["source_id"] and s["source"]==b["source"],"literal source witness join")
    f=parse(source["raw"].encode())
    req(b["grammar_parsed"]==(f is not None),"grammar witness parity")
    if mode!="stock" and f is not None:
        g=b["geometry"]
        req(g and len(g["identities"])==len(g["receipts"])==2 and all(r["model_sha"]==g["model_sha"]for r in g["receipts"]),"both immutable source participant receipts")
        for a,p in zip(g["identities"],f.participants):
            req(a["literal"]==f.raw[p.identity.start:p.identity.end].decode() and a["role_literal"]==f.raw[p.role_marker.start:p.role_marker.end].decode(),"actual source span receipt")
        unpack(g["joint_direction"])
    else:req(b["geometry"] is None,"unparsed/stock candidate transformation")
    for x,y in zip(cl,native):
        v=unpack(x["raw"]);z=unpack(x["actual"]);p=unpack(x["selected"])
        req(v.shape==z.shape==p.shape==(64,), "64D boundary")
        req(x["raw"]["sha256"]==y["q"]["sha256"] and x["selected"]["sha256"]==y["pole"]["sha256"] and x["top_index"]==y["top_index"],"actual cleanup wrapper/native observer join")
        if mode=="stock" or mode.startswith("post_") or f is None:
            req(np.array_equal(v,z),"stock/unparsed or post-only cleanup query changed")
        else:
            cos=float((v@z)/(np.linalg.norm(v)*np.linalg.norm(z)))
            req(abs(np.linalg.norm(z)/np.linalg.norm(v)-1)<2e-6 and abs(cos-math.cos(.35))<2e-6,"actual matched angle/norm")
    post=s.get("post_transport")
    if mode.startswith("post_"):
        if post is not None:
            v,z=unpack(post["base"]),unpack(post["actual"])
            req(f is not None and len(s["poles"])==1 and post["native_indices"]==s["indices"] and post["resonances"]==s["resonances"],"actual selected row unchanged")
            req(any(x["selected"]["sha256"]==post["base"]["sha256"]for x in cl),"post base not from actual stock cleanup")
            req(s["selected_query"]["sha256"]==post["actual"]["sha256"]==s["poles"][0]["sha256"],"actual post route returned vector")
            pr=[x for x in events if x["stage"]=="preparation"]
            req(len(pr)==1 and pr[0]["q"]["sha256"]==post["actual"]["sha256"] and pr[0]["poles"][0]["sha256"]==post["actual"]["sha256"],"same actual post-cleanup cue at physical prep")
            cos=float((v@z)/(np.linalg.norm(v)*np.linalg.norm(z)))
            req(abs(np.linalg.norm(z)/np.linalg.norm(v)-1)<2e-6 and abs(cos-math.cos(.35))<2e-6,"matched post-cleanup angle/norm")
        else:req(f is None or len(s["poles"])!=1,"unexplained post candidate abstention")
    else:req(post is None,"unexpected post transport")
    if cl:
        return dict(raw=cl[0]["raw"],actual=cl[0]["actual"],selected=s["selected_query"],indices=s["indices"],n_cleanup=len(cl),post_base=post["base"]if post else None,post_actual=post["actual"]if post else None)
    return dict(raw=None,actual=None,selected=s["selected_query"],indices=s["indices"],n_cleanup=0,post_base=None,post_actual=None)
def collision(records,key):
    rs=[(r["key"],r["target"],r[key])for r in records if r["target"]is not None and r[key]is not None]
    pairs=0;exact=0;near=0;co=[]
    for i,(_,a,x)in enumerate(rs):
        for _,b,y in rs[:i]:
            if a==b:continue
            u,v=unpack(x),unpack(y)
            if np.linalg.norm(u)==0 or np.linalg.norm(v)==0:continue
            pairs+=1;exact+=x["sha256"]==y["sha256"]
            c=float((u.reshape(-1)@v.reshape(-1))/(np.linalg.norm(u)*np.linalg.norm(v)))
            near+=c>=.985;co.append(c)
    return dict(valid=len(rs),opposing_target_pairs=pairs,exact_collision_pairs=exact,near_cosine_ge_985_pairs=near,median_cosine=float(np.median(co))if co else None,max_cosine=float(max(co))if co else None)
def paired_semantics(records):
    # Source-key inventory is from prospective fixture, not labels inferred
    # from score winners. Pairs are kept separate from arbitrary collisions.
    by={}
    for r in records:
        parts=r["key"].split("-")
        if len(parts)==6 and parts[1] in ("train","heldout"):
            p,sp,i,o,role,t=parts
            by[(p,sp,i,o,role,t)]=r
    out={}
    for kind in ("query_role_swap","participant_order_swap","paraphrase"):
        pairs=[]
        for k,r in by.items():
            p,sp,i,o,role,t=k
            if kind=="query_role_swap":
                if role!="sender":continue
                q=(p,sp,i,o,"recipient",t)
            elif kind=="participant_order_swap":
                if o!="0":continue
                q=(p,sp,i,"1",role,t)
            else:
                if t!="0":continue
                q=(p,sp,i,o,role,"1")
            z=by.get(q)
            if z is None:continue
            req((r["target"]==z["target"])==(kind=="paraphrase"),"unexpected source pair target contract")
            pair=dict(keys=[r["key"],z["key"]],both_exact=r["exact"]is True and z["exact"]is True,first_score_equal=r["first_score"]==z["first_score"],vectors={})
            for f in ("raw","actual","post_base","post_actual","selected","presented","spikes","mesh","read"):
                if r[f]is None or z[f]is None:continue
                x,y=unpack(r[f]).reshape(-1),unpack(z[f]).reshape(-1)
                if np.linalg.norm(x)==0 or np.linalg.norm(y)==0:continue
                pair["vectors"][f]=dict(equal=r[f]["sha256"]==z[f]["sha256"],cosine=float((x@y)/(np.linalg.norm(x)*np.linalg.norm(y))))
            pairs.append(pair)
        out[kind]=dict(n=len(pairs),both_exact=sum(x["both_exact"]for x in pairs),score_hash_equal=sum(x["first_score_equal"]for x in pairs),
                       vectors={f:dict(n=len(v),equal=sum(q["equal"]for q in v),median_cos=float(np.median([q["cosine"]for q in v])))for f in("raw","actual","post_base","post_actual","selected","presented","spikes","mesh","read")if(v:=[x["vectors"][f]for x in pairs if f in x["vectors"]])})
    return out

def iter_receipts(path):
    path=Path(path)
    if path.name.endswith(".index.json"):
        idx=json.loads(path.read_text());total=hashlib.sha256();n=0;size=0
        for part in idx["parts"]:
            p=path.parent/part["file"]
            req(p.is_file()and p.stat().st_size==part["bytes"],"complete archive part")
            with p.open("rb")as f:req(hashlib.file_digest(f,"sha256").hexdigest()==part["sha256"],"archive part hash")
            pn=0;ps=0
            with gzip.open(p,"rb")as f:
                for line in f:
                    req(line.endswith(b"\n"),"complete archive JSONL row")
                    total.update(line);n+=1;size+=len(line);pn+=1;ps+=len(line);yield json.loads(line)
            req(pn==part["lines"] and ps==part["raw_bytes"],"archive part line/byte counts")
        req(n==idx["lines"] and size==idx["raw_bytes"] and total.hexdigest()==idx["raw_sha256"],"full exact concatenated archive digest")
    else:
        op=gzip.open if str(path).endswith(".gz")else open
        with op(path,"rb")as f:
            for line in f:
                if line.strip():yield json.loads(line)

def run(path):
    rows=iter_receipts(path);start=next(rows,None)
    req(start is not None and start["stage"]=="start","native start receipt")
    row_count=1;last_status=start.get("status")
    source={x["source"]:dict(x,source_id=x["source"]) for x in start["sources"]};cases={x["key"]:x for x in start["cases"]}
    req(len(source)==len(cases)==51 and all(sha(s["raw"].encode())==s["raw_sha"]for s in source.values()),"exact source inventory")
    req(len({tuple(x["prompt_ids"])for x in cases.values()})==51,"raw input BPE collision")
    req(start["runtime"]=="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71","exact runtime")
    groups=collections.defaultdict(list);dose=collections.defaultdict(dict);writer=collections.defaultdict(list);train=collections.defaultdict(list);source_open={};joined=0;panels={};arm_terms=[];restore=0;score_count=0;phys_ticks=0;free_spikes=0.;prep_spikes=0.;ca3=collections.defaultdict(list);train_query={};wave_sources={};atlas_fits={};full_train_frames=collections.defaultdict(list);full_train_summaries={}
    for r in rows:
        row_count+=1;last_status=r.get("status")
        st=r["stage"];arm=(r.get("order"),r.get("arm"))
        if st=="panel":
            scores=[score(q)for q in r["ranks"]];score_count+=len(scores)
            phys=[e for e in r["events"]if e["stage"]=="physical"]
            ticks=int(r["actual"]["physical_ticks"])
            req(len(phys)==ticks and (not phys or all(y["tick"]==x["tick"]+1 for x,y in zip(phys,phys[1:]))),"actual consecutive free physical frame receipts")
            ps=sum(float(np.abs(unpack(e["spikes"])).sum())for e in phys if e["spikes"] is not None)
            free_spikes+=ps;phys_ticks+=ticks
            g=receipt_geometry(r["geometry"],r["events"],source[r["key"]],r["mode"])
            if g is not None:
                joined+=1
                d=next((x for x in r["events"]if x["stage"]=="decoder_component" and x["pos"]==0),None)
                target=(r["expected"]or[None])[0]
                first=r["ranks"][0]if r["ranks"]else None
                first_eventful=bool(first and first["eventful"])
                content_winner=int(scores[0][:EOS].argmax())if first_eventful else None
                physical_first=[x for x in phys if x["position"]==0 and not x["prep"]]
                last=physical_first[-1]if physical_first else None
                rec=dict(key=r["key"],target=target,exact=r["exact"],split=r["split"],raw=g["raw"],actual=g["actual"],selected=g["selected"],indices=g["indices"],post_base=g["post_base"],post_actual=g["post_actual"],
                         presented=d["presented"]if d else None,read=d["read"]if d else None,spikes=last["spikes"]if last else None,mesh=last["mesh"]if last else None,first_score=r["ranks"][0]["score_f32_sha256"]if r["ranks"]else None,first_eventful=first_eventful,content_winner=content_winner,first_target_EOS_margin=float(scores[0][target]-scores[0][EOS])if first_eventful and target is not None else None,first_winner=r["ranks"][0]["winner"]if r["ranks"]and r["ranks"][0]["eventful"]else None,premature_eos=bool(target is not None and r["ranks"] and r["ranks"][0]["eventful"] and r["ranks"][0]["winner"]==EOS),free_ticks=ticks,spike_count_proxy=ps,correct_prefix_EOS=bool(target is not None and len(r["ranks"])>=2 and r["ranks"][0]["eventful"] and r["ranks"][0]["winner"]==target and r["ranks"][1]["eventful"] and r["ranks"][1]["prefix"]==[target] and r["ranks"][1]["winner"]==EOS))
                groups[(r.get("order"),r["mode"],r["tag"])].append(rec)
                panels[(r.get("order"),r["mode"],r["tag"],r["key"])]=rec
        elif st in ("hmce_begin","hmce_cleanup","hmce_selected") and "wave" in r:
            k=(*arm,r["wave"])
            if st=="hmce_begin":
                req(k not in source_open,"overlapping actual training sources")
                source_open[k]=[r]
            else:
                req(k in source_open,"unjoined actual training geometry")
                source_open[k].append(r)
        elif st=="train_query":
            k=(*arm,r["wave"]);g=source_open.pop(k,None)
            req(g and g[-1]["stage"]=="hmce_selected","training source geometry incomplete")
            receipt_geometry(g,r["events"],source[r["key"]],r["hmce_mode"]);joined+=1
            req(g[-1]["selected_query"]["sha256"]==r["q"]["sha256"],"actual selected geometry to native train query join")
            train_query[(*k,r["lesson"])]=r
            prep_spikes+=sum(float(np.abs(unpack(x["spikes"])).sum())for x in r["events"]if x["stage"]=="physical" and x["spikes"]is not None)
        elif st=="ca3_write":
            k=(*arm,r["wave"]);c=cases[r["key"]]
            req(list(r["response_content_ids"])==list(c["response_ids"]) and c["split"]=="train","actual native CA3 teacher source join")
            for z in ("q","pole_after","sdr_after"):unpack(r[z])
            qrec=train_query[(*k,r["lesson"])]
            poles=[unpack(z)for z in qrec["poles"]]
            if len(poles)==1:q=unpack(qrec["q"])
            else:q=np.stack([z/np.linalg.norm(z)for z in poles]).sum(0)
            q=q/np.linalg.norm(q)
            req(np.max(np.abs(q-unpack(r["q"])))<2e-6,"actual memory query to native CA3 writer join")
            ca3[k].append(r)
        elif st=="wave_source_summary":wave_sources[(*arm,r["wave"])]=r
        elif st=="atlas_fit":atlas_fits[r["order"]]=r["summary"]["parameters"]
        elif st=="hmce_train_physical":full_train_frames[(*arm,r["wave"])].append(r)
        elif st=="hmce_train_physical_summary":full_train_summaries[(*arm,r["wave"])]=r
        elif st=="writer":writer[(*arm,r["wave"])].append(r["receipt"])
        elif st=="training":train[(*arm,r["wave"])].append(r)
        elif st=="dose_summary":dose[(*arm,r["wave"])]=r
        elif st=="arm_terminal":arm_terms.append(r)
        elif st=="arm_restored":
            req(r["owner"]==start["owner"] and r["W"]==start["W"] and r["clock"]==0,"exact pristine arm restore")
            restore+=1
    req(not source_open,"incomplete training source observer")
    for k,d in dose.items():
        w=writer[k];t=train[k]
        req(len(w)==2*d["lessons"] and len(t)==1 and t[0]["physical_ticks"]==d["physical_ticks"] and sum(bool(x["scored"])for x in w)==d["scored"],"exact teacher position and tick accounting")
        req(abs(sum(float(x["w_applied"])for x in w)-d["W_applied"])<1e-6,"actual W dose mismatch")
        req(len(ca3[k])==d["lessons"],"actual native CA3 writer inventory")
    metrics={}
    for k,rs in groups.items():
        label="/".join(str(v) for v in k)
        metrics[label]=dict(rows=len(rs),actual_source_transform_calls=sum(1 for r in rs if r["raw"]is not None and r["actual"]["sha256"]!=r["raw"]["sha256"]),actual_post_transport_calls=sum(r["post_actual"]is not None for r in rs),
             conflicting_targets={q:collision(rs,q)for q in("raw","actual","post_base","post_actual","selected","presented","spikes","mesh","read")}, paired_semantics=paired_semantics(rs),
             unique_score_hashes=len({r["first_score"]for r in rs}),opposing_target_score_exact=sum(a["first_score"]==b["first_score"] and a["target"]is not None and b["target"]is not None and a["target"]!=b["target"]for i,a in enumerate(rs)for b in rs[:i]),first_eventful=sum(r["first_eventful"]for r in rs),correct_prefix_EOS=sum(r["correct_prefix_EOS"]for r in rs),content_rank1_without_EOS=sum(r["target"]is not None and r["target"]==r["content_winner"]for r in rs),EOS_only_error=sum(r["premature_eos"] and r["target"]==r["content_winner"]for r in rs),median_target_EOS_margin=float(np.median(v))if(v:=[r["first_target_EOS_margin"]for r in rs if r["first_target_EOS_margin"]is not None])else None,premature_EOS=sum(r["premature_eos"]for r in rs),
             free_ticks=sum(r["free_ticks"]for r in rs),spike_count_proxy=sum(r["spike_count_proxy"]for r in rs))
    compare={}
    for order in start["orders"]:
        ks=[k for k in panels if k[:3]==(order,"stock","pre-first")]
        for mode in start["mode_list"]:
            if mode=="stock":continue
            c=collections.Counter()
            for k in ks:
                x=panels[k];y=panels.get((order,mode,"pre-first",k[-1]))
                if y is None:continue
                c["paired"]+=1
                for field in ("raw","actual","post_base","post_actual","selected","presented","spikes","mesh","read"):
                    if x[field]is not None and y[field]is not None:c[field+"_changed"]+=x[field]["sha256"]!=y[field]["sha256"]
                c["first_score_changed"]+=x["first_score"]!=y["first_score"]
            compare[f"{order}/{mode}"]=dict(c)
    ca3summary={}
    for k,rs in ca3.items():
        by=collections.defaultdict(set)
        for w in rs:by[w["selected"]].add(tuple(w["response_content_ids"]))
        sr=wave_sources.get(k,{})
        ca3summary["/".join(str(v)for v in k)]=dict(writes=len(rs),new=sum(x["n_after"]>x["n_before"]for x in rs),merged=sum(x["n_after"]==x["n_before"]for x in rs),last_rows=rs[-1]["n_after"],selected_rows=sorted({x["selected"]for x in rs}),rows_with_conflicting_teacher_labels=sum(len(v)>1 for v in by.values()),native_trace_statuses=dict(collections.Counter(sr.get("trace_statuses",[]))))
    # Final source-row conflict inventory across actual native train writes;
    # most recent selected row by source, not a detached assigned row.
    ca3final={}
    arm_writes=collections.defaultdict(list)
    for k,rs in ca3.items():arm_writes[k[:2]].extend(rs)
    for k,rs in arm_writes.items():
        by=collections.defaultdict(set);latest={}
        for w in rs:
            by[w["selected"]].add(tuple(w["response_content_ids"]));latest[w["key"]]=w
        role_pairs=0;role_collisions=0;orientation_pairs=0;orientation_collisions=0
        for key,w in latest.items():
            p=key.split("-")
            if len(p)==6 and p[4]=="sender":
                other="-".join(p[:4]+["recipient",p[5]])
                if other in latest:role_pairs+=1;role_collisions+=w["selected"]==latest[other]["selected"]
            if len(p)==6 and p[3]=="0":
                other="-".join(p[:3]+["1"]+p[4:])
                if other in latest:orientation_pairs+=1;orientation_collisions+=w["selected"]==latest[other]["selected"]
        ca3final["/".join(str(v)for v in k)]=dict(actual_writes=len(rs),rows_seen=len(by),rows_with_conflicting_teacher_labels=sum(len(v)>1 for v in by.values()),latest_same_event_opposing_role_pairs=role_pairs,latest_same_row=role_collisions,latest_opposing_participant_orientation_pairs=orientation_pairs,latest_orientation_same_row=orientation_collisions)
    retention={}
    for order in start["orders"]:
        for mode in start["mode_list"]:
            a=groups.get((order,mode,"post-first"),[]);b=groups.get((order,mode,"retention-first"),[])
            if not a or not b:continue
            q={r["key"]:r for r in b};rs=[(r,q[r["key"]])for r in a if r["key"]in q]
            retention[f"{order}/{mode}"]={}
            for sp0 in ("train","heldout","all"):
                z=[(r,s)for r,s in rs if sp0=="all"or r["split"]==sp0]
                retention[f"{order}/{mode}"][sp0]=dict(n=len(z),prior_exact=sum(r["exact"]is True for r,s in z),retained=sum(r["exact"]is True and s["exact"]is True for r,s in z),lost=sum(r["exact"]is True and s["exact"]is not True for r,s in z),newly_exact=sum(r["exact"]is not True and s["exact"]is True for r,s in z))
    actual_full_train={}
    for k,d in full_train_summaries.items():
        fr=full_train_frames[k];t=train[k]
        req(len(fr)==d["physical_ticks"]==t[0]["physical_ticks"]and all(y["tick"]==x["tick"]+1 for x,y in zip(fr,fr[1:])),"complete training physical frames")
        spikes=sum(float(np.abs(unpack(x["spikes"])).sum())for x in fr if x["spikes"]is not None)
        req(abs(spikes-d["spike_count_proxy"])<1e-6,"actual full wave spike proxy")
        counts=collections.Counter(x["phase"]for x in fr);spike_phase=collections.defaultdict(float)
        for x in fr:spike_phase[x["phase"]]+=float(np.abs(unpack(x["spikes"])).sum())if x["spikes"]is not None else 0.
        req(dict(counts)==d["phase_counts"] and all(abs(v-d["phase_spike_proxy"][q])<1e-6 for q,v in spike_phase.items()),"full training phase dose")
        req(fr[0]["before"]==t[0]["start_tick"] and fr[-1]["tick"]==t[0]["end_tick"],"full training clock bounds")
        bytick={x["tick"]:x for x in fr};nw=0;np0=0
        for wr in writer[k]:
            phase="ONSET"if wr["position"]==0 else"STOP"
            lesson=int(wr["lesson_id"].split("-")[1])
            actual_ticks=wr["ticks"]
            for tick in actual_ticks:
                rr=bytick[tick]
                req(rr["phase"]==phase and rr["position"]==wr["position"] and rr["lesson"]==lesson,"actual teacher writer physical frame join");nw+=1
        for lesson in range(dose[k]["lessons"]):
            qq=train_query[(*k,lesson)]
            for x in qq["events"]:
                if x["stage"]!="physical":continue
                rr=bytick[x["tick"]]
                req(rr["phase"]=="PREP"and rr["lesson"]==lesson and all(rr[q]==x[q]for q in ("input","active","weights","spikes","mesh","winner","final","router")),"independent actual preparation frame byte parity");np0+=1
        req(nw==counts.get("ONSET",0)+counts.get("STOP",0)and np0==counts.get("PREP",0),"all writer/prep physical frame coverage")
        actual_full_train["/".join(str(v)for v in k)]=dict(ticks=len(fr),spikes=spikes,phase_counts=d["phase_counts"],phase_spike_proxy=d["phase_spike_proxy"],teacher_tick_joins=nw,prep_tick_joins=np0)
    return dict(status=last_status,mechanical=start["mechanical"],seed=start["seed"],rows=row_count,actual_geometry_native_joins=joined,score_receipts=score_count,actual_free_physical_ticks=phys_ticks,free_spike_count_proxy=free_spikes,train_prep_spike_count_proxy=prep_spikes,
      restored_arms=restore,arm_terminals=arm_terms,dose={str(k):d for k,d in dose.items()},ca3_writes=ca3summary,ca3_final_collisions=ca3final,metrics=metrics,initial_causal_join=compare,atlas_parameters=atlas_fits,retention_pairs=retention,actual_full_train_physical=actual_full_train,
      limits=["geometry parser externally supplied literal grammar, not learned semantics","spike count is only proxy, not measured energy","mechanical preflight not acquisition efficacy","actual dose differences reported, not assumed equal"])
def main():
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    d=run(a.input);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in d.items()if k in ("status","seed","rows","actual_geometry_native_joins","score_receipts","actual_free_physical_ticks","restored_arms","initial_causal_join")},indent=2))
if __name__=="__main__":main()
