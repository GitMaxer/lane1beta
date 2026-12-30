#!/usr/bin/env python3
"""V22 independent streamed raw audit of mirrored distinct hidden same-identity role facts."""
from __future__ import annotations
import argparse,base64,collections,gzip,hashlib,json,math,struct
import numpy as np
from ast import literal_eval
from pathlib import Path
import audit_g11 as donor

MAPS=("M0","M1")
MODES=("source_cue","common_cue_sham")
ARMS=tuple(f"{m}-{v}"for m in MAPS for v in MODES)
STRATA=("train","pair_only","grammar_only","both")
VECTORS=("raw_query","actual_ca3_q","ca3_sdr","selected_q","pole","presented","physical_input","physical_spikes","mesh","read")
def req(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def unpack_any(x):
    b=base64.b64decode(x["b64"],validate=True)
    req(sha(b)==x["sha256"],"actual tensor bytes hash")
    a=np.frombuffer(b,dtype=np.dtype(x["dtype"]))
    req(a.size==math.prod(x["shape"]) and np.isfinite(a).all(),"actual finite tensor shape")
    return a.astype(np.float64).reshape(-1).tolist()
def decode_bpe(vocab_path):
    raw=vocab_path.read_bytes();req(sha(raw)=="196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783","exact public BPE vocabulary")
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256));cs=bs[:];n=0
    for b in range(256):
        if b not in bs:bs.append(b);cs.append(256+n);n+=1
    decoder={chr(c):b for b,c in zip(bs,cs)}
    return {i:bytes(decoder[c]for c in t)for t,i in json.loads(raw).items()}
def anchor_sha(key):
    b=hashlib.sha256(json.dumps(key,separators=(",",":"),ensure_ascii=True).encode()).digest()
    vals=[((2*((z>>(7-j))&1)-1)/8)for z in b[:8]for j in range(8)]
    return sha(struct.pack("<64d",*vals))
def verify_witness(key,w,c,pre,dec):
    req(w==pre["source_witness"],"exact preregistered source witness changed")
    raw=c["prompt"].encode();ids=c["prompt_ids"];pieces=[dec[i]for i in ids]
    req(b"".join(pieces)==b" "+raw and w["raw_sha"]==sha(raw),"exact actual literal source bytes")
    interval=[];n=0
    for i,b in enumerate(pieces):interval.append((n,n+len(b),i,ids[i]));n+=len(b)
    def span(z):
        a,b=z["span"];req(0<=a<b<=len(raw)and raw[a:b].decode()==z["literal"],"literal span actual raw bytes")
        h=[(i,t)for x,y,i,t in interval if x<b+1 and y>a+1]
        req(z["sites"]==[i for i,t in h]and z["ids"]==[t for i,t in h],"literal source BPE span join")
    req(len(w["participants"])==2 and {p["role"]for p in w["participants"]}=={"sender","recipient"},"both exact observed participants")
    for p in w["participants"]:
        span(p["reference"]);span(p["role_marker"])
    span(w["query"]);span(w["context"]);span(w)
    selected=next(p for p in w["participants"]if p["role"]==w["query"]["literal"])
    req(w["role"]==w["query"]["literal"]==c["role"] and w["literal"]==selected["reference"]["literal"]and w["key"]==["observed_badge_role",w["role"],w["literal"]],"actual observed requested role/reference key")
    req(w["authority"]=="literal_supplied_grammar_only_no_teacher","source fact authority")
def audit(path,preflight,vocab):
    design=json.loads(preflight.read_text());req(design["seed"]==4073 and not design["owner_allocated"] and design["all_hidden_badges_absent_raw_BPE"],"exact prospective owner-free source panel")
    expected_by_mapping={m:{r["key"]:r for r in design["source_inventory_by_mapping"][m]}for m in MAPS};dec=decode_bpe(vocab)
    op=gzip.open if path.suffix==".gz"else open;h=hashlib.sha256();n=0;start=None;terminal=None
    checks=collections.defaultdict(collections.Counter);groups=collections.defaultdict(dict);tr=collections.defaultdict(lambda:collections.defaultdict(list));restores={};arms={};parity={};errors=[]
    angle_stats=collections.defaultdict(lambda:[[],[]])
    with op(path,"rb")as f:
        for l in f:
            if not l.strip():continue
            h.update(l);n+=1;r=json.loads(l);st=r["stage"];arm=r.get("arm")
            if n==1:
                req(st=="start","missing exact native start");start=r
                req(start["seed"]==4073 and tuple(start["arms"])==ARMS and start["runtime"]==design["runtime"]and start["pins"]==design["pins"],"exact protocol/runtime/pins")
                cases_by_mapping={m:{x["key"]:x for x in start["cases_by_mapping"][m]}for m in MAPS}
                ws={x["source"]:x for x in start["source_witnesses"]}
                for mapping in MAPS:
                    cases=cases_by_mapping[mapping];expected=expected_by_mapping[mapping]
                    req(set(cases)==set(expected)and len(cases)==34 and set(ws)==set(cases),"exact 34-source mirror inventory")
                    labels={i for c in cases.values()for i in c["response_ids"]}
                    for key,c in cases.items():
                        p=expected[key]
                        for q in ("key","prompt","response","split","stratum","role","reference","mapping","variant","pair","prompt_ids","response_ids"):req(c[q]==p[q],"exact frozen source/teacher mirror split")
                        req(not(set(c["prompt_ids"])&labels),"hidden response in actual BPE")
                        req(ws[key]["prompt_ids"]==c["prompt_ids"],"actual owner source BPE")
                        verify_witness(key,ws[key]["source_witness"],c,p,dec)
                req(all(cases_by_mapping["M0"][k]["prompt_ids"]==cases_by_mapping["M1"][k]["prompt_ids"]and cases_by_mapping["M0"][k]["prompt"]==cases_by_mapping["M1"][k]["prompt"]for k in ws),"same actual mirror source bytes")
                continue
            if arm in ARMS:
                mapping=arm.split("-",1)[0];cases=cases_by_mapping[mapping];expected=expected_by_mapping[mapping]
            def check(e,arm,ekey=None):
                st=e["stage"];ch=checks[arm]
                if st=="hmce_begin":
                    key=e["source"];c=cases[key];p=expected[key]
                    req(e["prompt_ids"]==c["prompt_ids"]and e["raw_sha"]==p["raw_sha"]and e["split"]==c["split"],"actual literal source join")
                    verify_witness(key,e["source_witness"],c,p,dec)
                    req(not e["train"]or c["split"]=="train","held/unknown teacher leak")
                    if ekey is not None:req(ekey==key,"actual panel source mismatch")
                    ch["actual_source_witness"]+=1
                elif st=="source_transport":
                    key=e["source"];req(key in cases,"unregistered observed source")
                    x,y=donor.decode(e["input"],64),donor.decode(e["delivered"],64)
                    if e["status"]=="transported":
                        c=donor.cosine(x,y);req(c is not None,"actual nonzero transport")
                        a=math.acos(max(-1,min(1,c)));ne=abs(donor.norm(y)/donor.norm(x)-1)
                        req(abs(a-.35)<2e-6 and ne<2e-6,"actual matched angle/norm")
                        expected_key=expected[key]["source_witness"]["key"]if arm.endswith("-source_cue")else ["observed_color_role_only","all_sources"]
                        req(e["anchor_sha"]==anchor_sha(expected_key),"exact source-only/common-sham angle anchor")
                        angle_stats[arm][0].append(a);angle_stats[arm][1].append(ne)
                    else:req(x==y,"stock/zero source geometry unchanged")
                    ch["source_transport"]+=1
                elif st=="relation_read":
                    req(e["source"]in cases,"unregistered actual source")
                    ch["relation_reads"]+=1
                    if arm!="stock":
                        ch["foreign_fallback"]+=bool(e["fallback"])
                        if e["fallback"]:errors.append(dict(arm=arm,key=e["source"],error="foreign_global_read_fallback"))
                        if e["eligible"]==0:
                            ch["empty_eligible_refusals"]+=1
                            if not(e.get("empty_source_bank")and e["selected"]==-1 and not e["fallback"]):
                                errors.append(dict(arm=arm,key=e["source"],error="empty_eligible_not_refused"))
                elif st=="relation_write":
                    key=e["source"];c=cases[key]
                    k=tuple(expected[key]["source_witness"]["key"])
                    req(c["split"]=="train"and literal_eval(e["source_key"])==k and literal_eval(e["route_key"])==k and e["raw_sha"]==expected[key]["raw_sha"],"actual observed typed role/ref source write")
                    ch["typed_source_key_writes"]+=1;tr[arm]["relation_write"].append(e)
                elif st=="actual_apical_context":
                    ch["apical_contexts"]+=1
                    if arm!="stock":
                        ch["apical_refusals"]+=e["row"] is None
                        if e["row"] is not None and e["reason"]!="native_selected_source_row":
                            errors.append(dict(arm=arm,key=ekey,error="foreign_apical_context",reason=e["reason"]))
                elif st=="selected_provenance":
                    ch["selected_witness"]+=1
                    if ekey is not None:req(e["source_sha"]==expected[ekey]["raw_sha"],"actual selected source SHA")
            if st=="panel":
                req(arm in ARMS,"exact arm");c=cases[r["key"]]
                if r["tag"]!="stock-bare":req(sum(e["stage"]=="hmce_begin"for e in r["geometry"])==1,"one actual panel source")
                want=list(c["response_ids"])+[50256] if c["response"] is not None else None
                req(r["expected"]==want,"actual expected response outside routing")
                score_n,m=donor.check_scores(r)
                pa=[e for e in r["events"]if e["stage"]=="physical"]
                req(len(pa)==r["actual"]["physical_ticks"] and (not pa or all(y["tick"]==x["tick"]+1 for x,y in zip(pa,pa[1:]))),"actual consecutive physical frames")
                for e in r["geometry"]:check(e,arm,r["key"])
                first=r["ranks"][0]if r["ranks"]else None;first_event=bool(first and first["eventful"])
                qraw=next((x for x in r["events"]if x["stage"]=="raw_query"),None)
                ca3=[x for x in r["events"]if x["stage"]=="ca3_cleanup"]
                sel=next((x for x in r["events"]if x["stage"]=="selected_query"),None)
                read=next((x for x in r["events"]if x["stage"]=="decoder_component"and x["pos"]==0),None)
                pp=[x for x in pa if x["position"]==0 and not x["prep"]]
                last=pp[-1]if pp else None
                chosen=ca3[-1]if ca3 else None
                selected=[e for e in r["geometry"]if e["stage"]=="selected_provenance"]
                contexts=[e for e in r["geometry"]if e["stage"]=="actual_apical_context"]
                cues=[e for e in r["geometry"]if e["stage"]=="actual_apical_cue"and e["position"]==0]
                valid=[e for e in selected if e["actual_selected"]is not None and e["actual_selected"]>=0]
                if arm!="stock" and r["tag"]!="stock-bare":
                    actual_rows={e["actual_selected"]for e in valid}
                    for e in contexts:
                        if e["row"] is not None and e["row"]not in actual_rows:errors.append(dict(arm=arm,key=r["key"],error="apical_row_missing_source_witness"))
                    for e in valid:
                        j=[z for z in ca3 if z["top_index"]==e["actual_selected"]and z["pole"]["sha256"]==e["pole_sha"]]
                        if not j:errors.append(dict(arm=arm,key=r["key"],error="selected_witness_without_actual_CA3"))
                        else:chosen=j[-1]
                    for e in cues:
                        if e["cue"]is not None and not any(z["actual_selected"]==e["row"]and z["pole_sha"]==e["cue"]["sha256"]for z in valid):
                            errors.append(dict(arm=arm,key=r["key"],error="pos0_cue_missing_actual_source_row"))
                if c["response"] is None and arm!="stock":
                    req(any(e["stage"]=="relation_read"and e.get("empty_source_bank")and e["selected"]==-1 and not e["fallback"]for e in r["geometry"]),"unknown eligible bank refusal")
                    req(contexts and all(e["row"]is None for e in contexts),"unknown no foreign apical")
                item=dict(key=r["key"],target=want[0]if want else None,exact=r["exact"],eventful=first_event,winner=first["winner"]if first_event else None,
                          learned_eos=bool(r["actual"]["learned_eos"]),eventless_decisions=r["actual"]["eventless_decisions"],physical_ticks=len(pa),score_arrays=score_n,
                          score_eventful=sum(x["eventful"]for x in r["ranks"]),score_sha=first["score_f32_sha256"]if first_event else None,
                          min_margin=min(m)if m else None,decision_ids=r["actual"]["decision_ids"],owner=r["owner_after"],W=r["W_after"],side=r["sidecar_after"],
                          raw_query=qraw["vector"]if qraw else None,actual_ca3_q=chosen["q"]if chosen else None,ca3_sdr=chosen["sdr"]if chosen else None,
                          selected_q=sel["q"]if sel else None,pole=chosen["pole"]if chosen else None,presented=read["presented"]if read else None,read=read["read"]if read else None,
                          physical_input=last["input"]if last else None,physical_spikes=last["spikes"]if last else None,mesh=last["mesh"]if last else None,
                          physical_hashes=[sha(json.dumps(x,sort_keys=True,separators=(",",":")).encode())for x in pa],
                          mirror_pre_hash=sha(json.dumps(dict(decisions=r["actual"]["decision_ids"],observed=r["actual"]["observed_output"],learned_eos=r["actual"]["learned_eos"],physical_ticks=r["actual"]["physical_ticks"],scores=[(a["score_f32_sha256"],a["winner"],a["eventful"])for a in r["ranks"]],events=r["events"],geometry=r["geometry"],owner=r["owner_after"],W=r["W_after"],side=r["sidecar_after"]),sort_keys=True,separators=(",",":"),allow_nan=False).encode()),
                          actual_selected_witness=bool(valid),actual_pos0_cue=any(e["cue"]is not None for e in cues))
                k=(arm,r["tag"]);req(r["key"]not in groups[k],"duplicate actual panel source");groups[k][r["key"]]=item
            elif arm in ARMS:
                check(r,arm)
                if st in ("writer","training","ca3_write","relation_trace"):tr[arm][st].append(r)
                if st=="arm_terminal":arms[arm]=r
                if st=="arm_restored":
                    req(r["owner"]==start["owner"]and r["W"]==start["W"]and r["clock"]==0,"exact pristine owner/W/clock restore");restores[arm]=True
                if st=="mirror_pre_parity":
                    req(r["status"]=="PASS"and r["cases"]==32,"actual mirror pre parity")
                    parity[arm]=r["hashes"]
            if st=="terminal":terminal=r
    complete=bool(terminal and terminal.get("status")=="COMPLETE")
    if complete:req(set(arms)==set(restores)==set(ARMS)and set(parity)=={"M1-source_cue","M1-common_cue_sham"}and terminal["same_owner"],"complete actual native arms and parity")
    ds={}
    for arm,t in arms.items():
        mapping=arm.split("-",1)[0];cases=cases_by_mapping[mapping]
        w=tr[arm]["writer"];waves=tr[arm]["training"];rel=tr[arm]["relation_write"];ca=tr[arm]["ca3_write"];trace=tr[arm]["relation_trace"]
        req(len(w)==144 and len(waves)==3 and len(rel)==len(ca)==len(trace)==72,"fixed actual native teacher/writer trace inventory")
        for i,z in enumerate(waves):
            q=[r["receipt"]for r in w if r["wave"]==z["wave"]];d=t["doses"][i]
            req(z["physical_ticks"]==240 and len(q)==48 and sum(r["scored"]for r in q)==z["scored"]and z["scored"]+z["eventless"]==48,"actual fixed clock/teacher dose")
            for source,target in (("w_applied","actual_W_applied_norm_sum"),("actual_applied_norm","actual_mesh_vector_encoder_applied_norm_sum"),("mesh_applied","actual_mesh_applied_norm_sum"),("temporal_applied","actual_temporal_applied_norm_sum")):
                req(abs(sum(r[source]for r in q)-d[target])<1e-10,"actual native applied dose mismatch")
        wpath=sum(r["receipt"]["w_applied"]for r in w);req(abs(wpath-t["total_W_path"])<1e-10,"actual W path")
        for z,c,k in zip(rel,ca,trace):
            req(z["source"]==c["key"]==k["source"]and z["row"]==c["selected"]==k["row"]and z["query_sha"]==c["q"]["sha256"]and z["actual_stimulus_ids"]==c["stimulus_ids"],"native CA3 source/query/row/trace join")
            req(c["response_content_ids"]==cases[c["key"]]["response_ids"]and set(c["stimulus_ids"])<=set(cases[c["key"]]["prompt_ids"])and c["n_after"]-c["n_before"]==int(z["new"]),"actual hidden teacher/CA3 write join")
        a,e=angle_stats[arm]
        ds[arm]=dict(actual_W_path=wpath,scored=sum(z["scored"]for z in waves),eventless=sum(z["eventless"]for z in waves),physical_training_ticks=720,actual_CA3_writes=len(ca),native_rows=t["rows"],actual_transported=len(a),angle_range=[min(a),max(a)]if a else None,norm_error_max=max(e)if e else None)
        req(checks[arm]["actual_source_witness"]==138 and checks[arm]["typed_source_key_writes"]==72,"72 train +32 pre +32 post +2 unknown source witnesses")
        for tag,nn in (("pre",32),("post",32),("unknown",2)):
            g=groups[(arm,tag)];req(len(g)==nn and len({q["owner"]for q in g.values()})==len({q["W"]for q in g.values()})==len({q["side"]for q in g.values()})==1,"same group actual owner/W/sidecar")
            if tag=="pre":req(all(q["owner"]==start["owner"]and q["W"]==start["W"]for q in g.values()),"same pristine owner across arms")
    metrics={}
    for arm in arms:
        mapping=arm.split("-",1)[0];cases=cases_by_mapping[mapping]
        pre=groups[(arm,"pre")];post=groups[(arm,"post")]
        def gained(k):
            a,b=pre[k],post[k]
            return not a["exact"]and a["eventful"]and a["winner"]!=a["target"]and b["exact"]
        sm={}
        for st in STRATA:
            keys=[k for k in post if cases[k]["stratum"]==st]
            # Contrast the two different grammatical roles of the SAME identity.
            by={(cases[k]["reference"],cases[k]["role"]):k for k in keys}
            pairs=[(by[(name,"sender")],by[(name,"recipient")])for name in sorted({i[0]for i in by})]
            req(len(keys)==8 and len(pairs)==4 and all(post[a]["target"]!=post[b]["target"]for a,b in pairs),"distinct same-identity role fact contrasts")
            pm={}
            for v in VECTORS:
                rec=[]
                for a,b in pairs:
                    x,y=post[a][v],post[b][v]
                    if x is None or y is None:continue
                    p,q=unpack_any(x),unpack_any(y)
                    rec.append((x["sha256"]==y["sha256"],donor.cosine(p,q)))
                cs=[c for eq,c in rec if c is not None]
                pm[v]=dict(observed=len(rec),exact_equal=sum(eq for eq,c in rec),near_ge_985=sum(c>=.985 for c in cs),zero_norm=len(rec)-len(cs),cosines=cs)
            pair_rows=[]
            for a,b in pairs:
                x,y=post[a],post[b]
                pair_rows.append(dict(keys=[a,b],reference=cases[a]["reference"],both_exact=x["exact"]and y["exact"],both_acquired=gained(a)and gained(b),score_equal=x["score_sha"]is not None and x["score_sha"]==y["score_sha"],
                                      aligned_physical_equal=sum(p==q for p,q in zip(x["physical_hashes"],y["physical_hashes"])),ticks=[x["physical_ticks"],y["physical_ticks"]]))
            sm[st]=dict(n=8,pre_exact=sum(bool(pre[k]["exact"])for k in keys),pre_eventful_wrong=sum(pre[k]["eventful"]and pre[k]["winner"]!=pre[k]["target"]for k in keys),post_exact=sum(bool(post[k]["exact"])for k in keys),
                         acquired=sum(gained(k)for k in keys),post_eventful=sum(post[k]["eventful"]for k in keys),post_eventless=sum(not post[k]["eventful"]for k in keys),
                         post_eventful_wrong=sum(post[k]["eventful"]and post[k]["winner"]!=post[k]["target"]for k in keys),first_correct_but_not_exact=sum(post[k]["eventful"]and post[k]["winner"]==post[k]["target"]and not post[k]["exact"]for k in keys),
                         post_learned_eos=sum(post[k]["learned_eos"]for k in keys),same_identity_role_pairs=pair_rows,same_identity_role_vectors=pm,
                         selected_witness=sum(post[k]["actual_selected_witness"]for k in keys),pos0_cue=sum(post[k]["actual_pos0_cue"]for k in keys),
                         winners=[(k,post[k]["target"],post[k]["winner"],post[k]["exact"],gained(k))for k in keys])
        refs=sorted({cases[k]["reference"]for k in post});links={};identities={}
        for ref in refs:
            for role in ("sender","recipient"):
                ks=[k for k in post if cases[k]["reference"]==ref and cases[k]["role"]==role]
                req(len(ks)==4 and {cases[k]["stratum"]for k in ks}==set(STRATA)and len({post[k]["target"]for k in ks})==1,"four exact link realizations")
                links[f"{ref}/{role}"]=dict(target=post[ks[0]]["target"],cases=ks,exact_count=sum(bool(post[k]["exact"])for k in ks),acquired_count=sum(gained(k)for k in ks),all_four_exact=all(post[k]["exact"]for k in ks),all_four_acquired=all(gained(k)for k in ks))
            a,b=links[f"{ref}/sender"],links[f"{ref}/recipient"]
            req(a["target"]!=b["target"],"two different hidden role facts")
            identities[ref]=dict(sender_target=a["target"],recipient_target=b["target"],both_distinct_roles_all_four_exact=a["all_four_exact"]and b["all_four_exact"],both_distinct_roles_all_four_acquired=a["all_four_acquired"]and b["all_four_acquired"])
        complete_links=sum(x["all_four_acquired"]for x in links.values())
        complete_ids=[k for k,x in identities.items()if x["both_distinct_roles_all_four_acquired"]]
        req(complete_links==arms[arm]["summary"]["complete_acquired_links"]and set(complete_ids)==set(arms[arm]["summary"]["complete_distinct_role_identities"]),"independent complete hidden role link/identity audit agrees")
        metrics[arm]=dict(strata=sm,links=links,identities=identities,complete_acquired_links=complete_links,complete_distinct_role_identities=complete_ids)
    matched={};efficacy=False;mirror_ids={};mapping_gates={}
    if complete:
        for mode in MODES:
            a=groups[("M0-"+mode,"pre")];b=groups[("M1-"+mode,"pre")]
            actual={k:x["mirror_pre_hash"]for k,x in a.items()}
            req(actual=={k:x["mirror_pre_hash"]for k,x in b.items()}==parity["M1-"+mode],"independent actual mirror pre geometry/physical/score parity")
            mirror_ids[mode]=sorted(set(metrics["M0-"+mode]["complete_distinct_role_identities"])&set(metrics["M1-"+mode]["complete_distinct_role_identities"]))
        for mapping in MAPS:
            c=ds[mapping+"-source_cue"]["actual_W_path"];s=ds[mapping+"-common_cue_sham"]["actual_W_path"]
            rel=abs(c-s)/max(c,s)if max(c,s)>0 else None;m=rel is not None and rel<=.05
            req(m==terminal["actual_W_path_matched"][mapping]["matched"],"represented update-dose agreement")
            matched[mapping]=dict(matched=m,relative_difference=rel)
            a,b=metrics[mapping+"-source_cue"],metrics[mapping+"-common_cue_sham"];held=STRATA[1:]
            mapping_gates[mapping]=m and len(a["complete_distinct_role_identities"])>=1 and len(a["complete_distinct_role_identities"])>len(b["complete_distinct_role_identities"])and a["complete_acquired_links"]>b["complete_acquired_links"]and sum(a["strata"][k]["acquired"]for k in held)>sum(b["strata"][k]["acquired"]for k in held)and all(a["strata"][k]["acquired"]>=b["strata"][k]["acquired"]for k in held)
        efficacy=not errors and all(mapping_gates.values())and len(mirror_ids["source_cue"])>=1 and len(mirror_ids["source_cue"])>len(mirror_ids["common_cue_sham"])
    return dict(seed=start["seed"],raw_sha=h.hexdigest(),lines=n,complete=complete,structural_errors=errors,structural_pass=complete and not errors,actual_W_path_matched=matched,strict_mirrored_role_fact_gate=efficacy,
                restored=restores,mirror_pre_parity=sorted(parity),mapping_gates=mapping_gates,complete_identity_intersection=mirror_ids,checks={k:dict(v)for k,v in checks.items()},dose=ds,metrics=metrics,
                unknown={a:[{k:q[k]for k in ("key","decision_ids","learned_eos","eventful","actual_selected_witness","actual_pos0_cue")}for q in groups[(a,"unknown")].values()]for a in arms},
                totals=dict(free_rollouts=sum(len(g)for g in groups.values()),physical_free_ticks=sum(q["physical_ticks"]for g in groups.values()for q in g.values()),full_score_arrays=sum(q["score_arrays"]for g in groups.values()for q in g.values()),eventful_score_arrays=sum(q["score_eventful"]for g in groups.values()for q in g.values())),
                terminal=terminal,limits="Supplied literal grammar selects observed participant role/ref; mirror hidden facts teacher only, no label in carrier. Mirror maps are two interventions on same source cohort and pristine seed, not independent seeds. No unknown semantic authority/abstention, retention or learned parser claim.")
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--preflight",type=Path,default=Path(__file__).with_name("preflight-4073.json"));p.add_argument("--vocab",type=Path,default=Path("/tmp/lane1-ask-assets/data/gpt2/vocab.json"));p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(a.raw,a.preflight,a.vocab)
    with a.out.open("x")as f:json.dump(res,f,sort_keys=True,allow_nan=False,indent=2)
    print(json.dumps({k:v for k,v in res.items()if k in ("seed","complete","structural_pass","actual_W_path_matched","strict_mirrored_role_fact_gate","totals","structural_errors")},indent=2))
if __name__=="__main__":main()
