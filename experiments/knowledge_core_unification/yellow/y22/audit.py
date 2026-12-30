"""Independent native evidence audit. Reuses pinned Y08 raw maths via exact
reviewed inventory seams and separately recomputes Q4 geometry/retention."""
import argparse,hashlib,importlib.util,inspect,json,textwrap
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
P=Path(__file__).resolve().parents[1]/"y08"/"audit.py"
if hashlib.sha256(P.read_bytes()).hexdigest()!="b3a0bf9ab913651d253b20ea7d444386fe31e38e0a6dddaed715524de969b4a3":raise RuntimeError("exact Y08 audit")
spec=importlib.util.spec_from_file_location("y08_quad_reference",P);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
req,sha=base.req,base.sha
CONTEXTS=("north archive","east archive","south archive","west archive")
MODES=("stable","leaf_only","q4","axis_reuse")
def key(d,arm):
    k=list(d["address"])
    if arm!="stable":k[0]+="|operation:"+d["operation"]+"|event_context:"+d["context"]["literal"]
    return k
def schedule(cases,decl,wave):
    phase=(wave-1)//3
    a=[k for k,c in cases.items()if c["split"]=="train"and CONTEXTS.index(decl[k]["context"]["literal"])//2==phase]
    a.sort(key=lambda k:(decl[k]["cue"]["literal"],decl[k]["wrapper"],CONTEXTS.index(decl[k]["context"]["literal"])))
    req(len(a)==20,"phase-specific independent schedule")
    off=5*wave%20;return a[off:]+a[:off]
def terminal_metrics(panels):
    A=[f"held-{c}-{i}-giver"for c in range(2)for i in range(5)]
    B=[f"held-{c}-{i}-giver"for c in range(2,4)for i in range(5)]
    def val(t,k):return panels[t,"stock"if t=="stock-initial"else"fact",k]["exact"]
    def n(t,ks):return sum(val(t,k)for k in ks)
    def pair(t,a,b):return sum(all(val(t,f"held-{c}-{i}-giver")for c in range(a,b))for i in range(5))
    return dict(baseline_exact=n("stock-initial",A+B),initial_eventful=sum(bool(panels["stock-initial","stock",k]["ranks"]and panels["stock-initial","stock",k]["ranks"][0]["eventful"])for k in A+B),A_exact=n("post-A",A),A_pairs=pair("post-A",0,2),B_before=n("post-A",B),retained=sum(val("post-A",k)and val("post-B",k)for k in A),A_after=n("post-B",A),B_after=n("post-B",B),A_pairs_after=pair("post-B",0,2),B_pairs_after=pair("post-B",2,4),four_context_sets=pair("post-B",0,4))
def core_audit(path):
    src=textwrap.dedent(inspect.getsource(base.audit))
    changes=(
      ("mode=start['regime'];seed=start['seed'];req(mode in ('stock','protect','dose')and seed in (2963,2971)","arm=start['regime'];mode='protect';seed=start['seed'];req(arm in MODES and seed in (3233,3251)"),
      ("len(cases)==len(decl)==54 and terminal['train_ticks']==720","len(cases)==len(decl)==65 and terminal['train_ticks']==1200"),
      ("len(train)==len(anchors)==3","len(train)==len(anchors)==6"),
      ("len(trainkeys)==24","len(trainkeys)==40"),
      ("off=5*i%24;keys=trainkeys[off:]+trainkeys[:off]","keys=schedule_fn(cases,decl,i)"),
      ("r['physical_ticks']==240 and r['start_tick']==240*(i-1) and r['end_tick']==a['clock']==240*i and r['expected_positions']==48 and r['scored']+r['eventless']==48 and a['fact_counts']['events']==24*i","r['physical_ticks']==200 and r['start_tick']==200*(i-1) and r['end_tick']==a['clock']==200*i and r['expected_positions']==40 and r['scored']+r['eventless']==40 and a['fact_counts']['events']==20*i"),
      ("len(writes)==len(native)==len(traces)==72","len(writes)==len(native)==len(traces)==120"),
      ("w['key']==d['address']","w['key']==leaf_key(d,arm) and w['stable_key']==d['address']"),
      ("len(captured)==12 and len(keys_to_row)==8 and terminal['rows']==8 and terminal['captures']['events']==72","len(captured)==20 and len(keys_to_row)==(5 if arm=='stable' else 20) and terminal['rows']==len(keys_to_row) and terminal['captures']['events']==120"),
      ("len(transports)==len(outs)==len(writers)==len(ap)==144","len(transports)==len(outs)==len(writers)==len(ap)==240"),
      ("bank={};stats=Counter()","bank={};phase_seen=0;stats=Counter()"),
      ("pos=0 if r['role']=='ONSET'else 1;k=(r['lesson_id'],pos)","phase=int(r['lesson_id'].split('-')[0][4:])>3\n        if phase!=phase_seen:bank.clear();phase_seen=phase\n        pos=0 if r['role']=='ONSET'else 1;k=(r['lesson_id'],pos)"),
      ("{('post-A',m,k)for m in ('context','fact')for k in held}|{('negative','fact',k)for k in neg}","{(tag,'fact',k)for tag in ('post-A','post-B')for k in held}|{('negative','fact',k)for k in neg}|{('query-revoked','fact',k)for k in ('held-2-0-giver','held-0-0-giver')}|{('stored-revoked','fact',k)for k in ('held-3-1-giver','held-1-1-giver')}"),
      ("len(panels)==54 and len(st(rows,'panel'))==54","len(panels)==69 and len(st(rows,'panel'))==69"),
      ("start['owner']if tag=='stock-initial'else terminal['final_owner']","start['owner']if tag=='stock-initial'else anchors[2]['owner']if tag=='post-A'else terminal['final_owner']"),
      ("r['sidecar_after']==anchors[-1]['sidecar']","r['sidecar_after']==anchors[2 if tag=='post-A'else -1]['sidecar']"),
      ("(0 if tag=='stock-initial'else 720)","(0 if tag=='stock-initial'else 600 if tag=='post-A'else 1200)"),
      (" and (tag!='stock-initial' or not exact and r['ranks'][0]['eventful'])",""),
      ("fact=(tuple(d['address']),d['context']['literal'],d['operation'])","fact=(tuple(leaf_key(d,arm)),d['context']['literal'],d['operation'])"),
      ("req(fact in captured and a['row']==sel[0]['row']","req(fact in captured and (tag!='post-A' or d['context']['literal'] in CONTEXTS[:2]) and a['row']==sel[0]['row']"),
      ("    summaries={}\n    for m in ('context','fact'):", "    summaries={}\n    for m in ():"),
      ("req(summaries==terminal['panels'],'independent terminal held result')","summaries=terminal_metrics(panels);req(all(terminal[k]==v for k,v in summaries.items()),'independent sequential held result')"),
      ("regime=mode,initial_anchor=","regime=arm,initial_anchor="),
      ("train_ticks=720,eval_ticks=","train_ticks=1200,eval_ticks="),
      ("captured_events=72,distinct_facts=","captured_events=120,distinct_facts="),
      ("INDEPENDENT_Y08_A72_AUDIT_PASS","INDEPENDENT_Y22_RAW_AUDIT_PASS"),
    )
    for a,b in changes:
        req(src.count(a)>=1,"exact audited seam: "+a)
        src=src.replace(a,b)
    ns=dict(vars(base),MODES=MODES,CONTEXTS=CONTEXTS,schedule_fn=schedule,leaf_key=key,terminal_metrics=terminal_metrics)
    exec(compile(src,"<Y22 exact Y08 maths + sequential source inventory>","exec"),ns)
    return ns["audit"](path)
def source_audit(start):
    """Independent literal ledger reconstruction from archived annotated source bytes."""
    from collections import defaultdict
    slots=defaultdict(lambda:defaultdict(set));ids=set()
    for f in start["fact_declaration"]:
        raw=f["raw"].encode();req(f["source_id"]not in ids,"distinct fact source");ids.add(f["source_id"])
        spans=sorted((f[role]for role in ("giver","receiver","context")),key=lambda x:x["start"]);end=0
        for x in spans:
            req(end<=x["start"]<x["end"]<=len(raw) and raw[x["start"]:x["end"]].decode()==x["literal"],"archived exact fact literal span");end=x["end"]
        g,r,c=(f[role]["literal"]for role in ("giver","receiver","context"))
        req(g!=r and c in CONTEXTS,"valid independent source fact")
        slots[c,g][r].add((f["group"],f["source_id"],sha(raw)))
    req(len(ids)==40 and len(slots)==20,"prospective full fact inventory")
    for slot,targets in slots.items():
        req(len(targets)==1,"one supported target per slot")
        proof=next(iter(targets.values()));req(any(a[0]!=b[0] and a[1]!=b[1] and a[2]!=b[2]for a in proof for b in proof),"two distinct annotated groups/raw sources")
    by=defaultdict(set);cases={c["key"]:c for c in start["cases"]}
    for d in start["source_declaration"]:
        raw=d["prompt"].encode();req(sha(raw)==d["raw_sha256"],"query source digest")
        for span in (d["cue"],d["context"]):req(raw[span["start"]:span["end"]].decode()==span["literal"],"exact query literal")
        g,c=d["cue"]["literal"],d["context"]["literal"]
        response=cases[d["source_id"]]["response"]
        if d["split"]=="negative":req(response is None,"negative independent teacher")
        else:
            req(list(slots[c,g])==[response] and response.encode()not in raw,"teacher derived from source witness, absent query")
            if d["split"]=="held_wrapper":by[g].add(response)
    req(len(by)==5 and all(len(v)==4 for v in by.values()),"four distinct answers for each stable source identity")
    return dict(observed_facts=40,qualified_slots=20,distinct_targets_per_cue=4,execution_permitted=False)
def geometry_audit(path):
    with open(path)as f:rows=[json.loads(l)for l in f]
    start,terminal=rows[0],rows[-1];arm=start["regime"];decl={d["source_id"]:d for d in start["source_declaration"]}
    inv=Counter();anchors={};write_geom={};stored={};global_trace={};presented={};actual_axes={}
    def check(r,train):
        f=r["event_leaf"];req(f["binding"]==arm and f["training"]==train and not f["execution_permitted"],"actual fixed arm")
        sid=r["source"];d=decl.get(sid);inv["cleanup"]+=1
        if not r["source_proposal"]:
            req(not r["authority"] and f["anchor"]is None and f["geometry"]is None,"no unknown geometry/authority");return
        ctx=d["context"]["literal"];stable=d["address"];k=key(d,arm)
        req(ctx in CONTEXTS and d["source_status"]=="witnessed" and d["operation"]=="partner" and f["stable_key"]==stable and f["leaf_key"]==k,"current hierarchical key")
        req(f["leaf_receipt"]==(""if arm=="stable"else"leaf:")+sid+":cue:"+str(d["cue"]["start"]),"exact current occurrence")
        a=base.arr(f["anchor"]);q=base.arr(f["geometry"]);req(a.shape==q.shape==(64,)and data_sha256(torch.from_numpy(a.copy()))==r["anchor_sha"]and data_sha256(torch.from_numpy(q.copy()))==r["actual_q_sha"],"actual tensor digests")
        i=CONTEXTS.index(ctx);i=i if arm=="q4"else i%2 if arm=="axis_reuse"else 0
        # Independent explicit component identities, not imported implementation.
        A,B,C,D=a[0::4],a[1::4],a[2::4],a[3::4]
        expected=np.column_stack(((A,B,C,D),(-B,A,-D,C),(-C,D,A,-B),(-D,-C,B,A))[i]).reshape(64)
        req(q.tobytes()==expected.tobytes() and f["rotated"]==(i!=0),"exact signed-permutation action")
        inv["valid_proposals"]+=1;inv["axis_"+str(i)]+=1
        if r["authority"]:req(r["row"]in f["eligible"],"current eligible row");inv["native_selected"]+=1
        if train:
            actual_axes.setdefault(tuple(stable),{})[ctx]=q.astype(np.float64)
            selected=torch.from_numpy(stored[r["row"]].copy()) if r["authority"]else torch.nn.functional.normalize(torch.from_numpy(q.copy()),dim=0)
            req(data_sha256(selected)==r["selected_sha"],"native selected geometry/candidate")
            write_geom.setdefault(sid,[]).append(data_sha256(torch.nn.functional.normalize(selected,dim=0)))
        anchors.setdefault(tuple(stable),set()).add(r["anchor_sha"])
    for r in rows:
        stage=r["stage"]
        if stage=="relation_cleanup":check(r,True)
        if stage=="panel":
            for e in r["scoped"]:
                if e["stage"]=="relation_cleanup":check(e,False)
            presented[r["tag"],r["mode"],r["key"]]=r
        if stage=="relation_ca3_write":
            req(r["q_sha"]in write_geom.pop(r["source"],[]),"actual native normalized Q4 writer join");inv["writer_join"]+=1
        if stage=="ca3_write":stored[r["selected"]]=base.arr(r["pole_after"])
        if stage=="relation_native_trace":
            row=r["row"];p=tuple(r["actual_training_target_ids"]);prev=global_trace.get(row,("missing",None));status="unique"if prev[0]=="missing"or prev==("unique",p)else"ambiguous"
            global_trace[row]=(status,p if status=="unique"else None);req(r["status"]==status,"independent actual trace collision");inv["trace_"+status]+=1
        if stage=="wave_anchor":req(not write_geom,"all geometric events consumed")
    req(len(anchors)==5 and all(len(v)==1 for v in anchors.values()),"stable identity anchor invariant")
    req(len(actual_axes)==5 and all(len(v)==4 for v in actual_axes.values()),"all four actual contexts per stable anchor")
    offdiag=[]
    for group in actual_axes.values():
        M=np.stack([group[c]for c in CONTEXTS]);G=M@M.T;v=np.abs(G[np.triu_indices(4,1)]);offdiag.extend(v.tolist())
        if arm=="q4":req(v.max()<2e-15,"same actual anchor four orthogonal vectors")
    rev=[r for r in rows if r["stage"]=="revocation"];req(len(rev)==2,"independent query and first-source revocation")
    def denied(r):return not any(e["stage"]=="relation_selected"and e["authority"]or e["stage"]=="relation_apical"and e["trace_status"]=="unique"for e in r["scoped"])
    for tag,q,s in (("query-revoked",rev[0]["source"],rev[0]["sibling"]),("stored-revoked",rev[1]["query"],rev[1]["sibling"])):
        req(denied(presented[tag,"fact",q]),"revoked current/stored context denied");inv["revoked_denials"]+=1
        z=presented[tag,"fact",s];before=presented["post-B","fact",s]
        if tag=="stored-revoked"and arm=="stable":req(denied(z),"stable shared collateral");inv["collateral_denial"]+=1
        else:
            req(all(before[k]==z[k]for k in ("actual","ranks","receipts","events","owner_after","sidecar_after")),"sibling exact native parity");inv["sibling_parity"]+=1
    for (tag,mode,k),r in presented.items():
        if tag=="negative"or (tag=="post-A"and k.startswith(("held-2-","held-3-"))and arm!="stable"):req(denied(r),"unacquired B or negatives lack native authority")
    inv["final_unique"]=sum(v[0]=="unique"for v in global_trace.values());inv["final_ambiguous"]=sum(v[0]=="ambiguous"for v in global_trace.values())
    req(len(global_trace)==terminal["rows"] and inv["final_ambiguous"]==(5 if arm=="stable"else 0),"native final trace inventory")
    return dict(stats=dict(inv),axis_max_offdiag=max(offdiag),stable_anchors=5,rows=terminal["rows"],source=source_audit(start),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    out=core_audit(a.raw)
    if out["status"]=="INDEPENDENT_Y22_RAW_AUDIT_PASS":out["geometry"]=geometry_audit(a.raw);out["status"]="INDEPENDENT_Y22_SEQUENTIAL_AUDIT_PASS"
    with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
    print(out["status"],out.get("seed"),out.get("regime"),out.get("panels"))
if __name__=="__main__":main()
