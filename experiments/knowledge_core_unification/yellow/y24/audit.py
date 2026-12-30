"""Independent Y24 raw receipt, sequential retention and versioned Q8 audit."""
import argparse,hashlib,importlib.util,inspect,json,textwrap
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
P=Path(__file__).resolve().parents[1]/"y22"/"audit.py"
if hashlib.sha256(P.read_bytes()).hexdigest()!="686ed43268368984992dbc52c15b47eecbc6af06999ca5c334ad2d43bd86dec9":raise RuntimeError("exact qualified Y22 audit")
spec=importlib.util.spec_from_file_location("y22_Q8_reference",P);y22=importlib.util.module_from_spec(spec);spec.loader.exec_module(y22)
base=y22.base;req,sha=base.req,base.sha
CONTEXTS=("north archive","east archive","south archive","west archive","central archive","upper archive","lower archive","harbor archive")
MODES=("q8","reuse4","leaf_only")
SEEDS=(3319,3343)
VERSION="octonion-v1"
def key(d,arm):
    k=list(d["address"]);k[0]+="|geometry:"+VERSION+"|operation:"+d["operation"]+"|event_context:"+d["context"]["literal"]
    return k
def keys(a,b):return [f"held-{c}-{i}-giver" for c in range(a,b)for i in range(9)]
def schedule(cases,decl,wave):
    phase=(wave-1)//3
    a=[k for k,c in cases.items()if c["split"]=="train"and CONTEXTS.index(decl[k]["context"]["literal"])//2==phase]
    a.sort(key=lambda k:(decl[k]["cue"]["literal"],decl[k]["wrapper"],CONTEXTS.index(decl[k]["context"]["literal"])))
    req(len(a)==18,"prospective eighteen lessons")
    off=5*wave%18;return a[off:]+a[:off]
def step_for_tag(tag):
    if tag=="stock-initial":return 0
    if tag.startswith(("phase-","future-")):return int(tag.split("-")[1])
    return 4
def panel_inventory(held,neg):
    return ({("stock-initial","stock",k)for k in held}|{(f"phase-{p}","fact",k)for p in range(1,5)for k in keys(0,2*p)}|{(f"future-{p}","fact",f"held-{c}-0-giver")for p in range(1,4)for c in (2*p,2*p+1)}|{("negative","fact",k)for k in neg}|{("query-revoked","fact",k)for k in ("held-6-0-giver","held-0-0-giver")}|{("stored-revoked","fact",k)for k in ("held-7-1-giver","held-1-1-giver")})
def terminal_metrics(panels):
    def val(t,k):return panels[t,"stock"if t=="stock-initial"else"fact",k]["exact"]
    phases=[]
    for p in range(1,5):
        old=keys(0,2*(p-1));new=keys(2*(p-1),2*p);allk=old+new
        before=f"phase-{p-1}";after=f"phase-{p}"
        phases.append(dict(phase=p,prior_exact=sum(val(before,k)for k in old),retained=sum(val(before,k)and val(after,k)for k in old),old_after=sum(val(after,k)for k in old),new_after=sum(val(after,k)for k in new),all_after=sum(val(after,k)for k in allk),possible=len(allk),complete_sets=sum(all(val(after,f"held-{c}-{i}-giver")for c in range(2*p))for i in range(9)),per_context=[sum(val(after,k)for k in keys(c,c+1))for c in range(2*p)]))
    k=keys(0,8)
    return dict(baseline_exact=sum(val("stock-initial",x)for x in k),initial_eventful=sum(bool(panels["stock-initial","stock",x]["ranks"]and panels["stock-initial","stock",x]["ranks"][0]["eventful"])for x in k),phases=phases,original_acquired_exact=sum(val(f"phase-{c//2+1}",x)for c in range(8)for x in keys(c,c+1)),original_acquired_retained=sum(val(f"phase-{c//2+1}",x)and val("phase-4",x)for c in range(8)for x in keys(c,c+1)),final_exact=phases[-1]["all_after"],eight_context_sets=phases[-1]["complete_sets"])

def core_audit(path):
    src=textwrap.dedent(inspect.getsource(base.audit))
    changes=(
      ("mode=start['regime'];seed=start['seed'];req(mode in ('stock','protect','dose')and seed in (2963,2971)","arm=start['regime'];mode='protect';seed=start['seed'];req(arm in MODES and seed in SEEDS"),
      ("len(cases)==len(decl)==54 and terminal['train_ticks']==720","len(cases)==len(decl)==149 and terminal['train_ticks']==2160"),
      ("len(train)==len(anchors)==3","len(train)==len(anchors)==12"),
      ("len(trainkeys)==24","len(trainkeys)==72"),
      ("off=5*i%24;keys=trainkeys[off:]+trainkeys[:off]","keys=schedule_fn(cases,decl,i)"),
      ("r['physical_ticks']==240 and r['start_tick']==240*(i-1) and r['end_tick']==a['clock']==240*i and r['expected_positions']==48 and r['scored']+r['eventless']==48 and a['fact_counts']['events']==24*i","r['physical_ticks']==180 and r['start_tick']==180*(i-1) and r['end_tick']==a['clock']==180*i and r['expected_positions']==36 and r['scored']+r['eventless']==36 and a['fact_counts']['events']==18*i"),
      ("len(writes)==len(native)==len(traces)==72","len(writes)==len(native)==len(traces)==216"),
      ("w['key']==d['address']","w['key']==leaf_key(d,arm) and w['stable_key']==d['address']"),
      ("len(captured)==12 and len(keys_to_row)==8 and terminal['rows']==8 and terminal['captures']['events']==72","len(captured)==72 and len(keys_to_row)==72 and terminal['rows']==72 and terminal['captures']['events']==216"),
      ("len(transports)==len(outs)==len(writers)==len(ap)==144","len(transports)==len(outs)==len(writers)==len(ap)==432"),
      ("bank={};stats=Counter()","bank={};phase_seen=0;stats=Counter()"),
      ("pos=0 if r['role']=='ONSET'else 1;k=(r['lesson_id'],pos)","phase=(int(r['lesson_id'].split('-')[0][4:])-1)//3\n        if phase!=phase_seen:bank.clear();phase_seen=phase\n        pos=0 if r['role']=='ONSET'else 1;k=(r['lesson_id'],pos)"),
      ("expected={('stock-initial','stock',k)for k in held}|{('post-A',m,k)for m in ('context','fact')for k in held}|{('negative','fact',k)for k in neg}","expected=panel_inventory(held,neg)"),
      ("len(panels)==54 and len(st(rows,'panel'))==54","len(panels)==267 and len(st(rows,'panel'))==267"),
      ("start['owner']if tag=='stock-initial'else terminal['final_owner']","start['owner']if tag=='stock-initial'else anchors[3*step_for_tag(tag)-1]['owner']"),
      ("r['sidecar_after']==anchors[-1]['sidecar']","r['sidecar_after']==anchors[3*step_for_tag(tag)-1]['sidecar']"),
      ("(0 if tag=='stock-initial'else 720)","(540*step_for_tag(tag))"),
      (" and (tag!='stock-initial' or not exact and r['ranks'][0]['eventful'])",""),
      ("fact=(tuple(d['address']),d['context']['literal'],d['operation'])","fact=(tuple(leaf_key(d,arm)),d['context']['literal'],d['operation'])"),
      ("req(fact in captured and a['row']==sel[0]['row']","req(fact in captured and CONTEXTS.index(d['context']['literal'])<2*step_for_tag(tag) and a['row']==sel[0]['row']"),
      ("    summaries={}\n    for m in ('context','fact'):", "    summaries={}\n    for m in ():"),
      ("req(summaries==terminal['panels'],'independent terminal held result')","summaries=terminal_metrics(panels);req(all(terminal[k]==v for k,v in summaries.items()),'independent sequential held result')"),
      ("regime=mode,initial_anchor=","regime=arm,initial_anchor="),
      ("train_ticks=720,eval_ticks=","train_ticks=2160,eval_ticks="),
      ("captured_events=72,distinct_facts=","captured_events=216,distinct_facts="),
      ("INDEPENDENT_Y08_A72_AUDIT_PASS","INDEPENDENT_Y24_RAW_AUDIT_PASS"),
    )
    for a,b in changes:
        req(src.count(a)>=1,"exact audited seam: "+a);src=src.replace(a,b)
    ns=dict(vars(base),MODES=MODES,SEEDS=SEEDS,CONTEXTS=CONTEXTS,schedule_fn=schedule,leaf_key=key,terminal_metrics=terminal_metrics,panel_inventory=panel_inventory,step_for_tag=step_for_tag)
    exec(compile(src,"<Y24 exact Y08 maths + bounded eight-context inventory>","exec"),ns)
    return ns["audit"](path)

def source_audit(start):
    # Reuse exact qualified source literal witness audit, widening only
    # prospective inventory. No runtime source module changed.
    src=textwrap.dedent(inspect.getsource(y22.source_audit))
    for a,b in (("len(ids)==40 and len(slots)==20","len(ids)==144 and len(slots)==72"),("len(by)==5 and all(len(v)==4","len(by)==9 and all(len(v)==8"),("observed_facts=40,qualified_slots=20,distinct_targets_per_cue=4","observed_facts=144,qualified_slots=72,distinct_targets_per_cue=8")):
        req(src.count(a)==1,"exact Y22 literal audit seam");src=src.replace(a,b)
    ns=dict(vars(y22),CONTEXTS=CONTEXTS);exec(compile(src,"<Y24 literal witness audit>","exec"),ns)
    out=ns["source_audit"](start)
    names={}
    for c in start["cases"]:
        if c["split"]!="negative":
            req(len(c["response_ids"])==1,"actual one native BPE content")
            names.setdefault(c["response"],set()).add(c["response_ids"][0])
    req(len(names)==9 and all(len(v)==1 for v in names.values())and len({next(iter(v))for v in names.values()})==9,"nine distinct actual full-vocab identities")
    return out

# Independent integer construction via quaternion product formula. No import
# from runtime octonion_extension or its coefficient table.
def qmul(a,b):
    w,x,y,z=a;v,p,q,r=b
    return np.array((w*v-x*p-y*q-z*r,w*p+x*v+y*r-z*q,w*q-x*r+y*v+z*p,w*r+x*q-y*p+z*v),dtype=np.int8)
def conj(a):return a*np.array([1,-1,-1,-1],dtype=np.int8)
def matrix(i):
    # Cayley-Dickson left action with explicit second-half reflection;
    # reconstruct columns from individual basis elements independently.
    E=np.eye(8,dtype=np.int8);d=np.array([1,1,1,-1],np.int8);cols=[]
    for x in E:
        a,b=E[i,:4],E[i,4:];c,h=x[:4],x[4:]*d
        cols.append(np.concatenate([qmul(a,c)-qmul(conj(h),b),d*(qmul(h,a)+qmul(b,conj(c)))]))
    M=np.stack(cols,axis=1)
    req(np.all(np.sum(np.abs(M),axis=0)==1)and np.all(np.sum(np.abs(M),axis=1)==1),"independent signed-permutation matrix")
    return M
M=np.stack([matrix(i)for i in range(8)])
for i in range(8):
    req(np.array_equal(M[i].T@M[i],np.eye(8)),"Q8 exact norm")
    for j in range(i):req(not np.any(M[i].T@M[j]+M[j].T@M[i]),"Q8 exact cross identity")
def action(a,i):
    ix=np.argmax(np.abs(M[i]),axis=1);s=M[i][np.arange(8),ix].astype(np.float32)
    return (a.reshape(-1,8)[:,ix]*s).reshape(64)

def geometry_audit(path):
    with open(path)as f:rows=[json.loads(l)for l in f]
    start,terminal=rows[0],rows[-1];arm=start["regime"];decl={d["source_id"]:d for d in start["source_declaration"]}
    req(start["geometry_version"]==terminal["geometry_version"]==VERSION,"versioned Q8 geometry, fresh owner")
    inv=Counter();anchors={};write_geom={};stored={};trace={};presented={};actual_axes={}
    def check(r,train):
        f=r["event_leaf"];req(f["binding"]==arm and f["training"]==train and not f["execution_permitted"],"exact fixed mode")
        sid=r["source"];d=decl.get(sid);inv["cleanup"]+=1
        if not r["source_proposal"]:
            req(not r["authority"]and f["anchor"]is None and f["geometry"]is None,"no unknown geometry/authority");return
        ctx=d["context"]["literal"];stable=d["address"];k=key(d,arm)
        req(ctx in CONTEXTS and d["source_status"]=="witnessed"and d["operation"]=="partner"and f["stable_key"]==stable and f["leaf_key"]==k,"current versioned event key")
        req(f["leaf_receipt"]=="leaf:"+sid+":cue:"+str(d["cue"]["start"]),"current exact source occurrence")
        a=base.arr(f["anchor"]);q=base.arr(f["geometry"])
        req(a.shape==q.shape==(64,)and data_sha256(torch.from_numpy(a.copy()))==r["anchor_sha"]and data_sha256(torch.from_numpy(q.copy()))==r["actual_q_sha"],"actual typed geometry identity")
        i=CONTEXTS.index(ctx);i=i if arm=="q8"else i%4 if arm=="reuse4"else 0
        req(q.tobytes()==action(a,i).tobytes()and f["rotated"]==(i!=0),"exact independently reconstructed signed permutation")
        inv["valid_proposals"]+=1;inv["axis_"+str(i)]+=1
        if r["authority"]:req(r["row"]in f["eligible"],"current eligible row");inv["native_selected"]+=1
        if train:
            actual_axes.setdefault(tuple(stable),{})[ctx]=q.astype(np.float64)
            selected=torch.from_numpy(stored[r["row"]].copy()) if r["authority"]else torch.nn.functional.normalize(torch.from_numpy(q.copy()),dim=0)
            req(data_sha256(selected)==r["selected_sha"],"actual selected candidate bytes")
            write_geom.setdefault(sid,[]).append(data_sha256(torch.nn.functional.normalize(selected,dim=0)))
        anchors.setdefault(tuple(stable),set()).add(r["anchor_sha"])
    all_phase=[]
    for r in rows:
        stage=r["stage"]
        if stage=="relation_cleanup":check(r,True)
        if stage=="panel":
            for e in r["scoped"]:
                if e["stage"]=="relation_cleanup":check(e,False)
            presented[r["tag"],r["mode"],r["key"]]=r
        if stage=="relation_ca3_write":
            req(r["q_sha"]in write_geom.pop(r["source"],[]),"actual native normalized Q8 writer join");inv["writer_join"]+=1
        if stage=="ca3_write":stored[r["selected"]]=base.arr(r["pole_after"])
        if stage=="relation_native_trace":
            row=r["row"];p=tuple(r["actual_training_target_ids"]);prev=trace.get(row,("missing",None));status="unique"if prev[0]=="missing"or prev==("unique",p)else"ambiguous"
            trace[row]=(status,p if status=="unique"else None);req(r["status"]==status,"independent actual native trace collision");inv["trace_"+status]+=1
        if stage=="wave_anchor":req(not write_geom,"all geometric events consumed")
        if stage=="phase_result":all_phase.append(r)
    req(len(anchors)==9 and all(len(v)==1 for v in anchors.values()),"stable identity anchor invariant")
    req(len(actual_axes)==9 and all(len(v)==8 for v in actual_axes.values()),"all eight actual contexts per stable anchor")
    offdiag=[]
    for group in actual_axes.values():
        V=np.stack([group[c]for c in CONTEXTS]);G=V@V.T;v=np.abs(G[np.triu_indices(8,1)]);offdiag.extend(v.tolist())
        if arm=="q8":req(v.max()<2e-15,"same actual anchor eight orthogonal actions")
    # Actual complete 72-vector codebook lives in one role block. Same-
    # anchor orthogonality does not imply arbitrary cross-identity separation.
    code=np.stack([group[c]for group in actual_axes.values()for c in CONTEXTS])
    norm=np.linalg.norm(code,axis=1);U=code/norm[:,None];G=U@U.T
    i,j=np.triu_indices(72,1);same=(i//8==j//8);cross=np.abs(G[i[~same],j[~same]])
    all_off=G[i,j];support=np.count_nonzero(np.any(code!=0,axis=0));rank=int(np.linalg.matrix_rank(U))
    req(support<=24 and rank<=24,"role block dimensional bound")
    welch=max(0.,(72-support)/(support*(72-1)));rms2=float(np.mean(all_off**2))
    req(rms2+1e-12>=welch,"actual codebook Welch lower bound")
    codebook=dict(vector_count=72,role_support=int(support),rank=rank,same_cue_pairs=int(same.sum()),same_cue_abs_cosine_mean=float(np.mean(np.abs(G[i[same],j[same]]))),same_cue_abs_cosine_near_one_pairs=int(np.sum(np.abs(G[i[same],j[same]])>1-1e-12)),cross_cue_pairs=int((~same).sum()),cross_cue_abs_cosine_max=float(cross.max()),cross_cue_abs_cosine_mean=float(cross.mean()),cross_cue_abs_cosine_rms=float(np.sqrt(np.mean(cross**2))),all_offdiagonal_mean_square=rms2,welch_mean_square_lower_bound=welch)
    metrics=terminal_metrics(presented)
    req(len(all_phase)==4 and all(r["metrics"]==metrics["phases"][i]and r["rows"]==18*(i+1)and r["captures"]["events"]==54*(i+1)and r["clock"]==540*(i+1)for i,r in enumerate(all_phase)),"exact independently reconstructed phase metrics")
    def denied(r):return not any(e["stage"]=="relation_selected"and e["authority"]or e["stage"]=="relation_apical"and e["trace_status"]=="unique"for e in r["scoped"])
    rev=[r for r in rows if r["stage"]=="revocation"];req(len(rev)==2,"query and stored context revocations")
    for tag,q,s in (("query-revoked",rev[0]["source"],rev[0]["sibling"]),("stored-revoked",rev[1]["query"],rev[1]["sibling"])):
        req(denied(presented[tag,"fact",q]),"revoked current/stored context denied");inv["revoked_denials"]+=1
        z=presented[tag,"fact",s];before=presented["phase-4","fact",s]
        req(all(before[k]==z[k]for k in ("actual","ranks","receipts","events","owner_after","sidecar_after")),"unrelated sibling exact native parity");inv["sibling_parity"]+=1
    for (tag,mode,k),r in presented.items():
        if tag=="negative"or tag.startswith("future-"):
            req(denied(r),"future and negatives deny native authority");inv["future_denials"if tag.startswith("future-")else"negative_denials"]+=1
    req(inv["future_denials"]==6 and inv["negative_denials"]==5,"fixed negative authority inventory")
    for i,r in enumerate(all_phase):
        k=[f"held-{c}-0-giver" for c in (2*(i+1),2*(i+1)+1)]
        fsum=sum(presented[f"future-{i+1}","fact",x]["exact"]for x in k)if i<3 else None
        req(r["future_exact"]==fsum,"independent unacquired future exact diagnostic")
    inv["final_unique"]=sum(v[0]=="unique"for v in trace.values());inv["final_ambiguous"]=sum(v[0]=="ambiguous"for v in trace.values())
    req(len(trace)==terminal["rows"]==72 and inv["final_ambiguous"]==0 and inv["writer_join"]==216,"exact contextual trace separation")
    return dict(stats=dict(inv),axis_max_offdiag=max(offdiag),stable_anchors=9,rows=terminal["rows"],source=source_audit(start),actual_codebook=codebook,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    o=core_audit(a.raw);req(o["status"]=="INDEPENDENT_Y24_RAW_AUDIT_PASS","completed native owner")
    o["geometry"]=geometry_audit(a.raw);o["status"]="INDEPENDENT_Y24_Q8_AUDIT_PASS"
    with a.out.open("x")as f:json.dump(o,f,indent=2,sort_keys=True);f.write("\n")
    print(o["status"],o["seed"],o["regime"],o["panels"])
if __name__=="__main__":main()
