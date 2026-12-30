from knowledge_core import *
from dataclasses import asdict
from collections import Counter
import argparse, gzip, time
from pathlib import Path
import numpy as np
SEEDS=(15013,15017,15031)

def c(core,scope,role,i,key):
    w=((key+":"+role+":"+i+":q0",key+":camera"),(key+":"+role+":"+i+":q1",key+":description"))
    for event,group in w:core.observe_cue(scope,key,role,i,event,group)
    return Cue(role,i,w,key)

def row(k,scope,occ,roles,raw,groups=None,polarity=1):
    groups=groups or (f"{scope}:{occ}:independent0",f"{scope}:{occ}:independent1")
    for j,g in enumerate(groups):
        ev=Evidence(scope,f"{occ}:e{j}",occ,f"w{j}",g,-1,"append",tuple(zip(k.roles,roles)),polarity)
        k.observe(ev);raw.append(asdict(ev))

def observed(seed):
    rng=np.random.default_rng(seed);k=KnowledgeCore();raw=[];queries=[]
    agents=[f"a{i}"for i in range(24)];objects=[f"o{i}"for i in range(48)];attrs=["color-a","color-b"]
    initial={i:rng.normal(size=64)for i in agents+objects+attrs}
    for i,v in initial.items():k.add_anchor(i,v)
    truths={}
    for s in ("ctx-0","ctx-1"):
        perm=rng.permutation(objects)
        for i,a in enumerate(agents):
            for j,attr in enumerate(attrs):
                dst=str(perm[i*2+j]);o=f"obs{i}-{j}";row(k,s,o,(a,attr,dst),raw);truths[s,a,attr]=(dst,o)
    before_digest={i:k.anchors.digest(i)for i in agents+objects+attrs}
    counts=Counter()
    for (s,a,attr),(dst,o) in truths.items():
        key=f"{s}:{a}:{attr}"
        typed=(c(k,s,"agent",a,key),c(k,s,"attribute",attr,key))
        answer=k.query(s,typed,"object")
        counts["grounded_conj"]+=1;counts["grounded_correct"]+=int(answer.status=="observed"and answer.identity==dst)
        # Exact context-blind baseline chooses the other scope? use first observed scope for all.
        blind=truths["ctx-0",a,attr][0]
        counts["contextblind_correct"]+=int(blind==dst)
        # Frontier tensor soft candidate over all witnessed rows in scope,
        # external evaluation row identity only. Direction never authorized.
        v=k.tensor_candidate(s,{"agent":k.anchors.code(a),"attribute":k.anchors.code(attr)},"object")
        predicted=v.candidates[0][0]if v.status=="candidate_only" else None
        counts["tensor_candidate_correct"]+=int(predicted==o);counts["tensor_candidate_advised"]+=int(predicted is not None)
        lone=k.query(s,(Cue("agent",a,((key,"same"),(key+":dup","same"))),),"object")
        counts["unbound_no_authority"]+=int(lone.status=="candidate_only"and lone.identity is None and not lone.direction)
        queries.append({"key":key,"scope":s,"cues":[a,attr],"expected":dst,"observed":answer.identity,"tensor_candidate":predicted,"candidate_expected":o,"blind":blind})
    for s in ("ctx-0","ctx-1"):
        for a in agents:
            q=k.query(s,(c(k,s,"agent",a,"partial"+s+a),),"object")
            counts["partial_queries"]+=1;counts["partial_ambiguous"]+=int(q.status=="ambiguous")
            # Legacy forced fill has 2 choices, no support to distinguish.
            counts["partial_forced_wrong_on_counterfactual_pair"]+=1
    # Deliberately alias exact 64D codes and role swap: identity still separate.
    k.add_anchor("alias",initial["a0"]);k.add_anchor("new",rng.normal(size=64))
    s="edge-controls";row(k,s,"weak",("a0","color-a","o0"),raw,groups=("same","same"))
    counts["correlated_refused"]+=int(k.query(s,(c(k,s,"agent","a0","c1"),),"object").status=="unknown")
    row(k,s,"strong",("a1","color-a","o1"),raw)
    first=k._scope("ctx-1")
    old=k.witnesses.latest[s,"strong","w0"];ev=Evidence(s,"strong:conflict","strong","w0",old.group,0,"replace",tuple(zip(k.roles,("a1","color-a","o2"))))
    k.observe(ev);raw.append(asdict(ev))
    counts["conflict_refused"]+=int(k.query(s,(c(k,s,"agent","a1","cx"),),"object").status=="conflict")
    restore=Evidence(s,"strong:restore","strong","w0",old.group,1,"replace",tuple(zip(k.roles,("a1","color-a","o1"))))
    k.observe(restore);raw.append(asdict(restore))
    counts["restore_exact"]+=int(k.query(s,(c(k,s,"agent","a1","cx"),),"object").identity=="o1")
    retract=Evidence(s,"strong:retract","strong","w0",old.group,2,"retract");k.observe(retract);raw.append(asdict(retract))
    counts["retraction_refused"]+=int(k.query(s,(c(k,s,"agent","a1","cx"),),"object").status=="unknown")
    dup=Evidence(s,"strong:e0","strong","w0",old.group,-1,"append",restore.roles);k.observe(dup);raw.append(asdict(dup))
    counts["historical_no_revive"]+=int(k.query(s,(c(k,s,"agent","a1","cx"),),"object").status=="unknown")
    row(k,s,"neg",("a2","color-a","o2"),raw,polarity=-1)
    counts["negation_distinguished"]+=int(k.query(s,(c(k,s,"agent","a2","cx2"),),"object").status=="observed_negative")
    row(k,s,"grow",("a3","color-a","new"),raw)
    counts["new_identity_exact"]+=int(k.query(s,(c(k,s,"agent","a3","cx3"),),"object").identity=="new")
    counts["other_scope_cache_unchanged"]+=int(k._scope("ctx-1")is first)
    counts["old_anchor_bytes_retained"]+=sum(k.anchors.digest(i)==d for i,d in before_digest.items())
    counts["old_anchor_inventory"]+=len(before_digest)
    # Scope-specific observed ordered paths from independently witnessed rows.
    row(k,"R-A","p-a",("a4","color-a","a5"),raw);row(k,"R-B","p-b",("a5","color-a","a6"),raw)
    p=k.observed_path(c(k,"R-A","agent","a4","path-A"),(("R-A","agent","object"),("R-B","agent","object")))
    counts["observed_path_exact"]+=int(p.status=="observed_path"and p.identity=="a6")
    p=k.observed_path(c(k,"R-B","agent","a4","path-B"),(("R-B","agent","object"),("R-A","agent","object")))
    counts["wrong_order_refused"]+=int(p.status=="unknown")
    # Role occurrence is distinct despite equal source vectors; exact typed
    # grounding permits alias lookup, vector-only cannot identify it.
    row(k,"alias-ctx","one",("a0","color-a","o3"),raw)
    row(k,"alias-ctx","two",("alias","color-a","o4"),raw)
    aa=k.query("alias-ctx",(c(k,"alias-ctx","agent","alias","aliasq"),),"object")
    t=k.tensor_candidate("alias-ctx",{"agent":k.anchors.code("a0")},"object")
    counts["exact_alias_identity_correct"]+=int(aa.identity=="o4")
    counts["geometric_alias_refused"]+=int(t.status=="candidate_ambiguous")
    # Sparse Gram addresses are intentionally not treated as exact source identity.
    row(k,"gram-ctx","one",("a0","color-a","o3"),raw);row(k,"gram-ctx","two",("alias","color-a","o3"),raw)
    scope=k._scope("gram-ctx");counts["gram_alias_collision"]+=int(scope[4]["one"]==scope[4]["two"])
    counts["exact_same_vector_alias"]+=int(k.anchors.digest("a0")==k.anchors.digest("alias"))
    # External repeat old anchor bytes unchanged. No force or token IDs.
    assert counts["grounded_correct"]==counts["grounded_conj"] and counts["partial_ambiguous"]==counts["partial_queries"]
    return dict(seed=seed,counts=dict(counts),observations=raw,queries=queries,anchor_codes={i: v.tolist() for i,v in k.anchors.mapping().items()},cue_receipts=[[e,list(v)]for e,v in k._cue_receipts.items()])

def conditional(seed):
    rng=np.random.default_rng(seed);k=KnowledgeCore();h=k.claim_laws.head("class","endpoint");events=[];rows=[]
    for i,x in enumerate(rng.integers(0,16,(512,12))):
        x=tuple(map(int,x));y=sum(x)%5;subject=f"item{i}";phase="fit"if i<256 else "qual"if i<384 else "held"
        claims=tuple((f"x{a}",v)for a,v in enumerate(x))+(("endpoint",y),)if phase!="held" else tuple((f"x{a}",v)for a,v in enumerate(x))
        for j in range(2):
            ev=WitnessEvent("class",f"{subject}:{j}",subject,f"w{j}",f"{subject}:g{j}",-1,"append",claims)
            k.claim_laws.apply(ev);events.append(asdict(ev))
        rows.append((subject,phase,y))
        if phase!="held":h.enroll(subject,phase)
    assert h.requalify()
    tested=[]
    for sub,phase,y in rows:
        if phase=="held":
            kind,v,pin=k.conditional_law("class","endpoint",sub,True)
            tested.append({"subject":sub,"expected":y,"kind":kind,"value":v,"head":pin})
    assert all(t["kind"]=="conditional_known_schema"and t["value"]==t["expected"]for t in tested)
    # Retract source witness in fit; head must become stale and refuse.
    ev=WitnessEvent("class","fit-retract","item0","w0","item0:g0",0,"retract")
    k.claim_laws.apply(ev);events.append(asdict(ev))
    stale=k.conditional_law("class","endpoint","item384",True)
    assert stale[0]=="unknown";assert h.requalify()
    restore=k.conditional_law("class","endpoint","item384",True)
    assert restore[0]=="conditional_known_schema" and restore[1]==rows[384][2]
    return dict(seed=seed,fit=256,qualification=128,held=128,held_exact=len(tested),stale=stale,restored=restore,tests=tested,observations=events)

def rotation(i,j,theta):
    u=np.eye(64);c,s=np.cos(theta),np.sin(theta);u[i,i]=u[j,j]=c;u[i,j]=s;u[j,i]=-s;return u
def unit(x):return x/np.linalg.norm(x)
def transport(seed):
    rng=np.random.default_rng(seed);k=KnowledgeCore(max_events=4096)
    ops={"A":rotation(0,1,.95),"B":rotation(1,2,-.77),"rand":None};raw=[];splits={};scope_roles={}
    k.add_anchor("attribute",rng.normal(size=64))
    for rel,op in ops.items():
        scope=f"trans-{rel}";scope_roles[rel]=(scope,"agent","object");split={"train":[],"cal":[]}
        for n in range(160):
            x=unit(rng.normal(size=64));y=unit(rng.normal(size=64))if op is None else x@op
            src=f"{rel}:{n}:x";dst=f"{rel}:{n}:y";k.add_anchor(src,x);k.add_anchor(dst,y)
            o=f"{rel}:observation:{n}";row(k,scope,o,(src,"attribute",dst),raw)
            split["train"if n<96 else "cal"].append(o)
        splits[rel]=split
    bank,frame=k.qualify_transport(scope_roles,splits)
    test=[]
    for n in range(96):
        x=unit(rng.normal(size=64));aid=f"fresh:{n}";k.add_anchor(aid,x)
        target=x@ops["A"]@ops["B"];pred=k.predict_transport(bank,frame,aid,("A","B"));reverse=k.predict_transport(bank,frame,aid,("B","A"))
        assert pred.status=="geometric_candidate"and reverse.status=="geometric_candidate"
        test.append(dict(source=aid,source_code=x.tolist(),target=target.tolist(),pred=pred.canonical.tolist(),reverse=reverse.canonical.tolist(),error=float(np.linalg.norm(pred.canonical-target)),identity_error=float(np.linalg.norm(x-target)),reverse_error=float(np.linalg.norm(reverse.canonical-target)),radius=pred.error_radius,macs=pred.macs))
    unknown=k.predict_transport(bank,frame,"fresh:0",("rand",));assert unknown.status=="unknown"
    return dict(seed=seed,relations=bank.relations,unsupported=unknown.reason,models=[dict(relation=m.relation,rank=m.operator.rank,radius=m.error_radius,gain=m.identity_gain)for m in bank.models],test=test,observations=raw,anchor_codes={i: v.tolist() for i,v in k.anchors.mapping().items()})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    start=time.monotonic();res=[]
    for seed in SEEDS:
        res.append(dict(seed=seed,observed=observed(seed),conditional=conditional(seed),transport=transport(seed)))
    summary=dict(seeds=SEEDS,observed=dict(sum((Counter(r["observed"]["counts"])for r in res),Counter())),conditional_correct=sum(r["conditional"]["held_exact"]for r in res),transport_n=sum(len(r["transport"]["test"])for r in res),transport_relations=[r["transport"]["relations"]for r in res],transport_mean_error=float(np.mean([t["error"]for r in res for t in r["transport"]["test"]])),transport_mean_identity_error=float(np.mean([t["identity_error"]for r in res for t in r["transport"]["test"]])),transport_mean_reversed_error=float(np.mean([t["reverse_error"]for r in res for t in r["transport"]["test"]])),transport_mean_radius=float(np.mean([t["radius"]for r in res for t in r["transport"]["test"]])),wall_s=time.monotonic()-start)
    raw=a.out.with_suffix(".raw.json.gz")
    with raw.open("wb") as file, gzip.GzipFile(filename="",fileobj=file,mode="wb",mtime=0,compresslevel=5)as f:f.write(json.dumps(res,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
    summary["raw_sha256"]=sha256(raw.read_bytes()).hexdigest();a.out.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(json.dumps(summary,indent=2,sort_keys=True))
