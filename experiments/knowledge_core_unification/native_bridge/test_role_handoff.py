"""Cross-language interoperability: actual JS source query receipt to Python
native adapter; explicit synthetic alignment/authorization, no native output.
"""
from pathlib import Path
import subprocess,json,gzip
from collections import Counter
import numpy as np
from native_role_bridge import Authority,Source,Occurrence,Observation,ExpressionGrant,Calibration,plan,query_sha
ROOT=Path(__file__).resolve().parents[1]
def distinct_sources(data,event_rows,request_id,question):
    sources={}
    def add(i,rev,raw):
        r=Source(i,rev,raw.encode("utf-8"))
        if i in sources:assert sources[i]==r
        sources[i]=r
    for g in data["ground"]:add(g["source_id"],1,g["literal"])
    for q in data["charts"]:add(q["source_id"],q["revision"],q["raw"])
    for e in event_rows:
        r=e["r"];add(r["source_id"],r["revision"],r["raw"])
    add(request_id,1,question)
    return list(sources.values())
def run():
    actual=[json.loads(line)for line in subprocess.check_output(["node",str(ROOT/"role/replay_for_bridge.js")]).splitlines()]
    result=[];counts=Counter()
    for data in actual:
        seed=data["seed"];old=json.loads(gzip.open(ROOT/"role"/f"raw_{seed}.json.gz","rb").read())
        # Fresh Node execution above is independently rederived from executed
        # exact role core, not merely a copied receipt.
        rng=np.random.default_rng(seed+100000);U=np.linalg.qr(rng.normal(size=(64,16)))[0]
        anchor={}
        for g in data["ground"]:
            if g["kind"]=="identity":
                x=np.array(g["direction"])
                if g["anchor_id"]in anchor:assert np.array_equal(anchor[g["anchor_id"]],x)
                anchor[g["anchor_id"]]=x
        obs=[[],[]];owner="1"*64;runtime="2"*64
        for a,x in sorted(anchor.items()):
            for j in range(3):
                q=np.asarray(U@x+.001*rng.normal(size=64),np.float32)
                o=Observation(f"paired:{a}:{j}",a,f"input:{a}:{j}",1,f"lexical-context:{j}",tuple(x.tolist()),tuple(q.tolist()),query_sha(q),owner,runtime,"synthetic_fixture")
                obs[j==2].append(o)
        cal=Calibration.fit(*obs,scope="synthetic_fixture")
        base=np.asarray(rng.normal(size=64),np.float32)
        for qkind,ekind in (("evals","factRows"),("randomQueries","randomEvents")):
            event_rows=data[ekind][:10] if ekind=="factRows" else data[ekind]
            # Fixed panels execute before lifecycle add(o10) and revision2;
            # using future rows in earlier authority is invalid replay.
            for a,b in zip(old[qkind],data[qkind],strict=True):
                prior=a["arms"]["authority"]["r"];current=b["arms"]["authority"]["r"]
                question=current["query_raw"];role=current.get("destination_role");status=current["status"];policy=current.get("evidence",{}).get("requested_polarity")
                counts["queries"]+=1
                ctx={g["anchor_id"]for g in data["ground"]if g["kind"]=="context"and g["literal"]in question}
                ctx=next(iter(ctx))if len(ctx)==1 else "unresolved"
                occ=[]
                for e in event_rows:
                    r=e["r"];o=e["out"]
                    if o.get("context_id")!=ctx or role not in o.get("binding",{}):continue
                    span=o["binding"][role]
                    # Independent actual fact row span, not the candidate's copy.
                    occ.append(Occurrence(r["occurrence_id"],r["source_id"],r["revision"],ctx,span["anchor_id"],tuple(span["direction"]),(span["literal"],span["byte_start"],span["byte_end"])))
                request_id=f"request:{seed}:{qkind}:{a['id']}"
                authority=Authority(distinct_sources(data,event_rows,request_id,question),occ,ctx,current["authority_revision"])
                granted=status=="addressed"and policy=="positive"and ctx!="unresolved"
                # External fixture grant, not inferred operational intention.
                grant=ExpressionGrant(question,role,ctx,request_id,1,(question,0,len(question.encode())))if granted else None
                kw=dict(owner_sha=owner,runtime_sha=runtime,scope="synthetic_fixture")
                p=plan(base,0,0,prior,current,authority,grant,cal,**kw)
                counts["positive_typed_grants"]+=int(granted);counts["aligned_proposals"]+=int(p.changed)
                if granted and not p.changed:counts["qualified_but_refused"]+=1
                if not granted:
                    assert not p.changed and np.array_equal(p.query,base)
                    counts["no_authority_exact_stock"]+=1
                if granted:
                    for alt in (plan(base,0,0,prior,current,authority,None,cal,**kw),plan(base,1,1,prior,current,authority,grant,cal,**kw),plan(base,0,0,prior,current,authority,grant,cal,owner_sha=owner,runtime_sha=runtime,scope="native_component")):
                        assert not alt.changed and np.array_equal(alt.query,base)
                    counts["no_grant_continuation_scope_exact_stock"]+=3
                    bad=json.loads(json.dumps(prior));bad["authority_revision"]+=1
                    fail=plan(base,0,0,bad,current,authority,grant,cal,**kw)
                    assert not fail.changed and np.array_equal(fail.query,base);counts["stale_exact_stock"]+=1
                result.append(dict(seed=seed,panel=qkind,id=a["id"],role_status=status,typed_grant=granted,proposal=p.status,changed=p.changed))
    print(json.dumps(dict(counts=dict(counts),rows=result),indent=2,sort_keys=True))
    return counts
if __name__=="__main__":run()
