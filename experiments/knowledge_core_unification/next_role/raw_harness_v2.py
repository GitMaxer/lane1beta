"""Independent authored fixture and exact relational-set oracle. Run after raw bridge module."""
import random
import math
import unittest
from dataclasses import asdict
NAMES=(
 ("Aró","Bex","Cind","Drel","Evar","Fyn","Gell","Hest","Ivar","Jurn","Kest","Lorn"),
 ("alder fin","brass seed","copper ash","dawn reed","elm shell","faint stone","glass fern","hollow leaf","indigo dust","jade moon","kind rain","lilac thread"),
 ("amber! leaf","blue múun","cold thread","dusk glass","even reed","fine ash","gold fern","hazy cloud","iris seed","jade salt","keen shell","low rain"))
CONTEXT=(("Hall","Nook"),("quiet hall","little nook"),("east vault","west vault"))
ROLES=("actor#0","actor#1","object#0","attribute#0","location#0")
F=(
 lambda c,a:(f"{c} records {a[0]} beside {a[1]} carrying {a[3]} {a[2]} at {a[4]}",("context",ROLES[0],ROLES[1],ROLES[3],ROLES[2],ROLES[4]),1),
 lambda c,a:(f"At {a[4]} within {c}, {a[2]} of {a[3]} goes from {a[0]} with {a[1]}",(ROLES[4],"context",ROLES[2],ROLES[3],ROLES[0],ROLES[1]),1),
 lambda c,a:(f"{c} denies {a[0]} beside {a[1]} carrying {a[3]} {a[2]} at {a[4]}",("context",ROLES[0],ROLES[1],ROLES[3],ROLES[2],ROLES[4]),-1))
Q=(
 lambda c,a:(f"Within {c}, {a[0]} sent {a[2]} with {a[1]}; which tone?",("context",ROLES[0],ROLES[2],ROLES[1]),ROLES[3],1),
 lambda c,a:(f"For {c}, {a[1]} and {a[0]} sent {a[2]}; which tone?",("context",ROLES[1],ROLES[0],ROLES[2]),ROLES[3],1),
 lambda c,a:(f"At {c}, the thing {a[0]} sent with {a[1]} was {a[2]}; which tone?",("context",ROLES[0],ROLES[1],ROLES[2]),ROLES[3],1),
 lambda c,a:(f"In {c}, {a[0]} carried {a[3]} {a[2]} with whom?",("context",ROLES[0],ROLES[3],ROLES[2]),ROLES[1],1),
 lambda c,a:(f"Where in {c} did {a[0]} and {a[1]} carry {a[2]} of {a[3]}?",("context",ROLES[0],ROLES[1],ROLES[2],ROLES[3]),ROLES[4],1),
 lambda c,a:(f"Within {c}, {a[0]} with {a[1]} denied {a[2]}; which tone?",("context",ROLES[0],ROLES[1],ROLES[2]),ROLES[3],-1),
 lambda c,a:(f"{a[0]} sent {a[2]} with {a[1]}; which tone?",(ROLES[0],ROLES[2],ROLES[1]),ROLES[3],1),
 lambda c,a:(f"Concerning {a[1]} and {a[0]} of {c}, hue of {a[2]} requested?",(ROLES[1],ROLES[0],"context",ROLES[2]),ROLES[3],1))
def trans(text,seq):
    for x in seq:
        if x=="A":text+="!"
        if x=="B":text=text.replace("sent","delivered")
        if x=="C":text=text.replace("delivered","returned")
        if x=="D":text=text.replace("which tone?","which tone, not?")
    return text
def fixture(seed):
    R=random.Random(seed);g=np.random.default_rng(seed);core=RawRoleCore(ROLES,max_sources=4096)
    identity=list(range(12));R.shuffle(identity)
    E=lambda i:"E"+str(identity[i]); C=lambda c:"C"+str(c)
    vectors=g.normal(size=(14,64));vectors[5]=vectors[4]
    for i in range(12):core.add_anchor(E(i),vectors[i])
    for c in range(2):core.add_anchor(C(c),vectors[12+c])
    source_log=[];counter=0
    def add(kind,subject,group,payload,witness=None,revision=0,operation="append",event=None):
        nonlocal counter
        counter+=1;event=event or "ev"+str(counter);witness=witness or "wit"+str(counter)
        r=Source(event,witness,group,subject,kind,revision,operation,payload);core.apply(r);source_log.append(asdict(r));return r
    def spans(raw,p):
        # Independent actual physical literal pairing, not the bridge tokenizer.
        rows=[];items=[(v,E(i),"identity")for i,v in enumerate(NAMES[p])]+[(v,C(i),"context")for i,v in enumerate(CONTEXT[p])]
        for lit,anchor,kind in items:
            start=0
            while True:
                k=raw.find(lit,start)
                if k<0:break
                start=k+len(lit)
                if k and raw[k-1].isalnum() or start<len(raw) and raw[start].isalnum():continue
                rows.append(dict(literal=lit,byte_start=len(raw[:k].encode()),byte_end=len(raw[:start].encode()),anchor=anchor,kind=kind))
        return sorted(rows,key=lambda x:x["byte_start"])
    for p in range(3):
        for i,v in enumerate(NAMES[p]):
            for group in ("sensor-A","sensor-B"):add("ground","alias:"+v,group,dict(literal=v,anchor=E(i),kind="identity"))
        for c,v in enumerate(CONTEXT[p]):
            for group in ("sensor-A","sensor-B"):add("ground","alias:"+v,group,dict(literal=v,anchor=C(c),kind="context"))
    def render(f,p,c,a):return f(CONTEXT[p][c],[NAMES[p][i] for i in a])
    def chart(form,f,p,c,a,group,stage="fit",seq=(),slots_override=None):
        z=render(F[f] if form=="fact" else Q[f],p,c,a)
        raw,slots,pol=(z[0],z[1],z[2]) if form=="fact" else (z[0],z[1],z[3]);dest=None if form=="fact" else z[2];raw=trans(raw,seq)
        if slots_override:slots=slots_override
        return add("chart","chart:"+form+":"+str(f),group,dict(raw=raw,form=form,slots=list(slots),destination=dest,polarity=pol,stage=stage,spans=spans(raw,p)))
    for f in range(3):
        for j in range(2):chart("fact",f,j,0,[0,1,2,4,6],"fact-chart-"+str(j))
    for f in range(7):
        for j in range(2):chart("query",f,j,0,[0,1,2,4,6],"query-chart-"+str(j))
    # Actual source chart observations for both ordered edit paths, distinct fit/cal groups.
    path_log=[];closure_sources=[]
    for f in (0,1):
        for stage,p in (("fit",0),("cal",1)):
            a=[0,1,2,4,6] if p==0 else [1,2,3,5,7]
            for seq in (("A",),("B",),("A","B"),("B","A")):
                refs=[]
                for j in range(len(seq)+1):
                    s=chart("query",f,p,p%2,a,stage+"-group-"+str(f)+"-"+str(j),stage,seq[:j]);refs.append(s.event)
                    if len(seq)==2:closure_sources.append(s)
                core.register_path(tuple(refs));path_log.append(refs)
    # A witnessed noncommuting overlap: returning is source-observed reversed role structure.
    base_chart=chart("query",0,0,0,[0,1,2,4,6],"overlap-0","fit")
    mid=chart("query",0,0,0,[0,1,2,4,6],"overlap-1","fit",("B",))
    raw,slots,dest,pol=render(Q[0],0,0,[0,1,2,4,6]);revslots=tuple(ROLES[1] if x==ROLES[0] else ROLES[0] if x==ROLES[1] else x for x in slots)
    end=chart("query",0,0,0,[0,1,2,4,6],"overlap-2","fit",("B","C"),revslots)
    overlap_rejected=False
    try:core.register_path((base_chart.event,mid.event,end.event))
    except ValueError:overlap_rejected=True
    # Actual independent raw source facts with no per-fact hidden role mapping.
    facts=[]
    def fact(o,c,a,f=0,groups=("camera","witness"),revision=0):
        raw,slots,pol=render(F[f],2,c,a)
        rr=[add("fact",o,group,dict(raw=raw,scope=C(c),spans=spans(raw,2))) for group in groups]
        facts.append(dict(o=o,c=c,a=list(a),pol=pol,refs=[r.event for r in rr]));return rr
    fact("o0",0,[0,1,2,4,6]);fact("o1",0,[1,0,2,5,6],1);fact("o2",0,[0,0,3,7,8])
    fact("o3",1,[0,1,2,9,6]);fact("o4",0,[0,1,2,10,7],2);fact("o5",0,[0,1,2,4,6],1)
    fact("o6",0,[2,3,4,8,9]);fact("o7",0,[2,3,4,11,10]);fact("o8",1,[8,9,10,3,11]);fact("o9",1,[8,9,10,3,11],2)
    fact("weak0",1,[4,5,6,7,8]);fact("weak1",1,[4,5,6,11,8],0,("same-group","same-group"))
    # Random independent occurrence stream in a shared world, all actual source facts.
    for i in range(30):
        c=R.randrange(2);a=R.sample(range(12),5);fact("random"+str(i),c,a,2 if i%7==0 else i%2)
    queries=[]
    def register_query(panel,f,c,a,expected=None,seq=(),groups=("question-A","question-B")):
        raw,slots,dest,pol=render(Q[f],2,c,a);raw=trans(raw,seq);qid="q"+str(len(queries))
        rr=[add("query",qid,group,dict(raw=raw,spans=spans(raw,2))) for group in groups]
        if expected is None:
            rolemap={r:a[i]for i,r in enumerate(ROLES)};cue={r:rolemap[r]for r in slots if r!="context"};dst=ROLES.index(dest)
            rel=[v for v in facts if v["c"]==c and all(v["a"][ROLES.index(r)]==value for r,value in cue.items())]
            conflict=any(x["a"]==y["a"] and x["pol"]!=y["pol"] for x in rel for y in rel)
            weak=[v for v in rel if v["o"]=="weak1" and v["pol"]==pol]
            qualified=[v for v in rel if v["pol"]==pol and v["o"]!="weak1"]
            ids={v["a"][dst]for v in qualified};weakids={v["a"][dst]for v in weak}
            if conflict:expected=("conflict",None)
            elif ids and weakids-ids:expected=("insufficient_evidence",None)
            elif not ids:expected=("observed_negative",None) if pol==1 and any(v["pol"]==-1 and v["o"]!="weak1" for v in rel) else ("unknown",None)
            elif len(ids)>1:expected=("ambiguous",None)
            else:expected=("observed" if pol==1 else "observed_negative",E(next(iter(ids))))
        queries.append(dict(panel=panel,id=qid,raw=raw,expected=expected,refs=[r.event for r in rr]))
    for f,c,a,p in [(0,0,[0,1,2,4,6],"swap0"),(0,0,[1,0,2,5,6],"swap1"),(0,0,[0,0,3,7,8],"multiplicity"),(0,1,[0,1,2,9,6],"context"),(3,0,[0,1,2,4,6],"inverse"),(4,0,[0,1,2,4,6],"conjunction"),(5,0,[0,1,2,10,7],"negative"),(0,0,[2,3,4,8,9],"ambiguity"),(0,1,[8,9,10,3,11],"conflict"),(0,1,[4,5,6,7,8],"weak-alt")]:
        register_query(p,f,c,a)
    register_query("combined-edit",2,0,[0,1,2,4,6],seq=("A","B"))
    register_query("combined-reverse",2,0,[1,0,2,5,6],seq=("B","A"))
    register_query("single-edit",2,0,[0,1,2,4,6],seq=("A",))
    register_query("overlap-unseen",2,0,[0,1,2,4,6],("unknown",None),("B","C"))
    register_query("unseen-negation-edit",2,0,[0,1,2,4,6],("unknown",None),("D",))
    register_query("held-family",7,0,[0,1,2,4,6],("unknown",None))
    register_query("missing-context",6,0,[0,1,2,4,6],("unknown_scope",None))
    register_query("weak-query",0,0,[0,1,2,4,6],("no_authority",None),groups=("same","same"))
    for i in range(30):
        v=R.choice(facts);a=v["a"][:];c=v["c"] if i%5 else 1-v["c"];f=i%6
        if i%7==0:a[0],a[1]=a[1],a[0]
        if f==2 and i%2:seq=("A","B")
        else:seq=()
        register_query("random",f,c,a,seq=seq)
    counts={str(d):dict(correct=0,wrong=0,refused=0) for d in (0,1,2)}
    for q in queries:
        q["arms"]={}
        for d in (0,1,2):
            r=core.ask(q["id"],q["raw"],d);expected=q["expected"];ok=(r["status"],r["identity"])==tuple(expected)
            z=counts[str(d)];z["correct" if ok else "wrong" if r["status"] in ("observed","observed_negative") else "refused"]+=1
            q["arms"][str(d)]=dict(result=r,ok=ok)
    # Actual revocation of one combined-order calibration path source invalidates closure if no independent equivalent survives.
    target=next(q for q in queries if q["panel"]=="combined-edit");receipt=core.ask(target["id"],target["raw"]);valid_before=core.validate(receipt)
    # Retract all calibration sources for combined paths; single edit witnesses remain.
    for s in closure_sources:
        if s.payload["stage"]=="cal":add("chart",s.subject,s.group,{},s.witness,1,"retract")
    stale=not core.validate(receipt);after=core.ask(target["id"],target["raw"])
    # Actual query witness revocation independently removes source authority.
    target2=next(q for q in queries if q["panel"]=="swap0");r2=core.ask(target2["id"],target2["raw"]);w=core._events[target2["refs"][0]];add("query",w.subject,w.group,{},w.witness,1,"retract");after_query=core.ask(target2["id"],target2["raw"])
    other=next(q for q in queries if q["panel"]=="conjunction");old_fact=core.ask(other["id"],other["raw"]);old_w=next(s for s in core._active("fact") if s.subject=="o0");add("fact",old_w.subject,old_w.group,{},old_w.witness,1,"retract");after_fact=core.ask(other["id"],other["raw"]);fact_stale=not core.validate(old_fact)
    # New actual alias disagreement quarantines old source rather than relocating its opaque identity.
    lit=NAMES[2][0];add("ground","alias:"+lit,"foreign",dict(literal=lit,anchor=E(6),kind="identity"));alias_after=core.ask(other["id"],other["raw"])
    return dict(seed=seed,identity=identity,source_log=source_log,anchors={k:list(v)for k,v in core._anchors.items()},paths=path_log,facts=facts,queries=queries,counts=counts,overlap_rejected=overlap_rejected,lifecycle=dict(valid_before=valid_before,stale=stale,after_combination=after,old_query=r2,after_query=after_query,old_fact=old_fact,after_fact=after_fact,fact_stale=fact_stale,alias_after=alias_after))
def run():
    return [fixture(s)for s in (1123,1129,1151)]
