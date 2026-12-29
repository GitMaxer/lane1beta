"""Detached grounded identity/context/partner chart. No answers, logits, runtime owner.
Fixture grammar is authored and isolated; all compiler labels derive from raw observed spans.
"""
from collections import defaultdict
from dataclasses import dataclass
import hashlib,json,re,sys,time,resource
ROLES=("giver","receiver")
KINDS=("identity","context")
def sha(x):return hashlib.sha256(x).hexdigest()
def req(v,m):
    if not v:raise ValueError(m)
def canon(raw):
    req(type(raw)is bytes and 0<len(raw)<=1024 and raw.decode("utf8").strip().encode()==raw,"invalid raw")
@dataclass(frozen=True)
class Ground:
    sid:str
    group:str
    kind:str
    literal:bytes
    target:str
@dataclass(frozen=True)
class Slot:
    role:str
    start:int
    end:int
    literal:bytes
@dataclass(frozen=True)
class Observed:
    sid:str
    group:str
    raw:bytes
    boundary:int
    slots:tuple
    polarity:str
    request:str
    partner_role:str
def qual(v):
    if len(v)!=1:return None
    label,records=next(iter(v.items()))
    if len({g for g,_ in records})<2:return None
    return label,tuple(sorted(i for _,i in records))
def shape(raw,slots,first,end):
    last=first;gaps=[];kinds=[];roles=[]
    for a in sorted(slots,key=lambda x:x.start):
        req(type(a.start)is int and type(a.end)is int and first<=last<=a.start<a.end<=end and raw[a.start:a.end]==a.literal,"bad source span")
        gaps.append(raw[last:a.start]);last=a.end;roles.append(a.role)
        kinds.append("context" if a.role in ("fact_context","query_context")else "identity")
    return (tuple(gaps+[raw[last:end]]),tuple(kinds)),tuple(roles)
def seen(o):
    canon(o.raw);req(0<o.boundary<len(o.raw) and o.raw[o.boundary:o.boundary+1]==b" ","boundary")
    req(type(o.sid)is str and bool(o.sid) and type(o.group)is str and bool(o.group),"bad observation address")
    req(o.polarity in ("positive","negative")and o.request in ROLES and o.partner_role in ROLES and o.request!=o.partner_role,"bad relation labels")
    f=[s for s in o.slots if s.end<=o.boundary];q=[s for s in o.slots if s.start>=o.boundary]
    req(len(o.slots)==5 and len(f)==3 and len(q)==2 and set(x.role for x in f)=={"giver","receiver","fact_context"} and set(x.role for x in q)=={"partner","query_context"},"role inventory")
    fs,fr=shape(o.raw,f,0,o.boundary);qs,qr=shape(o.raw,q,o.boundary,len(o.raw))
    return fs,(fr,o.polarity),qs,(qr,o.request,o.partner_role)
class Compiler:
    def __init__(self,ground,obs,mode="compose"):
        req(mode in ("compose","whole","untimed","sham"),"mode");self.mode=mode
        self.g=defaultdict(lambda:defaultdict(set));self.f=defaultdict(lambda:defaultdict(set));self.q=defaultdict(lambda:defaultdict(set));self.w=defaultdict(lambda:defaultdict(set));self.evidence={}
        for g in ground:
            canon(g.literal);req(g.kind in KINDS and type(g.sid)is str and bool(g.sid) and type(g.group)is str and bool(g.group) and type(g.target)is str and bool(g.target),"ground")
            self._record(g.sid,g.group,sha(g.literal),repr((g.kind,g.target)))
            self.g[(g.kind,g.literal)][g.target].add((g.group,g.sid))
        for o in obs:
            fs,fl,qs,ql=seen(o)
            self._record(o.sid,o.group,sha(o.raw),repr((o.boundary,o.slots,o.polarity,o.request,o.partner_role)))
            rr=(o.group,o.sid)
            if mode=="sham":
                # Fixed source-disjoint label reversal, balanced support/count;
                # no test data, score, or target used to select permutation.
                roles,pol=fl;fl=(tuple(ROLES[1-ROLES.index(r)]if r in ROLES else r for r in roles),pol)
            self.f[fs][fl].add(rr);self.q[qs][ql].add(rr);self.w[(fs,qs)][(fl,ql)].add(rr)
        req(len(self.g)<=128 and len(self.f)<=64 and len(self.q)<=64 and len(self.evidence)<=2048,"bounded banks")
        self.lex={k:tuple(sorted(n for typ,n in self.g if typ==k))for k in KINDS}
        self.patterns={s:self._pattern(s)for s in set(self.f)|set(self.q)}
    def _record(self,sid,grp,h,annotation):
        row=(grp,h,sha(annotation.encode()));req(sid not in self.evidence or self.evidence[sid]==row,"conflicting source address")
        self.evidence[sid]=row
    def _pattern(self,s):
        gaps,kinds=s;parts=[]
        for i,k in enumerate(kinds):
            literals=sorted(self.lex[k],key=lambda x:(-len(x),x))
            parts+=[re.escape(gaps[i]),b"("+b"|".join(re.escape(n)for n in literals)+b")"]
        return re.compile(b"".join(parts)+re.escape(gaps[-1]))
    def _resolve(self,typ,raw):
        x=qual(self.g[(typ,raw)])
        if x is None:raise LookupError("ambiguous_or_unqualified_identity_before_transform")
        return x
    def compile(self,raw):
        try:canon(raw)
        except (ValueError,UnicodeError):return dict(status="unknown",reason="invalid_raw",authority=False)
        candidates=[]
        for fs in self.f:
            m=self.patterns[fs].match(raw)
            if m is None:continue
            for qs in self.q:
                n=self.patterns[qs].fullmatch(raw,m.end())
                if n is not None:candidates.append((fs,qs,m,n))
        if not candidates:return dict(status="unknown",reason="unseen_surface_or_identity",authority=False)
        if len(candidates)!=1:return dict(status="conflict",reason="multiple_parses",authority=False)
        fs,qs,m,n=candidates[0];resolved=[];ev=[]
        # Identity/context anchors resolved using independent evidence before roles.
        try:
            for sig,match in ((fs,m),(qs,n)):
                for i,k in enumerate(sig[1],1):
                    raw_slot=match.group(i);target,e=self._resolve(k,raw_slot);ev+=list(e)
                    resolved.append((k,target,match.start(i),match.end(i),raw_slot))
        except LookupError as e:return dict(status="conflict",reason=str(e),authority=False)
        if self.mode=="whole":
            x=qual(self.w.get((fs,qs),{}))
            if x is None:return dict(status="unknown",reason="unseen_fact_query_pair",authority=False)
            (fl,ql),e=x;ev+=list(e)
        else:
            a,b=qual(self.f[fs]),qual(self.q[qs])
            if a is None or b is None:return dict(status="conflict",reason="conflicting_source_chart",authority=False)
            (fl,e1),(ql,e2)=a,b;ev+=list(e1+e2)
        fr,pol=fl;qr,ask,partner_role=ql
        roles={r:x for r,x in zip(fr+qr,resolved)}
        if self.mode=="untimed":
            # Same supported source shapes and anchors, but positional/role
            # relation is replaced by unordered identity order; scope ignored.
            a,b=sorted([roles["giver"],roles["receiver"]],key=lambda x:x[1]);roles["giver"],roles["receiver"]=a,b
        if roles["giver"][1]==roles["receiver"][1]:return dict(status="conflict",reason="same_identity_unqualified",authority=False)
        if self.mode!="untimed":
            if roles["partner"][1]!=roles[partner_role][1]:return dict(status="conflict",reason="partner_mismatch",authority=False)
            if roles["fact_context"][1]!=roles["query_context"][1]:return dict(status="conflict",reason="context_mismatch",authority=False)
        if pol=="negative":
            return dict(status="negated",reason="observed_negative_relation_chart",authority=False)
        return dict(status="candidate",authority=False,context=roles["fact_context"][1],roles={r:roles[r][1]for r in ROLES},requested_role=ask,partner_role=partner_role,partner=roles["partner"][1],raw_sha256=sha(raw),evidence=tuple((i,self.evidence[i])for i in sorted(set(ev))),spans=[dict(role=r,kind=k,anchor=t,start=a,end=b,literal=v.decode())for r,(k,t,a,b,v)in roles.items()])

# Entirely authored synthetic fixture, independent source groups. No fixture grammar
# or answer field is available to Compiler. Templates are event input observations.
IDENTITIES=(("h0","Zél","ゼル"),("h1","Una","Уна"),("h2","Iko","李甲"),("h3","Rém","雷姆"),("h4","Nia","妮"),("h5","Koa","Коа"),("h6","Jae","재"),("h7","Miv","Мив"))
CONTEXTS=(("k0","north archive","Boreal room"),("k1","river archive","Estuary room"),("k2","east archive","Dawn room"))
I={k:tuple(x.encode()for x in aliases)for k,*aliases in IDENTITIES};C={k:tuple(x.encode()for x in aliases)for k,*aliases in CONTEXTS}
def grounding():
    out=[]
    for kind,bank in (("identity",I),("context",C)):
        for t,aliases in bank.items():
            for n in aliases:
                for j in(0,1):out.append(Ground(f"ground-{kind}-{t}-{sha(n)[:9]}-{j}",f"ground-independent-{j}",kind,n,t))
    # Authentic conflicting homonym, no context oracle can select.
    for t in("h0","h1"):
        for j in(0,1):out.append(Ground(f"ambiguous-{t}-{j}",f"ambiguity-{t}-{j}","identity",b"Ash",t))
    return out
# Explicit itemization constructs actual literal span receipts without searching a duplicated name.
def build_fact(f,g,r,c):
    if f==0:return (c,b": ",g,b" routed a docket to ",r,b".")
    if f==1:return (r,b" received a docket from ",g,b" in ",c,b".")
    if f==2:return (b"In ",c,b", ",g,b" did not route a docket to ",r,b".")
    if f==3:return (b"Within ",c,b", a docket was routed by ",g,b" to ",r,b".")
    if f==4:return (b"At ",c,b" the docket reached ",r,b" via ",g,b".")
    raise AssertionError
def build_query(q,p,c,a):
    if q==0:return (b" At ",c,b", who routed the docket to "if a=="giver"else b", who received the docket from ",p,b"?")
    if q==1:return (b" Identify origin for "if a=="giver"else b" Identify destination from ",p,b" within ",c,b"!")
    if q==2:return (b" During ",c,b" name the sender to "if a=="giver"else b" name recipient from ",p,b".")
    raise AssertionError
def observed(sid,grp,f,q,gi,ri,ci,ask,aliases=(0,0,0,1,1),override=None):
    g,r,c=I[gi][aliases[0]],I[ri][aliases[1]],C[ci][aliases[2]];pr="receiver"if ask=="giver"else"giver";pid=ri if ask=="giver"else gi
    p=I[pid][aliases[3]];qc=C[ci][aliases[4]]
    if override is not None:g,r,c,p,qc=override(g,r,c,p,qc)
    fp=build_fact(f,g,r,c);qp=build_query(q,p,qc,ask)
    # Positional spans from fixture assembly, independent of model parser.
    findex={0:{0:"fact_context",2:"giver",4:"receiver"},1:{0:"receiver",2:"giver",4:"fact_context"},2:{1:"fact_context",3:"giver",5:"receiver"},3:{1:"fact_context",3:"giver",5:"receiver"},4:{1:"fact_context",3:"receiver",5:"giver"}}[f]
    qindex={0:{1:"query_context",3:"partner"},1:{1:"partner",3:"query_context"},2:{1:"query_context",3:"partner"}}[q]
    parts=[];slots=[];offset=0
    for chunks,indices in ((fp,findex),(qp,qindex)):
        for i,b in enumerate(chunks):
            if i in indices:slots.append(Slot(indices[i],offset,offset+len(b),b))
            offset+=len(b);parts.append(b)
        if chunks is fp:boundary=offset
    return Observed(sid,grp,b"".join(parts),boundary,tuple(slots),"negative"if f==2 else"positive",ask,pr)
def dataset():
    train=[];tests=[]
    ks=tuple(I);cs=tuple(C)
    # Source-disjoint observed active/passive/explicit negative charts. Query wrappers
    # are separately witnessed; no target or expected answer field.
    for f,q in ((0,0),(1,1),(2,0),(3,2)):
        for i,gi in enumerate(ks):
            ri=ks[(i+3)%8];ci=cs[i%3]
            for ask in ROLES:
                train.append(observed(f"train-{f}-{i}-{ask}",f"source-group-{f}-{i}",f,q,gi,ri,ci,ask))
    for f,q,case in ((0,0,"familiar-chart"),(1,1,"familiar-chart"),(3,2,"familiar-chart"),(0,1,"recombined"),(1,2,"recombined"),(3,0,"recombined"),(2,2,"negation"),(4,0,"unseen-fact")):
        for i in range(0,8,2):
            for d in(0,1):
                gi,ri=ks[i+d],ks[i+1-d];ci=cs[(i+d+1)%3]
                for ask in ROLES:
                    o=observed(f"hold-{f}-{i}-{d}-{ask}",f"fresh-hold-{f}-{i}-{d}",f,q,gi,ri,ci,ask,aliases=(1,1,1,0,0))
                    expected="negated"if case=="negation"else"unknown"if case=="unseen-fact"else"candidate"
                    tests.append((case,o,dict(status=expected,context=ci,roles={"giver":gi,"receiver":ri},requested_role=ask,partner_role="receiver"if ask=="giver"else"giver",partner=ri if ask=="giver"else gi)))
    for i,case in enumerate(("wrong-partner","wrong-context","unknown-person","ambiguous-person","same-person","unknown-context")):
        gi,ri=ks[i],ks[(i+1)%8];ci=cs[i%3]
        transforms={
            "wrong-partner":lambda g,r,c,p,q:(g,r,c,I[gi][0],q),
            "wrong-context":lambda g,r,c,p,q:(g,r,c,p,C[cs[(i+1)%3]][0]),
            "unknown-person":lambda g,r,c,p,q:(b"UnknownQ",r,c,p,q),
            "ambiguous-person":lambda g,r,c,p,q:(b"Ash",r,c,p,q),
            "same-person":lambda g,r,c,p,q:(g,I[gi][1],c,p,q),
            "unknown-context":lambda g,r,c,p,q:(g,r,b"unregistered court",p,q)}
        for f,q in ((0,0),(1,1),(3,2)):
            o=observed(f"negative-{i}-{f}",f"negative-source-{i}-{f}",f,q,gi,ri,ci,"giver",override=transforms[case]);tests.append((case,o,dict(status="unknown")))
    return train,tests
def score(out,expected):
    if expected["status"]=="candidate":
        if out["status"]!="candidate":return "abstain"
        return "correct"if all(out.get(k)==v for k,v in expected.items())else"wrong"
    if expected["status"]=="negated":return "correct_negated"if out["status"]=="negated"else"false_accept"if out["status"]=="candidate"else"abstain"
    return "false_accept"if out["status"]=="candidate"else"abstain"
def main():
    start=time.monotonic();g=grounding();train,tests=dataset()
    req(not ({o.sid for o in train}&{o.sid for _,o,_ in tests}) and not ({o.raw for o in train}&{o.raw for _,o,_ in tests}),"source-disjoint raw")
    models={mode:Compiler(g,train,mode)for mode in ("compose","whole","untimed","sham")}
    hist=defaultdict(lambda:defaultdict(int));raw=[]
    for case,o,expect in tests:
        row=dict(case=case,source_id=o.sid,raw=o.raw.decode(),expected=expect,arms={})
        for mode,model in models.items():
            out=model.compile(o.raw);z=score(out,expect);hist[case][mode+":"+z]+=1
            if out["status"]=="candidate":
                assert not out["authority"] and all(o.raw[s["start"]:s["end"]]==s["literal"].encode()for s in out["spans"])
            row["arms"][mode]=dict(result=z,output=out)
        raw.append(row)
    # Actual conflicting role chart on same observed source shape; independent source
    # witness, wrong role order, compiler must refuse any positive candidate.
    first=train[0];bad_slots=tuple(Slot(ROLES[1-ROLES.index(s.role)]if s.role in ROLES else s.role,s.start,s.end,s.literal)for s in first.slots)
    bad=Observed("conflicting-new-source","independent-conflict",first.raw,first.boundary,bad_slots,first.polarity,first.request,first.partner_role)
    assert Compiler(g,train+[bad]).compile(first.raw)["status"]=="conflict"
    # Exact same grounded source duplication doesn't add independent groups.
    firstg=g[0];one=Compiler([firstg,firstg],[],mode="compose");assert qual(one.g[(firstg.kind,firstg.literal)])is None
    result=dict(ground_observations=len(g),role_observations=len(train),role_groups=len({o.group for o in train}),tests=len(tests),summary=hist,negative_controls={"conflicting_chart":"PASS","duplicate_group":"PASS"},raw=raw)
    body=json.dumps(result,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
    import zlib,base64
    print(json.dumps({k:v for k,v in result.items()if k!="raw"},sort_keys=True));print("RAW",len(body),sha(body));print(base64.b64encode(zlib.compress(body,9)).decode());print("RESOURCE",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,time.monotonic()-start)
if __name__=="__main__":main()
