"""Detached source-role compiler. No answer, target IDs, owner or native writes.
Learn supported fact/query charts from independently annotated UTF-8 observations.
Compiled candidates are NOT independent source authority and cannot be registered as witnessed.
"""
from collections import defaultdict
from dataclasses import dataclass
import hashlib, importlib.util, itertools, json, math, sys
from pathlib import Path

ROLES=("giver","receiver")
TOK_SHA="5742f08bdb8710b0d653e59f0325aae8de1bb200006b03921b573eefe09e8137"
VOCAB_SHA="196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"
MERGES_SHA="1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"
MAX_NAMES=64
MAX_CHARTS=64
MAX_RAW=1024
def sha(x):return hashlib.sha256(x).hexdigest()
def req(v,m):
    if not v:raise ValueError(m)
@dataclass(frozen=True)
class Span:
    role:str
    start:int
    end:int
    literal:bytes
@dataclass(frozen=True)
class Observation:
    source_id:str
    group:str
    raw:bytes
    fact_end:int
    spans:tuple
    requested_role:str
def valid_raw(raw):
    req(type(raw)is bytes and 0<len(raw)<=MAX_RAW and raw.decode("utf8").strip().encode("utf8")==raw,"noncanonical raw")
def specimen(o):
    valid_raw(o.raw)
    req(type(o.source_id)is str and bool(o.source_id) and type(o.group)is str and bool(o.group),"bad source")
    req(type(o.fact_end)is int and 0<o.fact_end<len(o.raw),"bad boundary")
    req(o.requested_role in ROLES and type(o.spans)is tuple and len(o.spans)==2,"bad annotation")
    spans=sorted(o.spans,key=lambda s:s.start)
    req(set(s.role for s in spans)==set(ROLES),"role multiplicity")
    for s in spans:
        req(type(s.start)is int and type(s.end)is int and 0<=s.start<s.end<=o.fact_end and o.raw[s.start:s.end]==s.literal and s.literal.decode("utf8").strip().encode("utf8")==s.literal,"bad span")
        req(sum(o.raw[i:i+len(s.literal)]==s.literal for i in range(len(o.raw)))==1,"ambiguous literal")
    a,b=spans;req(a.end<=b.start,"overlap")
    gaps=(o.raw[:a.start],o.raw[a.end:b.start],o.raw[b.end:o.fact_end])
    req(gaps[1] and o.raw[o.fact_end:].startswith(b" "),"unsupported fact/query boundary")
    return gaps,tuple(s.role for s in spans),o.raw[o.fact_end:]
def qualified(bank,key):
    # All actual admitted annotations agree, and at least two independent groups.
    labels=bank.get(key,{})
    if len(labels)!=1:return None
    label,records=next(iter(labels.items()))
    if len({g for g,_ in records})<2:return None
    return label,tuple(sorted(i for _,i in records))
class Compiler:
    def __init__(self,obs):
        self.obs=tuple(obs);self.facts=defaultdict(lambda:defaultdict(set));self.queries=defaultdict(lambda:defaultdict(set));self.whole=defaultdict(lambda:defaultdict(set));self.names=defaultdict(set)
        ids={}
        for o in self.obs:
            gaps,roles,q=specimen(o)
            req(o.source_id not in ids or ids[o.source_id]==o,"source revision conflict")
            ids[o.source_id]=o
            rec=(o.group,o.source_id)
            self.facts[gaps][roles].add(rec);self.queries[q][o.requested_role].add(rec)
            self.whole[gaps,q][(roles,o.requested_role)].add(rec)
            for s in o.spans:self.names[s.literal].add(rec)
        req(len(self.names)<=MAX_NAMES and len(self.facts)<=MAX_CHARTS and len(self.queries)<=MAX_CHARTS and len(self.obs)<=2048,"bounded chart")
        self.lex={n:tuple(sorted(i for _,i in r))for n,r in self.names.items() if len({g for g,_ in r})>=2}
        self.observed={i:{"source_id":i,"group":o.group,"raw_sha256":sha(o.raw),"annotation_sha256":sha(repr((o.fact_end,o.spans,o.requested_role)).encode())}for i,o in ids.items()}
    def candidates(self,raw):
        valid_raw(raw)
        out=[]
        for gaps in self.facts:
            for a,b in itertools.permutations(sorted(self.lex),2):
                prefix=gaps[0]+a+gaps[1]+b+gaps[2]
                if not raw.startswith(prefix):continue
                q=raw[len(prefix):]
                if q not in self.queries:continue
                if any(sum(raw[i:i+len(n)]==n for i in range(len(raw)))!=1 for n in (a,b)):continue
                starts=(len(gaps[0]),len(gaps[0])+len(a)+len(gaps[1]))
                out.append((gaps,q,(a,b),starts))
        return out
    def compile(self,raw,mode="compose"):
        try:choices=self.candidates(raw)
        except (ValueError,UnicodeError):return dict(status="unknown",reason="invalid_raw")
        if not choices:return dict(status="unknown",reason="no_supported_source_chart")
        if len(choices)!=1:return dict(status="conflict",reason="multiple_source_parses")
        gaps,q,names,starts=choices[0]
        if mode=="whole":
            x=qualified(self.whole,(gaps,q))
            if x is None:return dict(status="unknown",reason="unqualified_whole_chart")
            (roles,ask),ev=x
        elif mode=="compose":
            a=qualified(self.facts,gaps);b=qualified(self.queries,q)
            if a is None or b is None:
                return dict(status="conflict",reason="unqualified_or_conflicting_chart")
            roles,ev1=a;ask,ev2=b;ev=tuple(sorted(set(ev1+ev2)))
        else:raise ValueError("unknown mode")
        spans=tuple(Span(role,start,start+len(n),n)for role,start,n in zip(roles,starts,names))
        return dict(status="candidate",requested_role=ask,spans=spans,source_raw_sha256=sha(raw),evidence=ev,identity_evidence=tuple(self.lex[n]for n in names),evidence_records=tuple(self.observed[i]for i in sorted(set(ev).union(*(self.lex[n]for n in names)))),authority=False)
    def mean_baseline(self,raw):
        # Strong simple character trigram nearest neighbor with source literal slots removed,
        # exact known literals only. Never consumes an answer or output token.
        try:
            valid_raw(raw)
            ns=sorted((raw.find(n),n)for n in self.lex if raw.count(n)==1)
            if len(ns)!=2:return dict(status="unknown")
            skeleton=raw
            for i,n in reversed(ns):skeleton=skeleton[:i]+b"@"+skeleton[i+len(n):]
            def grams(x):
                x=b"  "+x.lower()+b"  ";return {x[i:i+3]for i in range(len(x)-2)}
            z=grams(skeleton);best=-1.;labels=set()
            for o in self.obs:
                _,roles,_=specimen(o);x=o.raw
                for span in sorted(o.spans,key=lambda s:-s.start):x=x[:span.start]+b"@"+x[span.end:]
                w=grams(x);score=len(z&w)/max(1,len(z|w))
                if score>best:best=score;labels=set()
                if score==best:labels.add((roles,o.requested_role))
            if len(labels)!=1:return dict(status="conflict")
            roles,ask=next(iter(labels));return dict(status="candidate",requested_role=ask,spans=tuple(Span(r,i,i+len(n),n)for r,(i,n)in zip(roles,ns)),authority=False)
        except (ValueError,UnicodeError):return dict(status="unknown")

class BPE:
    def __init__(self,tokenizer_path,vocab,merges):
        paths=tuple(Path(p) for p in (tokenizer_path,vocab,merges))
        req(tuple(sha(p.read_bytes())for p in paths)==(TOK_SHA,VOCAB_SHA,MERGES_SHA),"exact public source/BPE assets")
        spec=importlib.util.spec_from_file_location("public_gpt2_tokenizer",paths[0]);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        mod._init_bpe_worker(str(paths[1]),str(paths[2]))
        self.mod=mod;self.vocab,self.merges,self.cache=mod._worker_bpe_state()
        req(len(self.vocab)==50257 and len(set(self.vocab.values()))==50257,"fixed vocab")
        self.inv={i:s for s,i in self.vocab.items()}
    def encode(self,raw):
        valid_raw(raw);ids=[]
        for p in self.mod._GPT2_PAT.findall(" "+raw.decode("utf8")):
            ids.extend(self.mod._bpe_encode_piece(p,self.vocab,self.merges,self.cache))
        return tuple(ids)
    def bind(self,source_id,revision,raw,actual_ids,candidate):
        req(type(source_id)is str and 0<len(source_id)<=256 and type(revision)is int and revision>=0,"invalid current source address")
        valid_raw(raw)
        req(candidate["status"]=="candidate" and candidate["authority"] is False and candidate["source_raw_sha256"]==sha(raw),"foreign candidate")
        req(type(actual_ids)is tuple and all(type(t)is int and 0<=t<50256 for t in actual_ids)and actual_ids==self.encode(raw),"actual token mismatch")
        pieces=[bytes(self.mod._GPT2_BYTE_DECODER[c]for c in self.inv[t])for t in actual_ids]
        whole=b"".join(pieces);req(whole==b" "+raw,"actual source not reversible")
        iv=[];i=0
        for t,p in zip(actual_ids,pieces):iv.append((i,i+len(p),t));i+=len(p)
        out=[]
        for s in candidate["spans"]:
            a,b=s.start+1,s.end+1;hits=tuple((p,q,t)for p,q,t in iv if p<b and q>a)
            req(hits and raw[s.start:s.end]==s.literal and whole[a:b]==s.literal,"missing literal coverage")
            p,q=hits[0][0],hits[-1][1]
            req(p<=a<b<=q and all(c in b" \t\r\n"for c in whole[p:a]+whole[b:q]),"non-whitespace foreign bytes in BPE span")
            out.append(dict(role=s.role,start=s.start,end=s.end,literal=s.literal.decode("utf8"),token_ids=[t for _,_,t in hits],bpe_intervals=[(p,q)for p,q,_ in hits]))
        return dict(schema="role-input-candidate-v1",authority=False,status="candidate",source_id=source_id,revision=revision,source_raw_sha256=sha(raw),source_token_ids=list(actual_ids),requested_role=candidate["requested_role"],occurrences=out,evidence=list(candidate["evidence"]),identity_evidence=[list(x)for x in candidate["identity_evidence"]],evidence_records=list(candidate["evidence_records"]),qualification="requires independent current source witness; never self-register")

def _obs(key,group,raw,fact_end,annotation,ask):
    spans=[]
    for role,n in annotation:
        i=raw.index(n);spans.append(Span(role,i,i+len(n),n))
    return Observation(key,group,raw,fact_end,tuple(spans),ask)
# Independent authored synthetic source observations, not the current A2939 rows.
# The grammar below belongs solely to the fixture/oracle, not Compiler.
FACTS=(
    lambda g,r:g+b" passed a slip to "+r+b".",
    lambda g,r:b"A slip moved from "+g+b" toward "+r+b".",
    lambda g,r:r+b" was handed a slip by "+g+b".",
    lambda g,r:b"After accepting a slip, "+r+b" thanked "+g+b".",
)
QUESTIONS=(
    (b" Who passed it?",b" Who got it?"),
    (b" Identify origin.",b" Identify destination."),
    (b" Name the giver!",b" Name the receiver!"),
)
NAMES=tuple(n.encode()for n in ("Zoë","Ия","李","Áda","Noa","Milo","Ari","Emil"))
def build():
    obs=[];tests=[]
    # Fact chart and question chart from independent groups; no family3 observed.
    for f,q in ((0,0),(1,1),(2,2)):
        for i in range(len(NAMES)):
            for ask in (0,1):
                g,r=NAMES[i],NAMES[(i+3)%len(NAMES)]
                fact=FACTS[f](g,r);raw=fact+QUESTIONS[q][ask]
                obs.append(_obs(f"obs-{f}-{i}-{ask}",f"group-{f}-{i}",raw,len(fact),(("giver",g),("receiver",r)),ROLES[ask]))
    # Entirely distinct pair combinations, both directions, role requests.
    for f,q,kind in ((0,0,"known-chart"),(1,1,"known-chart"),(2,2,"known-chart"),(0,2,"recombined"),(1,0,"recombined"),(2,1,"recombined"),(3,0,"withheld-fact")):
        for i in range(0,len(NAMES),2):
            for reverse in (0,1):
                g,r=NAMES[i+reverse],NAMES[i+1-reverse]
                for ask in (0,1):
                    fact=FACTS[f](g,r);raw=fact+QUESTIONS[q][ask]
                    o=_obs(f"test-{kind}-{f}-{q}-{i}-{reverse}-{ask}","new-test",raw,len(fact),(("giver",g),("receiver",r)),ROLES[ask])
                    tests.append((kind,o,kind!="withheld-fact"))
    # Unsupported transforms: don't turn syntactic negation/ambiguity into source authority.
    for i in range(0,len(NAMES),2):
        g,r=NAMES[i:i+2]
        for kind,fact,q in (
            ("negation",g+b" did not pass a slip to "+r+b".",QUESTIONS[0][0]),
            ("unseen-punctuation",FACTS[0](g,r),b" Who passed it!"),
            ("unknown-person",FACTS[0](b"Qxz",r),QUESTIONS[0][0]),
            ("ambiguous",g+b" or "+NAMES[(i+3)%len(NAMES)]+b" passed a slip to "+r+b".",QUESTIONS[0][0]),
            ("repeated-literal",FACTS[0](g,g),QUESTIONS[0][0]),
        ):
            tests.append((kind,fact+q,False))
    return obs,tests
def canonical(x):
    if isinstance(x,Span):return dict(role=x.role,start=x.start,end=x.end,literal=x.literal.decode())
    if isinstance(x,bytes):return x.decode()
    raise TypeError(type(x))
def same(c,o):
    return c.get("requested_role")==o.requested_role and sorted(c.get("spans",()),key=lambda x:x.start)==sorted(o.spans,key=lambda x:x.start)
def run(tok,vocab,merges):
    obs,tests=build();cl=Compiler(obs);bpe=BPE(tok,vocab,merges);hist=defaultdict(lambda:defaultdict(int));raw=[]
    for kind,x,supported in tests:
        b=x.raw if isinstance(x,Observation)else x
        row=dict(kind=kind,raw=b,expected_supported=supported,outputs={})
        for mode in ("whole","compose","mean"):
            c=cl.mean_baseline(b)if mode=="mean"else cl.compile(b,mode)
            status=c["status"]
            if status=="candidate":
                semantic_ok=isinstance(x,Observation)and same(c,x)
                if supported and semantic_ok:klass="correct"
                elif supported:klass="wrong"
                elif kind=="withheld-fact" and semantic_ok:klass="unsupported_correct"
                else:klass="false_accept"
            else:klass="abstain"
            hist[kind][mode+":"+klass]+=1
            r=dict(candidate=c,outcome=klass)
            if mode=="compose"and status=="candidate":
                try:r["bpe"]=bpe.bind(x.source_id,0,b,bpe.encode(b),c)
                except (ValueError,UnicodeError)as e:r["bpe_abstain"]=str(e);hist[kind]["bpe_abstain"]+=1
                else:hist[kind]["bpe_exact"]+=1
            row["outputs"][mode]=r
        raw.append(row)
    # Independent contradictory role annotation for an existing fact signature.
    o=obs[0];bad=Observation("conflict-observed","new-independent-group",o.raw,o.fact_end,tuple(Span(ROLES[1-ROLES.index(s.role)],s.start,s.end,s.literal)for s in o.spans),o.requested_role)
    c=Compiler(obs+[bad]).compile(o.raw);req(c["status"]=="conflict","conflicting evidence accepted")
    # Duplicating one source group does not meet the two-group evidence threshold.
    tiny=Compiler([o,o]);req(tiny.compile(o.raw)["status"]!="candidate","duplicate group falsely admitted")
    good=next(x for k,x,s in tests if k=="known-chart")
    cand=cl.compile(good.raw);ids=bpe.encode(good.raw);req(bool(bpe.bind(good.source_id,0,good.raw,ids,cand)),"actual BPE agreement")
    for altered in (ids[:-1],ids[::-1]):
        try:bpe.bind(good.source_id,0,good.raw,altered,cand)
        except ValueError:pass
        else:raise AssertionError("altered IDs accepted")
    result=dict(observations=len(obs),groups=len({o.group for o in obs}),tests=len(tests),summary=hist,negative_controls={"contradiction":"PASS","duplicate_group":"PASS","truncated_or_reversed_bpe":"PASS"},raw=raw)
    return result
if __name__=="__main__":
    result=run(*sys.argv[1:]);print(json.dumps(result,default=canonical,ensure_ascii=False,sort_keys=True,separators=(",",":")))
