#!/usr/bin/env python3
"""HMCE detached authored-text / typed evidence qualification reference.
No native decoder, source authority, or truth decision. Grounded evidence is
an explicit observation contract, not model confidence or external truth.
"""
import argparse, hashlib, itertools, json, math, random, re
from collections import Counter, defaultdict
from dataclasses import dataclass

AXES=("mood","polarity","style","orientation")
LEVELS=(("assert","question","hypothesis"),("positive","negative"),("literal","metaphor","irony"),("forward","reverse"))
SEEDS=(4513,4517,4523)
STYLES={
"train":(("Report:","Record report:"),("Query:","Query note:"),("Perhaps:","Perhaps note:")),
"cal":(("Report note:","Written report:"),("Open query:","Query memo:"),("Perhaps briefly:","Perhaps record:")),
"held":(("Incoming report:","Report journal:"),("Urgent query:","Query journal:"),("Perhaps tomorrow:","Perhaps journal:")),
"ood":(("It is alleged:","According to rumor:"),("Would you check:","Could this be:"),("Suppose:","Imagine:"))}
FIG={
"train":(("plain account","plain statement"),("figurative comparison","figurative image"),("sarcastic aside","sarcastic reply")),
"cal":(("plain description","plain note"),("figurative phrase","figurative note"),("sarcastic note","sarcastic remark")),
"held":(("plain message","plain dispatch"),("figurative dispatch","figurative message"),("sarcastic dispatch","sarcastic message")),
"ood":(("verbatim scene","direct words"),("a symbolic picture","a poetic analogy"),("tongue in cheek","a mocking wink"))}
NAMES={"train":("Noma","Pex","Liri","Zan","Tav","Luo"),"cal":("Élo","Mío","Rin","Vey"),"held":("Åse","Zoë","李","Ива","Mṛ","Αδα"),"ood":("雪","Émile","Юн","Σοφία")}
def sha(b):return hashlib.sha256(b).hexdigest()
def fail(v,m):
    if not v:raise ValueError(m)
def features(text):
    words=re.findall(r"\w+|[!?]",text.casefold(),re.UNICODE)
    return Counter(words+["bigram:"+a+" "+b for a,b in zip(words,words[1:])])
def held_combo(y):
    # Predeclared conjunction withheld from training, all single axis levels exist.
    return (LEVELS[0].index(y[0])+LEVELS[2].index(y[2])+LEVELS[1].index(y[1])+LEVELS[3].index(y[3]))%4==0
def corpus(seed):
    rng=random.Random(seed); out=[]
    for split in ("train","cal","held","ood"):
        names=NAMES[split]
        for y in itertools.product(*LEVELS):
            if split=="train" and held_combo(y):continue
            for j in range(6 if split=="train" else 3):
                m,p,s,o=y;a,b=rng.sample(names,2)
                mood=STYLES[split][LEVELS[0].index(m)][rng.randrange(2)]
                figure=FIG[split][LEVELS[2].index(s)][rng.randrange(2)]
                neg=" never" if p=="negative" else ""
                # Distinct temporal role witnesses; condition of transfer is not
                # inferred from a semantic theorem. Passive is a distinct wrapper.
                core=f"{a}{neg} carried parcel to {b}" if o=="forward" else f"{a} was{neg} sent parcel by {b}"
                if split=="held":
                    core=f"{a}{neg} carried the parcel over to {b}" if o=="forward" else f"{a} was{neg} sent the parcel by {b}"
                if split=="ood":
                    core=f"{a}{neg} ferried cargo toward {b}" if o=="forward" else f"{a} was{neg} gifted cargo from {b}"
                text=f"{mood} {figure}; {core}" + ("?" if m=="question" else ".")
                sid=f"{seed}:{split}:{len(out)}"
                raw=text.encode("utf8")
                roles={"agent":a if o=="forward" else b,"recipient":b if o=="forward" else a}
                spans={k:(raw.index(v.encode()),raw.index(v.encode())+len(v.encode()),v) for k,v in roles.items()}
                out.append(dict(id=sid,split=split,text=text,y=y,roles=roles,spans=spans,held_combo=held_combo(y)))
    return out
class NB:
    def fit(self, examples, label):
        self.by=defaultdict(Counter);self.n=Counter();self.vocab=set()
        for e in examples:
            c=label(e);f=features(e["text"]);self.by[c].update(f);self.n[c]+=1;self.vocab.update(f)
        self.total={c:sum(f.values()) for c,f in self.by.items()}
        return self
    def predict(self,text):
        f=features(text); seen=sum(v for k,v in f.items() if k in self.vocab)/max(1,sum(f.values()))
        score=[]
        for c,n in self.n.items():
            val=math.log(n/sum(self.n.values()))
            for k,v in f.items():
                if k in self.vocab:val+=v*math.log((self.by[c].get(k,0)+1)/(self.total[c]+len(self.vocab)))
            score.append((val,c))
        score.sort(reverse=True)
        return score[0][1],score[0][0]-score[1][0],seen
@dataclass(frozen=True)
class Witness:
    event:str; axis:str; value:str; source:str; group:str; raw:bytes; revision:int=0
class Ledger:
    """Detached annotation witness registry; source/group independence is
    declared and byte-distinct, not cryptographic or external proof."""
    def __init__(self):self.current={};self.revoked=set()
    def add(self,w):
        fail(type(w)is Witness and w.axis in AXES+("fact",) and type(w.raw)is bytes and 0<len(w.raw)<=4096 and all(type(x)is str and x for x in (w.event,w.source,w.group,w.value)) and type(w.revision)is int and w.revision>=0,"typed evidence")
        if w.axis in AXES:fail(w.value in LEVELS[AXES.index(w.axis)],"axis value")
        else:fail(w.value in ("positive","negative"),"fact observation")
        k=(w.event,w.axis,w.source)
        prev=self.current.get(k)
        if prev is not None:
            fail(w.revision>prev.revision or w==prev,"stale/source conflict")
            if w==prev:return False
        self.current[k]=w;return True
    def revoke(self,event,axis,source,revision):
        k=(event,axis,source);w=self.current.get(k)
        fail(w is not None and revision==w.revision,"current revocation")
        self.revoked.add((k,revision))
    def qualify(self,event,axis):
        rows=[w for k,w in self.current.items() if k[:2]==(event,axis) and (k,w.revision) not in self.revoked]
        if not rows:return ("unknown",None,0,())
        vals={w.value for w in rows}
        # Incompatible observed assertions never disappear into confidence voting.
        refs=tuple(sorted((w.source,w.revision,w.group,sha(w.raw)) for w in rows))
        if len(vals)!=1:return ("conflict",None,len(rows),refs)
        enough=any(a.source!=b.source and a.group!=b.group and sha(a.raw)!=sha(b.raw) for a,b in itertools.combinations(rows,2))
        return ("qualified" if enough else "insufficient",next(iter(vals)),len(rows),refs)
def span_validate(event,spans):
    raw=event["text"].encode("utf8")
    if type(spans)is not dict or set(spans)!={"agent","recipient"}:return False
    intervals=[]
    for k,(a,b,v) in spans.items():
        if type(a)is not int or type(b)is not int or type(v)is not str or not 0<=a<b<=len(raw):return False
        try:
            if raw[a:b].decode("utf8")!=v:return False
        except UnicodeDecodeError:return False
        intervals.append((a,b))
    intervals.sort()
    return intervals[0][1]<=intervals[1][0]
def calibrate(models,cal):
    # Fixed quantile of errors, with explicit support floor; no held outcomes.
    cuts=[]
    for j,m in enumerate(models):
        wrong=sorted(m.predict(e["text"])[1] for e in cal if m.predict(e["text"])[0]!=e["y"][j])
        k=math.ceil(.95*len(wrong))-1
        cuts.append(max(.35,wrong[k]+1e-8 if wrong else .35))
    supports=sorted(min(m.predict(e["text"])[2] for m in models) for e in cal)
    return cuts,supports[max(0,math.floor(.05*len(supports)))]
def metrics(rows):
    n=len(rows)
    return dict(n=n,full_exact=sum(r["exact"] for r in rows),axis_correct=[sum(r["axis"][j]==r["y"][j] for r in rows) for j in range(4)],axis_wrong=[sum(r["axis"][j] is not None and r["axis"][j]!=r["y"][j] for r in rows) for j in range(4)],axis_refuse=[sum(r["axis"][j] is None for r in rows) for j in range(4)],false_full=sum(all(x is not None for x in r["axis"]) and not r["exact"] for r in rows))
def run(seed):
    data=corpus(seed);train=[e for e in data if e["split"]=="train"];cal=[e for e in data if e["split"]=="cal"];test=[e for e in data if e["split"] in ("held","ood")]
    fail(len({e["id"] for e in data})==len(data),"unique source IDs")
    fail(not ({e["text"] for e in train}&{e["text"] for e in test}),"source-disjoint raw")
    joint=NB().fit(train,lambda e:e["y"]);axes=[NB().fit(train,lambda e,j=j:e["y"][j]) for j in range(4)]
    cuts,support=calibrate(axes,cal)
    raw=[]
    for e in test:
        y=e["y"];joint_y=joint.predict(e["text"])[0]
        ind=[m.predict(e["text"]) for m in axes]
        predictions={"A_joint":list(joint_y),"B_factor": [v[0] for v in ind],
                     "hybrid_proposal":[v[0] if v[1]>=cuts[j] and v[2]>=support else None for j,v in enumerate(ind)]}
        for name,axis in predictions.items():raw.append(dict(id=e["id"],split=e["split"],held_combo=e["held_combo"],model=name,axis=axis,y=list(y),exact=tuple(axis)==y,span_valid=span_validate(e,e["spans"])))
    stats={}
    for split in ("held","ood"):
        for novel in (False,True):
            for name in ("A_joint","B_factor","hybrid_proposal"):
                rows=[r for r in raw if (r["split"],r["held_combo"],r["model"])==(split,novel,name)]
                stats[f"{split}:{novel}:{name}"]=metrics(rows)
    # Independent explicitly observed annotation ledger exercise: admission
    # not semantic classification. Same exact ambiguous text and same event
    # surfaces cannot mint latent style truth from classifier probabilities.
    proof=[];ledger=Ledger()
    for i,e in enumerate(test):
        axis="style";v=e["y"][2];event=e["id"];kind=i%6
        w1=Witness(event,axis,v,event+":ann1","g1",f"Observer one describes mode {v}: independently observed context.".encode())
        w2=Witness(event,axis,v,event+":ann2","g2",f"Second witness annotated {v} after source context.".encode())
        if kind!=0:ledger.add(w1)
        if kind in (2,3,4,5):
            if kind==2:w2=Witness(event,axis,v,w2.source,w2.group,w1.raw)
            if kind==4:w2=Witness(event,axis,LEVELS[2][(LEVELS[2].index(v)+1)%3],w2.source,w2.group,b"Independent opposing contextual annotation")
            ledger.add(w2)
        if kind==5:ledger.revoke(event,axis,w2.source,0)
        obs=ledger.qualify(event,axis);expect=("unknown","insufficient","insufficient","qualified","conflict","insufficient")[kind]
        fail(obs[0]==expect,"style qualification")
        # Fact score deliberately orthogonal to modality; repeated witnesses of
        # the same fact do not establish external truth.
        fact_kind=(i//6)%4
        if fact_kind:
            ledger.add(Witness(event,"fact","positive",event+":fact1","f1",b"Observation A: assertion of event"))
        if fact_kind in (2,3):
            ledger.add(Witness(event,"fact","positive" if fact_kind==2 else "negative",event+":fact2","f2",b"Observation B: independently described claim"))
        fact=ledger.qualify(event,"fact")
        fail(fact[0]==("unknown","insufficient","qualified","conflict")[fact_kind],"fact state")
        proof.append(dict(id=event,style_status=obs[0],style_value=obs[1] if obs[0]=="qualified" else None,style_count=obs[2],style_refs=obs[3],fact_status=fact[0],fact_count=fact[2],fact_refs=fact[3],truth_claim=False,native_execution=False))
    return dict(seed=seed,train=len(train),cal=len(cal),test=len(test),cuts=cuts,support=support,stats=stats,proof_counts=dict(Counter(r["style_status"] for r in proof)),fact_counts=dict(Counter(r["fact_status"] for r in proof)),all_utf8_spans_valid=all(r["span_valid"] for r in raw),raw=raw,proof=proof)
def selftest():
    e={"text":"Ива gave 李"}
    fail(span_validate(e,{"agent":(0,6,"Ива"),"recipient":(12,15,"李")}),"unicode exact span")
    fail(not span_validate(e,{"agent":(1,6,"Ива"),"recipient":(12,15,"李")}),"split byte refusal")
    l=Ledger();a=Witness("x","style","literal","s","a",b"one")
    fail(l.add(a) and not l.add(a),"idempotent")
    b=Witness("x","style","irony","t","b",b"two");l.add(b)
    fail(l.qualify("x","style")[0]=="conflict","contradiction")
    l.revoke("x","style","t",0);fail(l.qualify("x","style")[0]=="insufficient","revocation")
    a1=Witness("x","style","literal","s","a",b"new",1);l.add(a1)
    try:l.add(a)
    except ValueError:pass
    else:raise AssertionError("stale accepted")
    # Identical visible surface can be honestly annotated with different
    # contextual style, so lexical certainty cannot be evidence.
    u="Fine. Just perfect.";fail(features(u)==features(u),"identical input")
    return "PASS"
def main():
    p=argparse.ArgumentParser();p.add_argument("--full",action="store_true");a=p.parse_args()
    result={"selftest":selftest(),"worlds":[run(s) for s in SEEDS],"semantic_scope":"authored synthetic grammar and declared observed annotation; no native or external truth"}
    if not a.full:
        for w in result["worlds"]:w.pop("raw");w.pop("proof")
    print(json.dumps(result,sort_keys=True,ensure_ascii=False))
if __name__=="__main__":main()
