"""Fresh authored role orientation from verified BPE; no native inference."""
import argparse, gzip, hashlib, json, zipfile
from dataclasses import dataclass
from collections import Counter
import numpy as np
from .bpe import BPE,ASSETS
from ..purple_vsa2_source_binding_p103.binding import bipolar,token_ids,MAX_ROWS

NAMES={
 "fit":"Alice Ben Clara David Emma Frank Grace Hugo Irene Jack Kate Leo Mary Noah Olivia Paul Quinn Rose Sam Tina Uma Victor Wendy Xavier".split(),
 "cal":"Aaron Bella Carl Diana Ethan Fiona Gabe Helen Ian June Karl Lara".split(),
 "test":"Milo Nora Owen Pia Ravi Sara Theo Vera Will Yara Zach Alma Bruno Cora Dario Elsa Felix Gina Hadi Inez Juno Kira Lars Mina".split()
}
# Verbs are disjoint between splits; each pair gives ground-truth orientation.
TPL={
 "fit":(("{} thanked {} after lunch.","{} was thanked by {} after lunch."),
        ("{} greeted {} outside.","{} was greeted by {} outside."),
        ("{} followed {} near the station.","{} was followed by {} near the station."),
        ("{} invited {} to dinner.","{} was invited by {} to dinner.")),
 "cal":(("{} contacted {} yesterday.","{} was contacted by {} yesterday."),
        ("{} encouraged {} today.","{} was encouraged by {} today."),
        ("At noon, {} observed {}.","At noon, {} had been observed by {}.")),
 "test":(("At dusk, {} helped {}.","At dusk, {} had been helped by {}."),
         ("{} quickly noticed {}.","{} was noticed by {} yesterday."),
         ("{} approached {} outside the hall.","{} was approached by {} outside the hall."),
         ("During the meeting, {} congratulated {}.","During the meeting, {} was congratulated by {}."),
         ("{} reached {} before sunrise.","{} had been reached by {} before sunrise."))}
NEG={
 "fit":("{} and {} were present.","{} stood beside {}.","{} was near {} by noon.",
        "{} did not thank {}.","{} said that {} arrived."),
 "cal":("{} and {} remained together.","{} was with {} yesterday.","{} waited near {} until noon.",
        "{} did not contact {}.","{} quoted {} in a report."),
 "test":("{} and {} watched quietly.","{} was beside {} by dawn.","{} was near {} all day.",
         "{} did not help {}.","{} said {} had arrived.","{} was called by {} in a dream.",
         "{} was helped by {} and {}.")} # final three-name case assembled separately

@dataclass(frozen=True)
class Names:
    rows:tuple=()
    def __post_init__(self):
        if type(self.rows) is not tuple or len(self.rows)>MAX_ROWS or any(type(r) is not tuple or len(r)!=2 or type(r[0]) is not tuple or type(r[1]) is not str or not 1<=len(r[1])<=256 for r in self.rows):
            raise ValueError("bounded immutable name candidates required")
        for seq,_ in self.rows:token_ids(seq)
    def acquire(self,codec,names):
        if type(names) not in (tuple,list) or not 1<=len(names)<=MAX_ROWS or any(type(n) is not str or not 1<=len(n)<=256 for n in names):
            raise ValueError("bounded declared lexical names required")
        additions=[]
        for n in names:
            ident=hashlib.sha256(n.encode()).hexdigest()[:20]
            additions.append((token_ids(codec.encode(n)),ident))
            additions.append((token_ids(codec.encode(" "+n)),ident))
        return Names(tuple(sorted(set(self.rows)|set(additions))))
    def read(self,tokens):
        tokens=token_ids(tokens)
        hits=set()
        for seq,i in self.rows:
            for a in range(len(tokens)-len(seq)+1):
                if tokens[a:a+len(seq)]==seq:hits.add((a,a+len(seq),i))
        hits=sorted(hits)
        # Exact token span can identify only declared typed candidate, not role.
        if len(hits)!=2 or hits[0][1]>hits[1][0] or hits[0][2]==hits[1][2]:return None
        return hits
    @property
    def digest(self):return hashlib.sha256(repr(self.rows).encode()).hexdigest()

def feature_keys(ids,spans):
    ids=token_ids(ids)
    if type(spans) not in (tuple,list) or len(spans)!=2 or any(type(s) is not tuple or len(s)!=3 or type(s[0]) is not int or type(s[1]) is not int or type(s[2]) is not str or not 1<=len(s[2])<=256 for s in spans):
        raise ValueError("two exact candidate spans required")
    (a,b,i),(c,d,j)=spans
    if not 0<=a<b<=c<d<=len(ids) or i==j:raise ValueError("bounded disjoint candidate spans required")
    # Relative structural cues, no identity code. Preserve direction and
    # proximity to mention boundaries. Middle length and each adjacent pair.
    before,between,after=ids[:a],ids[b:c],ids[d:]
    if not between:return None
    fs=[("length",min(len(between),8))]
    for tag,seq in (("left",before[-3:]),("middle",between),("right",after[:3])):
        for j,t in enumerate(seq):
            fs.append((tag,int(t),min(j,4)))
            fs.append((tag,int(t),"bag"))
        for x,y in zip(seq,seq[1:]):
            fs.append((tag,int(x),int(y),"pair"))
    return fs

def features(ids,spans,width,seed,kind,vocab=None):
    if kind not in ("hv","hash","sparse") or type(seed) is not int or not 0<=seed<2**32 or (kind!="sparse" and (type(width) is not int or width not in (64,256,512))):
        raise ValueError("declared role feature geometry required")
    if kind=="sparse" and (type(vocab) is not dict or len(vocab)>65536 or any(type(i) is not int or not 0<=i<len(vocab) for i in vocab.values())):
        raise ValueError("bounded sparse feature map required")
    fs=feature_keys(ids,spans)
    if fs is None:return None
    if kind=="sparse":
        v=np.zeros(len(vocab))
        for f in fs:
            if f in vocab:v[vocab[f]]+=1
    elif kind=="hv":
        v=sum(bipolar(("feature",seed,f),width) for f in fs)
    else:
        v=np.zeros(width)
        for f in fs:
            h=int.from_bytes(hashlib.sha256(repr((seed,f)).encode()).digest()[:8],"little")
            v[h%width]+=1 if h>>63 else -1
    norm=np.linalg.norm(v)
    return v/norm if norm else None

def rows(codec,split):
    names=NAMES[split]
    result=[]
    for group in range(len(names)//2):
        a,b=names[2*group:2*group+2]
        for x,y in TPL[split]:
            result.extend([(group,codec.encode(" "+x.format(a,b)),0),(group,codec.encode(" "+y.format(b,a)),1)])
        for k,t in enumerate(NEG[split]):
            text=t.format(a,b,names[(2*group+2)%len(names)]) if t.count("{}")==3 else t.format(a,b)
            result.append((group,codec.encode(" "+text),2))
    return result

def panel(codec,names,rows,width,seed,kind,vocab=None):
    x=[];y=[];missing=[]
    for i,(_,tokens,label) in enumerate(rows):
        spans=names.read(tokens)
        v=None if spans is None else features(tokens,spans,width,seed,kind,vocab)
        if v is None:missing.append((i,label));continue
        x.append(v);y.append(label)
    return np.array(x),np.array(y),missing

def fit(x,y,alpha):
    t=np.eye(3)[y];mu=x.mean(0);z=x-mu
    coef=np.linalg.solve(z.T@z+alpha*np.eye(x.shape[1]),z.T@(t-t.mean(0)))
    return lambda v:(v-mu)@coef+t.mean(0)

def stats(scores,y,margin,confidence,sim=None,novelty=-1.):
    result=Counter()
    if sim is None:sim=np.ones(len(y))
    for r,t,support in zip(scores,y,sim,strict=True):
        p=int(np.argmax(r)); gap=float(np.sort(r)[-1]-np.sort(r)[-2])
        accepts=p!=2 and r[p]>=confidence and gap>=margin and support>=novelty
        k=("unknown_false_accept" if t==2 else "correct" if p==t else "wrong") if accepts else (
           "unknown_refused" if t==2 else "positive_refused")
        result[k]+=1
    return result

def total(s,missing):
    out=Counter(s)
    for _,y in missing:out["unknown_refused" if y==2 else "positive_refused"]+=1
    return dict(out)

def evaluate(codec,allrows,width,seed,kind,followup=True):
    fit_names=Names().acquire(codec,NAMES["fit"])
    before=fit_names.acquire(codec,NAMES["cal"])
    after=before.acquire(codec,NAMES["test"])
    vocab=None
    if kind=="sparse":
        keys=set()
        for _,tok,_ in allrows["fit"]:
            spans=before.read(tok)
            if spans is not None:keys.update(feature_keys(tok,spans) or ())
        vocab={k:i for i,k in enumerate(sorted(keys,key=repr))}
    x,y,missing=panel(codec,before,allrows["fit"],width,seed,kind,vocab)
    cx,cy,cm=panel(codec,before,allrows["cal"],width,seed,kind,vocab)
    tx,ty,tm=panel(codec,after,allrows["test"],width,seed,kind,vocab)
    bx,by,bm=panel(codec,before,allrows["test"],width,seed,kind,vocab)
    def support(z):return np.max(z@x[y!=2].T,axis=1) if len(z) else np.array([])
    choices=[]
    for alpha in (.1,1.,10.):
        f=fit(x,y,alpha);cs=f(cx)
        for conf in (.0,.2,.4,.6,.8,1.0,2.0):
            for gap in (0.,.05,.1,.2,.4,1.):
                for novelty in ((-1.,.1,.2,.3,.4,.5,.6,.7,.8,.9) if followup else (-1.,)):
                    s=stats(cs,cy,gap,conf,support(cx),novelty)
                    if s["wrong"]+s["unknown_false_accept"]==0:
                        choices.append((-s["correct"],conf,gap,alpha,novelty))
    _,confidence,margin,alpha,novelty=min(choices)
    f=fit(x,y,alpha)
    held=total(stats(f(tx),ty,margin,confidence,support(tx),novelty),tm)
    frozen=total(stats(f(bx),by,margin,confidence,support(bx),novelty),bm) if len(bx) else total({},bm)
    old=total(stats(f(cx),cy,margin,confidence,support(cx),novelty),cm)
    nx,ny,nm=panel(codec,after,allrows["cal"],width,seed,kind,vocab)
    retained=total(stats(f(nx),ny,margin,confidence,support(nx),novelty),nm)
    assert old==retained
    result=dict(held=held,frozen=frozen,cal=old,prior_retained=retained,
                params=dict(alpha=alpha,confidence=confidence,margin=margin),
                M_changed=before.digest!=after.digest,
                fit_missing=len(missing),held_missing=len(tm))
    if followup:
        result["params"]["novelty"]=novelty
        result["feature_width"]=x.shape[1]
        scores=f(tx);sim=support(tx)
        missing_ids={i for i,_ in tm};pos=0;by_template={}
        for i,(_,_,label) in enumerate(allrows["test"]):
            k=str(i%(2*len(TPL["test"])+len(NEG["test"])))
            c=by_template.setdefault(k,Counter())
            if i in missing_ids:
                c["missing"]+=1;continue
            r=scores[pos];g=float(np.sort(r)[-1]-np.sort(r)[-2]);p=int(np.argmax(r))
            accepts=p!=2 and r[p]>=confidence and g>=margin and sim[pos]>=novelty
            k2=("unknown_false_accept" if label==2 else "correct" if p==label else "wrong") if accepts else "refused"
            c[k2]+=1;pos+=1
        result["held_templates"]={k:dict(v) for k,v in by_template.items()}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("assets");p.add_argument("p89_archive");p.add_argument("--initial",action="store_true");a=p.parse_args()
    codec=BPE(a.assets)
    with zipfile.ZipFile(a.p89_archive) as z:
        old=json.loads(z.read("free.json"))["rows"]
    matched=sum(codec.encode(" "+r["prompt"])==tuple(r["prompt_ids"]) for r in old)
    assert matched==75
    assert not any(set(NAMES[x])&set(NAMES[y]) for x,y in (("fit","cal"),("fit","test"),("cal","test")))
    allrows={s:rows(codec,s) for s in NAMES}
    out=dict(assets=ASSETS,p89_tokenizer_parity=matched,scope="fresh authored ASCII BPE only; lexical source anchors external",
             counts={s:dict(Counter(y for _,_,y in r)) for s,r in allrows.items()},panels=[])
    for width in (64,256,512):
        for seed in (9871,9883,9887):
            for kind in ("hv","hash"):
                out["panels"].append(dict(width=width,seed=seed,kind=kind,
                    **evaluate(codec,allrows,width,seed,kind,not a.initial)))
    if not a.initial:
        out["panels"].append(dict(width=None,seed=9871,kind="sparse",**evaluate(codec,allrows,0,9871,"sparse")))
    print(json.dumps(out,indent=2,sort_keys=True))

if __name__=="__main__":main()
