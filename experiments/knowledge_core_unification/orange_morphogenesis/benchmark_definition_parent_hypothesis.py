"""M326 newly observed definition as evidence of a candidate genus.
Unlike M324/325, actual held synset definition is provided as new text at
query, not used to fit model and not its held graph edge. Candidate senses
come from observed OEWN member geometry, rank positional lexical cue and
observed gloss overlap. No factual admission; source parent only offline
human lexicographic audit. CAL chooses rank schedule and strict refusal.
"""
import argparse,json,zipfile,math
from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_source_acquisition import held_rows
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_corpus_hdc_geometry import WORD
from .benchmark_corpus_physical_cue_transfer import STOP

def run(assets):
    p=assets/'oewn'/'english-wordnet-2025-json.zip';ids,graph,sources=load(p);held=held_rows(p,ids,graph);obs={};new={};inv=defaultdict(set);df=Counter()
    def tokens(s):return tuple(WORD.findall(s.lower().replace('_',' ')))
    with zipfile.ZipFile(p) as z:
        for f in z.namelist():
            if not f.startswith(('noun.','verb.','adj.','adv.')):continue
            for sid,s in json.load(z.open(f)).items():
                words=tuple(sorted({tokens(x) for x in s['members'] if tokens(x)}));text=tuple(tokens(' '.join(s['definition'])));gloss=set(text)-STOP
                if sid in graph:
                    obs[sid]=(words,text,gloss);df.update(gloss)
                    for w in words:inv[w].add(sid)
                else:new[sid]=text
    N=len(obs);idf={w:math.log1p(N/v) for w,v in df.items()};rng=np.random.default_rng(326101);sets={'cal':[],'held':[]}
    for sid,rs in graph.items():
        if int(sha256(('cal:'+sid).encode()).hexdigest()[:8],16)%5:continue
        t={p for r,p in rs if r=='hypernym'}
        if len(t)==1 and obs[sid][1]:sets['cal'].append((sid,obs[sid][1],next(iter(t))))
    for sid,s in held.items():
        t={p for r,p in s.edges if r=='hypernym'}
        if len(t)==1 and new[sid]:sets['held'].append((sid,new[sid],next(iter(t))))
    for k in sets:
        v=sorted(sets[k]);sets[k]=[v[i] for i in rng.permutation(len(v))[:800]]
    schedules=((0.,0.),(.25,0.),(.5,.2),(1.,.2),(1.,.5),(2.,.5),(2.,1.));features={}
    for part,rows in sets.items():
        data=[]
        for sid,text,target in rows:
            cand={};gloss=set(text)-STOP;den=sum(idf.get(t,1.) for t in gloss)
            for i in range(len(text)):
                for n in range(1,min(4,len(text)-i)+1):
                    w=text[i:i+n]
                    if w not in inv or (n==1 and w[0] in STOP):continue
                    for t in inv[w]:
                        if t==sid:continue
                        # First observed position and multiword member match.
                        feat=(math.log1p(n),1./(1.+i),sum(idf.get(x,1.) for x in gloss&obs[t][2])/max(den,1e-12))
                        if t not in cand or feat[:2]>cand[t][:2]:cand[t]=feat
            data.append((target,cand))
        features[part]=data
    def score(data,schedule):
        a,b=schedule;out=[]
        for target,cand in data:
            v=sorted(((f[0]+a*f[1]+b*f[2],t) for t,f in cand.items()),reverse=True)
            if not v:out.append((False,0.,False,target in obs));continue
            top,who=v[0];margin=top-(v[1][0] if len(v)>1 else 0.);out.append((who==target,margin,target in cand,target in obs))
        return out
    opts=[]
    for sc in schedules:
        v=score(features['cal'],sc);opts.append((sum(x[0] and x[1]>1e-12 for x in v),sc,v))
    _,sc,cal=max(opts,key=lambda x:(x[0],-sum(x[1])));test=score(features['held'],sc);thopts=[]
    for th in sorted({v[1] for v in cal if v[1]>1e-12}):
        accept=[v for v in cal if v[1]>=th];correct=sum(v[0] for v in accept)
        if len(accept)>=5 and correct/len(accept)>=.8:thopts.append((len(accept),th))
    threshold=max(thopts)[1] if thopts else float('inf')
    def audit(v):
        accept=[x for x in v if x[1]>=threshold];return dict(total=len(v),parent_observed=sum(x[3] for x in v),target_candidate=sum(x[2] for x in v),strict_top1=sum(x[0] and x[1]>1e-12 for x in v),selective_accepted=len(accept),selective_correct=sum(x[0] for x in accept))
    base=score(features['held'],(0.,0.));return dict(scope='new actual definition text only, observed lexical candidate senses, independent whole withheld parent edge audit, strict CAL refusal, no factual admission',source=OEWN_URL,oewn_sha=OEWN_SHA,observed_subjects=len(obs),held_subjects=len(new),schedule=sc,threshold=threshold if math.isfinite(threshold) else None,cal=audit(cal),held=audit(test),held_positionless=audit(base),complete=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();x=run(a.assets);a.out.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');print(x,flush=True)
