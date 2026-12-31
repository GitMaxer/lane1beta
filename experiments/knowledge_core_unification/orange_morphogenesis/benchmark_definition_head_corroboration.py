"""M332 observed morphological forms, ordered definition heads, and
independent corpus pattern corroboration. Actual held definition/member/POS
are newly observed query text only; hidden taxonomy edge never ranks.
Actual OEWN observed sense entry forms expand candidate generation. Actual
WikiText article-group patterns are weak independent corroboration, NOT
truth receipts. Conservative CAL confidence/admission remains separate.
"""
import argparse,json,zipfile,math
from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_source_acquisition import held_rows
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_corpus_hdc_geometry import WORD,source,WIKI_SHA,WIKI_URL
from .benchmark_corpus_physical_cue_transfer import STOP

def run(assets):
    p=assets/'oewn'/'english-wordnet-2025-json.zip';ids,graph,sources=load(p);held=held_rows(p,ids,graph);obs={};new={};inv=defaultdict(set);forms=defaultdict(set);df=Counter()
    def tokens(s):return tuple(WORD.findall(s.lower().replace('_',' ')))
    with zipfile.ZipFile(p) as z:
        for f in z.namelist():
            if f.startswith(('noun.','verb.','adj.','adv.')):
                for sid,s in json.load(z.open(f)).items():
                    words=tuple(sorted({tokens(x) for x in s['members'] if tokens(x)}));text=tuple(tokens(' '.join(s['definition'])));gloss=set(text)-STOP
                    if sid in graph:
                        obs[sid]=(words,text,gloss);df.update(gloss)
                        for w in words:inv[w].add(sid)
                    else:new[sid]=(words,text)
            elif f.startswith('entries-'):
                for lemma,ds in json.load(z.open(f)).items():
                    for pos,v in ds.items():
                        ff=set(tokens(t) for t in v.get('form',()) if isinstance(t,str))
                        for s in v['sense'] if 'sense' in v else ():
                            sid=s['synset']
                            if sid in graph:forms[sid].update(t for t in ff if t)
    expanded={k:set(v) for k,v in inv.items()}
    for sid,fs0 in forms.items():
        for t in fs0:expanded.setdefault(t,set()).add(sid)
    # Conservative weak independent corpus pattern inventory: exact tokens,
    # document distinct, avoids pronoun/stop-word subject or generic parent.
    docs,_,_,_,_,_=source(assets);pat=defaultdict(set)
    for di,doc in enumerate(docs):
        for words in doc:
            for i in range(1,len(words)-2):
                if words[i] in ('is','was') and words[i+1] in ('a','an'):
                    child,parent=words[i-1],words[i+2]
                    if child not in STOP and parent not in STOP and child!=parent:pat[child,parent].add(di)
                if words[i]=='such' and words[i+1]=='as':
                    parent,child=words[i-1],words[i+2]
                    if child not in STOP and parent not in STOP and child!=parent:pat[child,parent].add(di)
    N=len(obs);idf={w:math.log1p(N/v) for w,v in df.items()};rng=np.random.default_rng(326101);sets={'cal':[],'held':[]}
    for sid,rs in graph.items():
        if int(sha256(('cal:'+sid).encode()).hexdigest()[:8],16)%5:continue
        t={p for r,p in rs if r=='hypernym'}
        if len(t)==1 and obs[sid][1]:sets['cal'].append((sid,obs[sid][1],next(iter(t))))
    for sid,s in held.items():
        t={p for r,p in s.edges if r=='hypernym'}
        if len(t)==1 and new[sid][1]:sets['held'].append((sid,new[sid][1],next(iter(t))))
    for k in sets:
        v=sorted(sets[k]);sets[k]=[v[i] for i in rng.permutation(len(v))[:800]]
    data={}
    for part,rows in sets.items():
        result=[]
        for sid,text,target in rows:
            cand0={};cand={};gloss=set(text)-STOP;den=sum(idf.get(t,1.) for t in gloss);children=obs[sid][0] if sid in obs else new[sid][0];children={w[0] for w in children if len(w)==1};root_pos=sid[-1]
            for i in range(len(text)):
                for n in range(1,min(4,len(text)-i)+1):
                    w=text[i:i+n]
                    if n==1 and w[0] in STOP:continue
                    for t in inv.get(w,()):
                        if t==sid:continue
                        feat=(math.log1p(n),1./(1.+i),sum(idf.get(x,1.) for x in gloss&obs[t][2])/max(den,1e-12))
                        if t not in cand0 or feat[:2]>cand0[t][:2]:cand0[t]=feat
                    for t in expanded.get(w,()):
                        if t==sid or t[-1]!=root_pos:continue
                        marker=bool(i>=2 and text[i-1]=='of' and text[i-2] in ('kind','type','form','class','species','variety','group','member'));pos=1./(1.+i);lex=math.log1p(n);over=sum(idf.get(x,1.) for x in gloss&obs[t][2])/max(den,1e-12);parents={q[0] for q in obs[t][0] if len(q)==1};parents|={q[0] for q in forms.get(t,()) if len(q)==1};witnesses=set()
                        for ch in children:
                            for pa in parents:witnesses|=pat.get((ch,pa),set())
                        feat=(lex,pos,over,float(marker),min(len(witnesses),4))
                        if t not in cand or feat[:2]>cand[t][:2]:cand[t]=feat
            result.append((target,cand0,cand))
        data[part]=result
    def score(data,schedule,expanded_mode):
        a,b,c,d=schedule;out=[]
        for target,c0,c1 in data:
            cand=c1 if expanded_mode else c0;v=sorted(((f[0]+a*f[1]+b*f[2]+(c*f[3]+d*f[4] if expanded_mode else 0.),t) for t,f in cand.items()),reverse=True)
            if not v:out.append((False,0.,False,target in obs,0));continue
            top,who=v[0];margin=top-(v[1][0] if len(v)>1 else 0.);out.append((who==target,margin,target in cand,target in obs,int(cand[who][4]) if expanded_mode else 0))
        return out
    schedules=[(.5,.2,0.,0.),(.5,.2,.5,0.),(1.,.2,1.,0.),(1.,.5,1.,0.),(.5,.5,1.,.25),(1.,.5,1.,.5),(2.,.5,1.,.5)]
    opts=[]
    for sc in schedules:
        v=score(data['cal'],sc,True);opts.append((sum(x[0] and x[1]>1e-12 for x in v),sc,v))
    _,sc,cal=max(opts,key=lambda x:(x[0],-sum(x[1])));test=score(data['held'],sc,True);base=score(data['held'],(.5,.2,0.,0.),False);thopts=[]
    for th in sorted({v[1] for v in cal if v[1]>1e-12}):
        accept=[v for v in cal if v[1]>=th];correct=sum(v[0] for v in accept)
        if len(accept)>=5 and correct/len(accept)>=.8:thopts.append((len(accept),th))
    threshold=max(thopts)[1] if thopts else float('inf')
    def audit(v):
        accept=[x for x in v if x[1]>=threshold];cor=[x for x in v if x[4]>=2 and x[1]>1e-12];return dict(total=len(v),parent_observed=sum(x[3] for x in v),target_candidate=sum(x[2] for x in v),strict_top1=sum(x[0] and x[1]>1e-12 for x in v),selective_accepted=len(accept),selective_correct=sum(x[0] for x in accept),two_article_corroborated=len(cor),corroborated_correct=sum(x[0] for x in cor))
    return dict(scope='observed OEWN forms, noun-head patterns, weak independent WikiText article corroboration for newly observed definition hypotheses; hidden taxonomy edge audit only',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,patterns=len(pat),multi_article_patterns=sum(len(v)>=2 for v in pat.values()),schedule=sc,threshold=threshold if math.isfinite(threshold) else None,cal=audit(cal),held=audit(test),held_original=audit(base),complete=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();x=run(a.assets);a.out.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');print(x,flush=True)
