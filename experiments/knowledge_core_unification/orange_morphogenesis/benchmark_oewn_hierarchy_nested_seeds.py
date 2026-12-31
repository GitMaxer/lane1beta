"""M312 independent nested atlas seed replication of M310.
Same actual source geometry and independent SimLex audit; five random code
seeds with 256/512 prefixes of the same 1024D atlas. Controls projection
variance across dimensions without choosing random seed by human labels.
"""
import argparse,json,zipfile,math
from pathlib import Path
from collections import defaultdict,Counter
from scipy.stats import spearmanr
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_corpus_hdc_geometry import source,SIM_SHA,WIKI_SHA

def run(assets):
    _,_,vocab,ix,_,sl=source(assets);vs=set(vocab);ids,graph,sources=load(assets/'oewn'/'english-wordnet-2025-json.zip');lookup={v:i for i,v in enumerate(ids)};members=defaultdict(set);obs=defaultdict(set);wanted={r['word1'] for r in sl}|{r['word2'] for r in sl};path=assets/'oewn'/'english-wordnet-2025-json.zip'
    with zipfile.ZipFile(path) as z:
        for f in z.namelist():
            if not f.startswith(('noun.','verb.','adj.','adv.')):continue
            for sid,s in json.load(z.open(f)).items():
                for w in {t.lower() for t in s['members']}&vs&wanted:
                    members[w].add(sid)
                    if sid in graph:obs[w].add(sid)
    relw={'hypernym':.8,'similar':.8,'also':.3,'attribute':.2,'antonym':-.8,'mero_part':.25,'mero_member':.25};indegree=Counter(t for sid,r in graph.items() for role,t in r if role=='hypernym');relevant=sorted({v for s in obs.values() for v in s});weights={}
    for sid in relevant:
        v0={sid:1.};by=defaultdict(set)
        for role,t in graph[sid]:by[role].add(t)
        for r,w in relw.items():
            for t in by[r]:v0[t]=v0.get(t,0.)+w/math.sqrt(len(by[r]))
        levels=[];front={sid};seen={sid}
        for depth in range(1,4):
            nxt={t for x in front if x in graph for r,t in graph[x] if r=='hypernym'}-seen;levels.append(nxt);seen|=nxt;front=nxt
        def hierarchy(specific,drop_antonym=False):
            v=v0.copy()
            if drop_antonym:
                for t in by['antonym']:v[t]+= .8/math.sqrt(len(by['antonym']))
            for depth,ss in enumerate(levels[1:],2):
                for t in ss:
                    w=(.6 if depth==2 else .35)/math.sqrt(len(ss));w*=1/math.sqrt(1+math.log1p(indegree[t])) if specific else 1.;v[t]=v.get(t,0.)+w
            if specific:
                # broad immediate hypernyms also carry less evidence of a
                # particular semantic distinction, but retain source edge.
                for t in levels[0]:v[t]-=.8/math.sqrt(len(levels[0]))*(1-1/math.sqrt(1+math.log1p(indegree[t])))
            return v
        weights[sid]={'self':{sid:1.},'one':v0,'multi':hierarchy(False),'specific':hierarchy(True),'no_antonym':hierarchy(True,True)}
    def exact(a,b):
        n=math.sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()));return sum(v*b.get(t,0.) for t,v in a.items())/max(n,1e-12)
    rows=[]
    for r in sl:
        a,b=r['word1'],r['word2']
        if a not in vs or b not in vs:continue
        shared=members[a]&members[b];kind='direct_observed' if shared&graph.keys() else ('held_only_shared' if shared else 'other');aa,bb=sorted(obs[a]),sorted(obs[b]);rows.append(dict(kind=kind,score=float(r['SimLex999']),a=aa,b=bb,covered=bool(aa and bb)))
    modes=('self','one','multi','specific','no_antonym');result={};q=[r for r in rows if r['covered']];exact_scores={m:[] for m in modes}
    for r in q:
        for m in modes:exact_scores[m].append(float(np.mean([exact(weights[a][m],weights[b][m]) for a in r['a'] for b in r['b']])))
    def audit(scores):
        out={}
        for kind in ('all','direct_observed','held_only_shared','other'):
            index=[i for i,r in enumerate(q) if kind=='all' or r['kind']==kind];total=sum(kind=='all' or r['kind']==kind for r in rows);val=[scores[i] for i in index];rho=float(spearmanr([q[i]['score'] for i in index],val).statistic) if len(index)>3 and np.ptp(val)>0 else None;out[kind]=dict(total=total,covered=len(index),rho=rho)
        return out
    result['exact']={m:audit(exact_scores[m]) for m in modes}
    panels=[]
    for seed in (312101,312111,312121,312131,312141):
        rng=np.random.default_rng(seed);code=rng.integers(0,2,size=(len(ids),1024),dtype=np.int8);code*=2;code-=1;panel={}
        for dim in (256,512,1024):
            arms={}
            for m in modes:
                E={}
                for sid in relevant:
                    v=weights[sid][m];t=list(v);h=np.asarray([v[a] for a in t],dtype=np.float32)@code[[lookup[a] for a in t],:dim].astype(np.float32);E[sid]=h/max(1e-12,float(np.linalg.norm(h)))
                scores=[float(np.mean(np.stack([E[a] for a in r['a']])@np.stack([E[b] for b in r['b']]).T)) for r in q];arms[m]=dict(audit=audit(scores),sparse_cosine_rmse=float(np.sqrt(np.mean((np.array(scores)-exact_scores[m])**2))))
            panel[str(dim)]=arms
        panels.append(dict(seed=seed,widths=panel));print(seed,{d:{m:v['audit']['other']['rho'] for m,v in arms.items()} for d,arms in panel.items()},flush=True)
    return dict(scope='five independent nested HDC seed replication of observed OEWN hierarchy, SimLex independent audit and exact sparse control',sources=[OEWN_URL,'https://fh295.github.io/simlex','https://arxiv.org/abs/2205.07826','https://doi.org/10.1016/j.artint.2025.104384'],oewn_sha=OEWN_SHA,simlex_sha=SIM_SHA,wiki_sha=WIKI_SHA,synsets=len(ids),observed_subjects=len(graph),covered_pairs=len(q),total_pairs=len(rows),exact=result['exact'],panels=panels,complete=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();x=run(a.assets);a.out.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
