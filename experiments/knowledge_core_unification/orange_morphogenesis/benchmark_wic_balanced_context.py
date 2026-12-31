"""M169 balanced contextual audit and local supervised calibration and corpus M, contextual identity audit.
WiC CC-BY-NC-4.0 noncommercial research; raw sentences never committed.
No target label used in corpus/definition geometry. Threshold calibrated
on train target identities disjoint from final test; exclude exact OEWN
example overlap in separate strict source audit. Sense lookup is an
observed lexical membership candidate, not an asserted meaning.
"""
import argparse,json,zipfile
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import numpy as np
from .benchmark_compositional_context_authority import prepare_corpus
from .benchmark_corpus_hdc_geometry import source,WORD,WIKI_SHA,WIKI_URL
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .benchmark_corpus_physical_cue_transfer import STOP
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
WIC_SHA='f1a2fb67d903c5b9b1180f1035d4228f7c0254e8f5f868d556235457046bd4b2'
WIC_URL='https://pilehvar.github.io/wic/package/WiC_dataset.zip'
def norm(s):return ' '.join(WORD.findall(s.lower()))
def run(assets):
    _,_,vocab,ix,_,_=source(assets);bank,comp,_,_,_,_=prepare_corpus(assets);p=bank.pin();native=Native(assets,148101)
    path=assets/'wic'/'WiC_dataset.zip';assert sha256(path.read_bytes()).hexdigest()==WIC_SHA
    with zipfile.ZipFile(path) as z:
        def load(part):
            a=z.read(f'{part}/{part}.data.txt').decode().splitlines();b=z.read(f'{part}/{part}.gold.txt').decode().splitlines()
            return [(w.lower(),tag,tuple(map(int,pos.split('-'))),s1,s2,int(y=='T')) for (w,tag,pos,s1,s2),y in zip((x.split('\t') for x in a),b)]
        train=load('train');test=load('test')
    testwords={z[0] for z in test};cal=[z for z in train if z[0] not in testwords];rng=np.random.default_rng(163101)
    if len(cal)>2048:cal=[cal[i] for i in rng.permutation(len(cal))[:2048]]
    words={z[0] for z in cal+test};syn={};membership=defaultdict(list);examples=set()
    opath=assets/'oewn'/'english-wordnet-2025-json.zip';assert sha256(opath.read_bytes()).hexdigest()==OEWN_SHA
    with zipfile.ZipFile(opath) as z:
        for f in z.namelist():
            if not f.startswith(('noun.','verb.','adj.','adv.')):continue
            for id0,s in json.load(z.open(f)).items():
                gloss=tuple(s['definition']);parents=tuple(s.get('hypernym',()));syn[id0]=(gloss,parents)
                for ex in s.get('example',()):
                    text=ex.get('text') if isinstance(ex,dict) else ex
                    if isinstance(text,str):examples.add(norm(text))
                tag=s['partOfSpeech'].upper()
                for w in set(x.lower() for x in s['members'])&words:membership[w,tag].append(id0)
    # Source geometry and field cache use actual native word cues, no
    # semantic label/target sense selected by WiC gold.
    def key(w):return np.asarray(feature(native.views(tuple(native.ids(w))),'position_map'))
    word_fields={};word_routes={}
    def word(w):
        if w not in word_fields:
            cue=key(w);r=bank.admit_prepared(cue,expected_pin=p);word_routes[w]=r
            v=bank.resolve_prefix_prepared(r,cue,256,expected_pin=p) if r is not None else None
            word_fields[w]=None if v is None or np.linalg.norm(v)<=1e-12 else v/np.linalg.norm(v)
        return word_fields[w]
    def field(tokens):
        z=[word(w) for w in tokens if w not in STOP];z=[v for v in z if v is not None]
        if not z:return None
        a=np.sum(z,axis=0);n=float(np.linalg.norm(a));return None if n<=1e-12 else a/n
    gloss={};gloss_tokens={}
    def sense(id0):
        if id0 not in gloss:
            texts,parents=syn[id0];tokens=[w for s in texts for w in WORD.findall(s.lower()) if w not in STOP];gloss_tokens[id0]=set(tokens)
            direct=field(tokens);extra=[field(WORD.findall(s.lower())) for parent in parents if parent in syn for s in syn[parent][0]];extra=[x for x in extra if x is not None]
            rich=direct
            if direct is not None and extra:
                v=direct+.35*np.mean(extra,axis=0);rich=v/max(np.linalg.norm(v),1e-12)
            gloss[id0]=(direct,rich)
        return gloss[id0]
    def context(sentence,i):
        tokens=sentence.split()
        if not 0<=i<len(tokens):return None
        return WORD.findall(' '.join(tokens[:i]+tokens[i+1:]).lower())
    def score(row):
        w,tag,idx,s1,s2,y=row;t1=context(s1,idx[0]);t2=context(s2,idx[1])
        overlap=norm(s1) in examples or norm(s2) in examples
        if t1 is None or t2 is None:return y,overlap,{}
        a=set(t1)-STOP;b=set(t2)-STOP;v1=field(t1);v2=field(t2);out={'token':len(a&b)/max(1,len(a|b))}
        n1=key(' '.join(t1));n2=key(' '.join(t2));out['native']=float(n1@n2)
        if v1 is not None and v2 is not None:out['context']=float(v1@v2)
        word(w);r=word_routes[w]
        if r is None or vocab[r.row]!=w:return y,overlap,out
        candidates=membership[w,tag]
        # Requires several observed senses, not a constant same-meaning
        # default. Semantic source membership supplies candidates only.
        if len(candidates)<2:return y,overlap,out
        modes={'gloss_lexical':([],[]),'gloss_corpus':([],[]),'gloss_parent':([],[])}
        for id0 in candidates:
            z0,z1=sense(id0);tokens=gloss_tokens[id0];modes['gloss_lexical'][0].append(len(a&tokens)/max(1,len(a|tokens)));modes['gloss_lexical'][1].append(len(b&tokens)/max(1,len(b|tokens)))
            for m,z in [('gloss_corpus',z0),('gloss_parent',z1)]:
                if z is None or v1 is None or v2 is None:modes[m][0].append(-2.);modes[m][1].append(-2.)
                else:modes[m][0].append(float(v1@z));modes[m][1].append(float(v2@z))
        for mode,(x,z) in modes.items():
            xx=np.asarray(x);zz=np.asarray(z);valid=(xx>-1.5)&(zz>-1.5)
            if valid.sum()<2:continue
            xx=xx[valid];zz=zz[valid]
            if mode=='gloss_lexical' and max(xx.max(),zz.max())==0:continue
            px=np.exp((xx-xx.max())/.1);pz=np.exp((zz-zz.max())/.1);px/=px.sum();pz/=pz.sum();out[mode]=float(np.sum(np.minimum(px,pz)))
        return y,overlap,out
    calz=[score(z) for z in cal];held=[score(z) for z in test];out={}
    def metrics(pred,y):
        pred=np.asarray(pred,bool);y=np.asarray(y,bool);n=len(y)
        if not n:return dict(n=0,accuracy=None,balanced=None,majority=None)
        tp=int(np.sum(pred&y));tn=int(np.sum(~pred&~y));fp=int(np.sum(pred&~y));fn=int(np.sum(~pred&y))
        return dict(n=n,accuracy=(tp+tn)/n,balanced=.5*(tp/(tp+fn)+tn/(tn+fp)) if tp+fn and tn+fp else None,majority=max(tp+fn,tn+fp)/n,tp=tp,tn=tn,fp=fp,fn=fn)
    def score_threshold(s,y,t):
        m=metrics(s>=t,y);return m['balanced'] if m['balanced'] is not None else -1.
    for mode in ('token','native','context','gloss_lexical','gloss_corpus','gloss_parent'):
        c=[(r[2][mode],r[0]) for r in calz if mode in r[2] and not r[1]]
        if not c:continue
        X=np.asarray([q[0] for q in c]);Y=np.asarray([q[1] for q in c]);thresholds=np.unique(np.r_[X,np.nextafter(X,np.inf),-2.,2.])
        best=max((score_threshold(X,Y,t),-abs(float(t)-.5),float(t)) for t in thresholds);th=best[2]
        bad_pos=X[Y==0];bad_neg=X[Y==1];hi=float(np.nextafter(max(bad_pos),np.inf)) if len(bad_pos) else th;lo=float(np.nextafter(min(bad_neg),-np.inf)) if len(bad_neg) else th;hi=max(hi,th);lo=min(lo,th)
        def audit(rows):
            z=[(r[2][mode],r[0]) for r in rows if mode in r[2]];s=np.asarray([r[0] for r in z]);y=np.asarray([r[1] for r in z]);known=(s<=lo)|(s>=hi)
            return dict(total=len(rows),covered=len(z),**metrics(s>=th,y),selective=int(known.sum()),selective_wrong=int(np.sum(known&((s>=th)!=y))))
        out[mode]=dict(cal=len(c),cal_metrics=metrics(X>=th,Y),threshold=th,strict_low=lo,strict_high=hi,held_all=audit(held),held_no_exact_lexicon_example=audit([r for r in held if not r[1]]))
    # Local supervised pair calibration: only observed WiC training
    # pair labels. Target identities excluded from test and again split
    # by word to fit vs validation. Neither target ID nor source-overlap
    # flag is a model input. Missing modalities carry explicit masks.
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    modes=('token','native','context','gloss_lexical','gloss_corpus','gloss_parent')
    def vector(r):
        z=r[2];return [float(z.get(m,0.)) for m in modes]+[float(m in z) for m in modes]
    models={}
    for regime in ('all','no_exact_example'):
        ids0=[i for i,r in enumerate(calz) if regime=='all' or not r[1]];train_idx=[i for i in ids0 if int(sha256(cal[i][0].encode()).hexdigest()[:8],16)%4!=0];trset=set(train_idx);val_idx=[i for i in ids0 if i not in trset]
        if len(train_idx)<20 or len(val_idx)<10:continue
        X=np.asarray([vector(calz[i]) for i in train_idx]);Y=np.asarray([calz[i][0] for i in train_idx]);V=np.asarray([vector(calz[i]) for i in val_idx]);T=np.asarray([calz[i][0] for i in val_idx])
        if len(set(Y))<2 or len(set(T))<2:continue
        scaler=StandardScaler().fit(X);a0=scaler.transform(X);v0=scaler.transform(V);best=None
        for C in (.01,.1,1.,10.):
            model=LogisticRegression(C=C,class_weight='balanced',random_state=169101,max_iter=500).fit(a0,Y)
            v=metrics(model.predict(v0),T);key=(v['balanced'],-C)
            if best is None or key>best[0]:best=(key,C,model,v)
        _,C,model,val=best
        def model_audit(rows):
            x=np.asarray([vector(r) for r in rows]);y=np.asarray([r[0] for r in rows]);return metrics(model.predict(scaler.transform(x)),y)
        models[regime]=dict(fit=len(train_idx),val=len(val_idx),selected_C=C,val_metrics=val,held_all=model_audit(held),held_no_exact_lexicon_example=model_audit([r for r in held if not r[1]]))
    assert bank.pin()==p and native.pins()==native.initial
    return dict(scope='noncommercial lemma-disjoint local pair calibration using balanced accuracy, source overlap separate, no held labels fit',sources=[WIC_URL,OEWN_URL,WIKI_URL,'https://aclanthology.org/N19-1128/'],wic_sha=WIC_SHA,oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,assets=ASSETS,cal_rows=len(cal),held_rows=len(test),held_no_exact_lexicon_example=sum(not z[1] for z in held),target_overlap=0,results=out,balanced_models=models,complete=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=run(a.assets);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print(z,flush=True)
