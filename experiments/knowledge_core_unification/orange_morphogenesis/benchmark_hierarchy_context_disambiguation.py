"""M335 current source hierarchy for contextual sense hypotheses, WiC
noncommercial audit. Target word omitted from context; observed native cue
membership provides candidates, no gold sense IDs. Context observed sense
mixtures rank candidate hierarchy fields; posterior intersection between
sentences tested on target-lemma-disjoint CAL/HELD, exact OEWN examples
separate. No assertion/factual admission of a sense.
"""
import argparse,json,zipfile,random
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .lexical_hierarchy_field import LexicalHierarchyField
from .benchmark_corpus_hdc_geometry import WORD,WIKI_SHA,WIKI_URL
from .benchmark_corpus_physical_cue_transfer import STOP
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_wic_context_senses import WIC_SHA,WIC_URL,norm

def run(core,seed,data,assets):
    a,key,keys,fixed=prepare(core,seed,data,transactional_index=True,advanced_paths=True);f=LexicalHierarchyField(a);l=a.lexical.pin();p=a.paths.pin();vocab=data[0];ix={w:i for i,w in enumerate(vocab)};wp=assets/'wic'/'WiC_dataset.zip';assert sha256(wp.read_bytes()).hexdigest()==WIC_SHA
    with zipfile.ZipFile(wp) as z:
        def load(part):
            lines=z.read(f'{part}/{part}.data.txt').decode().splitlines();labels=z.read(f'{part}/{part}.gold.txt').decode().splitlines();return [(w.lower(),tag,tuple(map(int,pos.split('-'))),s1,s2,int(y=='T')) for (w,tag,pos,s1,s2),y in zip((x.split('\t') for x in lines),labels)]
        train=load('train');test=load('test')
    held_words={x[0] for x in test};cal=[x for x in train if x[0] not in held_words];rng=np.random.default_rng(seed+335000);cal=[cal[i] for i in rng.permutation(len(cal))[:256]];held=[test[i] for i in rng.permutation(len(test))[:256]];examples=set();op=assets/'oewn'/'english-wordnet-2025-json.zip';assert sha256(op.read_bytes()).hexdigest()==OEWN_SHA
    with zipfile.ZipFile(op) as z:
        for name in z.namelist():
            if not name.startswith(('noun.','verb.','adj.','adv.')):continue
            for sid,s in json.load(z.open(name)).items():
                for ex in s.get('example',()):
                    text=ex.get('text') if isinstance(ex,dict) else ex
                    if isinstance(text,str):examples.add(norm(text))
    cache={}
    def get(w):
        if w in cache:return cache[w]
        if w not in ix:cache[w]=None;return None
        cue=key(w);r={}
        for width,mode in ((256,'multi'),(1024,'specific')):
            y=f.read(cue,(),expected_lexical=l,expected_paths=p,width=width,mode=mode)
            if y is None:cache[w]=None;return None
            assert y.lexical.lexical_receipt.row==ix[w];r[str(width)]=y
        cache[w]=r;return r
    def context(text,i):
        tokens=text.split()
        if not 0<=i<len(tokens):return []
        return [w for w in WORD.findall(' '.join(tokens[:i]+tokens[i+1:]).lower()) if w not in STOP][:20]
    def unit(v):
        x=np.sum(v,axis=0);n=float(np.linalg.norm(x));return x/n if n>1e-12 else None
    def row(x):
        w,tag,idx,s1,s2,y=x;t1=context(s1,idx[0]);t2=context(s2,idx[1]);r=dict(y=y,overlap=norm(s1) in examples or norm(s2) in examples,scores={});aa,bb=set(t1),set(t2);r['scores']['token']=len(aa&bb)/max(1,len(aa|bb));root=get(w)
        if root is None:return r
        a1=[v for t in t1 if (v:=get(t)) is not None];a2=[v for t in t2 if (v:=get(t)) is not None]
        if not a1 or not a2:return r
        for width in ('256','1024'):
            q=root[width];cand=[h for h in q.hierarchy if h.root[-1:].lower()==tag.lower()]
            if len(cand)<2:continue
            for mode in ('hierarchy','self'):
                c1=unit([z[width].field if mode=='hierarchy' else z[width].self_field for z in a1]);c2=unit([z[width].field if mode=='hierarchy' else z[width].self_field for z in a2]);
                if c1 is None or c2 is None:continue
                if mode=='hierarchy':E=np.stack([h.field for h in cand])
                else:
                    atlas=a.paths.atlas;E=np.stack([atlas.key_rows(atlas.index[h.root],0,int(width)) for h in cand]).astype(float);E/=np.linalg.norm(E,axis=1,keepdims=True)
                u=E@c1;v=E@c2;u=np.exp((u-u.max())/.1);v=np.exp((v-v.max())/.1);u/=u.sum();v/=v.sum();r['scores'][mode+width]=float(np.minimum(u,v).sum());r['scores']['context'+mode+width]=float(c1@c2)
        return r
    C=[row(x) for x in cal];H=[row(x) for x in held];modes=sorted({m for x in C+H for m in x['scores']});result={}
    def metric(pred,y):
        p1=int(np.sum(y));n1=len(y)-p1;tp=int(np.sum(pred&y));tn=int(np.sum(~pred&~y));return dict(total=len(y),accuracy=float(np.mean(pred==y)) if len(y) else None,balanced=.5*(tp/p1+tn/n1) if p1 and n1 else None)
    for m in modes:
        z=[(r['scores'][m],r['y']) for r in C if m in r['scores'] and not r['overlap']];s=np.array([v[0] for v in z]);y=np.array([v[1] for v in z],bool)
        if len(s)<5 or len(set(y.tolist()))<2:continue
        thresholds=np.unique(np.r_[s,np.nextafter(s,np.inf),-2.,2.]);th=max(thresholds,key=lambda t:(metric(s>=t,y)['balanced'],-abs(float(t)-.5)));lo=float(np.nextafter(s[y].min(),-np.inf));hi=float(np.nextafter(s[~y].max(),np.inf));lo=min(lo,th);hi=max(hi,th)
        def audit(rows):
            z=[(r['scores'][m],r['y']) for r in rows if m in r['scores']];v=np.array([q[0] for q in z]);g=np.array([q[1] for q in z],bool);accept=(v<=lo)|(v>=hi);return dict(queries=len(rows),covered=len(z),**metric(v>=th,g),selective=int(accept.sum()),selective_wrong=int(np.sum(accept&((v>=th)!=g))))
        result[m]=dict(cal=len(s),threshold=float(th),held_all=audit(H),held_no_exact_example=audit([r for r in H if not r['overlap']]))
    assert input_weights(core)==fixed;return dict(seed=seed,cal_rows=len(cal),held_rows=len(held),cached_context_words=len(cache),results=result)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);panels=[]
    for seed in (335101,335111):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data,a.assets);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='noncommercial WiC audit, native lexical observed hierarchy context posterior, target lemma disjoint CAL/HELD and no gold sense IDs',sources=[OEWN_URL,WIKI_URL,WIC_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,wic_sha=WIC_SHA,panels=panels,complete=len(panels)==2);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
