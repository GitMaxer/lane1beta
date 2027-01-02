"""Strong open-vocabulary lexical transfer, same locked GTDB splits."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from .benchmark_taxonomy_cross_space import Union,load
from .taxonomy_cross_space import OpenLexicalTransfer,calibrate,evaluate,group_weights

def context_groups(paths,groups):
    uu=Union(len(paths));seen={}
    for i,(p,g)in enumerate(zip(paths,groups,strict=True)):
        for k in (('species',int(g)),('parent',p[-2])):
            if k in seen:uu.merge(i,seen[k])
            else:seen[k]=i
    return np.asarray([uu.root(i)for i in range(len(paths))])

def case(root,meta):
    src=load(root/meta['source'],meta['source_sha'])
    def target(name):
        y=load(root/meta[name+'_target'],meta[name+'_sha']);assert [r[0]for r in y]==[r[0]for r in src[name]];return [tuple(r[1])for r in y]
    FY=target('fit');x=[tuple(r[2])for r in src['fit']];g=np.asarray([r[1]for r in src['fit']]);keep=np.asarray([bool(v[-1])for v in FY]);X=[a for a,k in zip(x,keep,strict=True)if k];Y=[a for a,k in zip(FY,keep,strict=True)if k];G=g[keep]
    Cx=[tuple(r[2])for r in src['cal']];Hx=[tuple(r[2])for r in src['held']];cg=np.asarray([r[1]for r in src['cal']]);hg=np.asarray([r[1]for r in src['held']]);assert not set(g)&set(cg)and not set(g)&set(hg)and not set(cg)&set(hg)
    cqual=context_groups(Cx,cg)if meta['scope']=='context'else cg;hqual=context_groups(Hx,hg)if meta['scope']=='context'else hg
    t=perf_counter();m=OpenLexicalTransfer(X,Y,G);fitms=1000*(perf_counter()-t);t=perf_counter();cp=m.predict(Cx);hp=m.predict(Hx);readms=1000*(perf_counter()-t);commit=sha256(json.dumps([(a.label,a.confidence)for a in cp+hp],separators=(',',':')).encode()).hexdigest()
    CY=target('cal');HY=target('held');cy=[a[-1]for a in CY];hy=[a[-1]for a in HY];t=calibrate(cp,cy,cqual,accuracy=.9);ce=evaluate(cp,cy,cqual,t);he=evaluate(hp,hy,hqual,t);ces=evaluate(cp,cy,cg,t);hes=evaluate(hp,hy,hg,t)
    vocab=set(v[-1]for v in Y);known_name=np.asarray([v in vocab for v in hy]);known_source=np.asarray([bool(v[-1])for v in Hx]);unknown_target=np.asarray([not bool(v)for v in hy]);wq=group_weights(hqual);vocab_upper=float(wq[known_name].sum()/max(wq[~unknown_target].sum(),1e-15))
    def subset(mask):
        ix=np.flatnonzero(mask);return evaluate([hp[i]for i in ix],[hy[i]for i in ix],hqual[ix],t)if len(ix)else None
    row=dict(direction=meta['direction'],rank=meta['rank'],scope=meta['scope'],seed=meta['seed'],arm='open_lexical',cal=ce,held=he,cal_species_weighted=ces,held_species_weighted=hes,cal_qualification_groups=len(set(cqual)),held_qualification_groups=len(set(hqual)),held_seen_target=subset(known_name),held_unseen_target=subset(~known_name&~unknown_target),held_missing_source_rank=subset(~known_source&~unknown_target),held_vocabulary_accuracy_upper=vocab_upper,held_target_label_in_fit=int(known_name.sum()),held_source_rank_known=int(known_source.sum()),fit_rows=len(X),fit_groups=len(set(G)),fit_target_vocab=len(vocab),model_bytes=m.logical_bytes,shared_target_codebook_bytes=0,fit_ms=fitms,fit_cv_ms=0.,ridge=None,local_contexts=0,reduced_rank=None,read_cal_held_ms=readms,rules=tuple((tuple(k),v)for k,v in sorted(m.rules.items())),execution_permitted=False)
    return dict(direction=meta['direction'],rank=meta['rank'],scope=meta['scope'],seed=meta['seed'],prediction_commitment=commit,rows=[row])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());cases=[case(a.shards,c)for c in m['cases']]
    print(json.dumps(dict(version='goa.gtdb-open-lexical.v1',manifest=m,cases=cases),sort_keys=True,allow_nan=False))
