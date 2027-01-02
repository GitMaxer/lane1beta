"""Frozen GEO46 equal-budget simple comparator admission-subset audit only."""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_lexical_relation_geometry import WN_ARCHIVE,WN_NOUN,GROUPS,RELATIONS,load_archive,lexical
from .lexical_directed_contrastive import fit_space,hash_vector,sparse_doc,split_lemma,sham,rank_stats,raw_score
from .benchmark_lexical_directed_contrastive import make_list,verify,raw_text,zscores
from .lexical_ambiguity_refinement import margin,subset,gate_score,lexical_features,fit_residual
def run(path,result,out):
    d=json.loads(result.read_text());nodes,edges,_=load_archive(path);raw={};rows=[]
    for seed in sorted({r['seed']for r in d['panels']}):
        order=np.random.default_rng(seed).permutation(GROUPS);groups=(order[:5],order[5:8],order[8:])
        keep,part=split_lemma(nodes,groups);eligible=[(a,b,r)for a,b,r in edges if a in keep and b in keep and nodes[a].group==nodes[b].group]
        ids=sorted({i for a,b,r in eligible for i in (a,b)});space=fit_space([nodes[i]for i in keep if part[nodes[i].group]==0])
        f={};sd={}
        for i in ids:
            if i not in raw:raw[i]=lexical(nodes[i])
            f[i]=hash_vector(nodes[i],space);sd[i]=sparse_doc(nodes[i],space)
        for panel in [r for r in d['panels']if r['seed']==seed]:
            rel=panel['relation'];fit,cal,held=[make_list(nodes,eligible,f,raw,gg,rel,seed)[0]for gg in groups]
            if [r.digest()for r in (fit,cal,held)]!=panel['inventories']:raise AssertionError('frozen inventory changed')
            w=panel['lex_weight'];arrays=[]
            for inv in (fit,cal,held):
                _,c,b=raw_text(inv,raw,sd,space);base=w*zscores(c,inv.mask)+(1-w)*zscores(b,inv.mask)
                L=lexical_features(inv,nodes,raw,sd,space,c,b,raw_score(inv,'cos'));arrays.append((base,L))
            bf,Lf=arrays[0];fm=margin(bf,fit.mask)<=panel['gate_thresholds'][-1];sub=subset(fit,fm);wrong=sham(sub,seed+125)
            scores={};gates={}
            for name,p in [('simple_actual',sub.pos),('simple_sham',wrong)]:
                info=panel['arms'][name];reg=info['reg'];t,_=fit_residual(sub,bf[fm],Lf[fm],p,reg);t,_=fit_residual(sub,bf[fm],Lf[fm],p,reg,initial=t,maxiter=300)
                g=info['choice'];scores[name]=[];gates[name]=[]
                for (base,L),inv,sp in zip(arrays[1:],(cal,held),('cal','held')):
                    s,m=gate_score(base,L@t,inv.mask,g['threshold'],g['alpha'])
                    if abs(rank_stats(s,inv)['macro_mrr']-info[sp]['macro_mrr'])>1e-12:raise AssertionError('frozen comparator changed')
                    scores[name].append(s);gates[name].append(m)
            rec={}
            for j,(inv,sp)in enumerate(((cal,'cal'),(held,'held'))):
                G=gates['simple_actual'][j];base=arrays[j+1][0]
                if not G.any():rec[sp]=dict(n=0);continue
                q=subset(inv,G);a=rank_stats(scores['simple_actual'][j][G],q);b=rank_stats(base[G],q);c=rank_stats(scores['simple_sham'][j][G],q)
                rec[sp]=dict(n=int(G.sum()),actual=a,baseline=b,sham=c,gain=a['macro_mrr']-b['macro_mrr'],sham_gain=a['macro_mrr']-c['macro_mrr'])
            rows.append(dict(seed=seed,relation=rel,admitted=rec))
            out.write_text(json.dumps(dict(archive=WN_ARCHIVE,member=WN_NOUN,panels=rows),separators=(',',':'),allow_nan=False))
            print(seed,rel,rec['held'].get('gain'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wordnet',type=Path,required=True);p.add_argument('--result',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.wordnet,a.result,a.out)
