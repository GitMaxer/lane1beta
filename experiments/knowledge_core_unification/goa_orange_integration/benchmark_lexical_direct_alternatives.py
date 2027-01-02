"""Actual WordNet direct records: HKB refusal and external context ranking."""
import argparse,collections,json
from pathlib import Path
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import EVENT,QUERY,encode
from ..goa_orange_geometry.benchmark_lexical_relation_geometry import load_archive,_hash_text,lexical,GROUPS,WN_ARCHIVE,WN_NOUN,WORDS
from .direct_alternative_atlas import current_direct_alternatives
from .phase_arc_geometry import TAU

def normalized(x):return x/max(np.linalg.norm(x),1e-12)

def target_features(node):
    words=WORDS.findall(node.definition);mid=(len(words)+1)//2;first=words[:mid];last=words[mid:]
    known=set(first)|set(WORDS.findall(' '.join(node.lemmas)))
    cue=tuple(w for w in last if w not in known)
    v=normalized(_hash_text(' '.join(node.lemmas))+_hash_text(' '.join(first)))
    return v,(_hash_text(' '.join(cue))if cue else None)

def event(rel,s,t,ctx):
    name=f'wn3:{s}:{rel}:{t}'
    return encode(dict(version=EVENT,origin='external',source=name,revision=0,group='wordnet-3.0',event=name,scope='wordnet-3.0',context=ctx,time=1,predicate=rel,left=f'n:{s}',right=f'n:{t}',present=True,before={},after={},intervals={}))

def query(rel,s,ctx):
    roles=('child','parent')if rel=='hypernym'else('whole','part')
    return encode(dict(version=QUERY,scope='wordnet-3.0',context=ctx,time=1,provenance='wordnet-3.0',cue64=[0.]*64,micro={},uncertain=False,
        orientations=[dict(predicate=rel,from_role=roles[0],identity=f'n:{s}',to_role=roles[1],confidence=.9)]))

def run(path):
    nodes,edges,_=load_archive(path);by=collections.defaultdict(lambda:collections.defaultdict(set))
    for a,b,rel in edges:by[rel][a].add(b)
    summary={};audit=[];panels=[]
    for seed in (26301,26303,26309):
        rng=np.random.default_rng(seed);groups=rng.permutation(GROUPS)[:4];W=rng.normal(size=(128,256));freq=rng.normal(size=(128,128))*.15
        for group in groups:
            for pointer,rel in (('@','hypernym'),('%p','meronym')):
                sources=by[pointer]
                amb=[i for i,ts in sources.items()if nodes[i].group==group and 2<=len(ts)<=8]
                uni=[i for i,ts in sources.items()if nodes[i].group==group and len(ts)==1]
                selected=tuple(map(int,rng.permutation(sorted(amb))[:8]))+tuple(map(int,rng.permutation(sorted(uni))[:4]))
                if not selected:continue
                ctx=f'lexcat:{int(group)}';ids=tuple(sorted({f'n:{i}'for i in selected}|{f'n:{j}'for i in selected for j in sources[i]}))
                body=KnowledgeBody(f'wn-atlas:{seed}:{group}:{rel}',ids,{'hypernym':('child','parent'),'meronym':('whole','part')})
                ns=body._owner.namespace;edge_count=0
                for i in selected:
                    for j in sorted(sources[i]):body.write(event(rel,i,j,ctx));edge_count+=1
                before=body.dumps();row=dict(seed=seed,group=int(group),relation=rel,selected=len(selected),edges=edge_count,ambiguous=0,insufficient=0,qualified=0,source_calls=0,event_checks=0,source_bytes=0,context_cues=0,skipped_cues=0)
                for i in selected:
                    targets=tuple(sorted(sources[i]));a=current_direct_alternatives(body,namespace=ns,packet=query(rel,i,ctx))
                    row['source_calls']+=a.source_calls;row['event_checks']+=a.event_checks;row['source_bytes']+=a.source_bytes
                    row['ambiguous']+=int(a.source_status=='ambiguous');row['insufficient']+=int(a.source_status=='insufficient_evidence');row['qualified']+=int(a.status=='current_explicit_alternatives')
                    # Stock two-group policy must not be bypassed by duplicating
                    # WordNet records; external ranking is explicitly separate.
                    assert not a.alternatives and (a.source_status=='ambiguous'if len(targets)>1 else a.source_status=='insufficient_evidence')
                    if len(targets)<2:continue
                    features=[target_features(nodes[j])for j in targets];C=np.stack([f[0]for f in features]);src=lexical(nodes[i])
                    for j,(v,cue) in enumerate(features):
                        if cue is None:row['skipped_cues']+=1;continue
                        row['context_cues']+=1;blend=normalized(cue+.25*src)
                        scores={'uniform':np.zeros(len(C)),'source_hash':C@src,'cue_hash':C@cue,'blend_hash':C@blend}
                        for width in (64,256):
                            P=W[:,:width];proj=C@P;q=blend@P;den=np.maximum(np.linalg.norm(proj,axis=1)*np.linalg.norm(q),1e-12)
                            scores[f'flat{width}']=(proj@q)/den
                            phase=C@freq[:,:width//2];qphase=blend@freq[:,:width//2];scores[f'fpe{width}']=np.mean(np.cos(TAU*(phase-qphase[None])),axis=1)
                        for method,score in scores.items():
                            rank=1+int(np.sum((score>=score[j])&(np.arange(len(score))!=j)))
                            sr=summary.setdefault(f'{rel}/{method}',dict(n=0,top1=0,mrr=0.,alternatives=0))
                            sr['n']+=1;sr['top1']+=int(rank==1);sr['mrr']+=1/rank;sr['alternatives']+=len(C)
                    panels.append(dict(seed=seed,group=int(group),relation=rel,source=i,alternatives=len(targets))) 
                assert body.dumps()==before;audit.append(row)
    for r in summary.values():r['mrr']/=max(1,r['n'])
    return dict(archive_sha=WN_ARCHIVE,noun_sha=WN_NOUN,audit=audit,summary=summary,panels=panels,caveat='Actual WordNet direct corpus records, single group under stock two-group HKB policy, unqualified. External corpus-only candidate cues are withheld gloss words (same record, not independent evidence), all alternatives truly recorded. No source fact or native claim; no graph traversal or raw source text stored.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wordnet',type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(a.wordnet),indent=2))
