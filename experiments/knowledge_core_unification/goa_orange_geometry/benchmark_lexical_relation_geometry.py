"""GEO10 explicit WordNet noun relation inventory, lexical category heldout.

No graph traversal or paths. Candidate lists are constructed by flat source
lexical feature similarity and deterministic sampling, then held frozen across
all arms. A target absence is not an authoritative negative fact.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse,collections,functools,hashlib,json,re,time,zipfile
import numpy as np
from .lexical_relation_geometry import INPUT_DIM,OUTPUT_DIMS,GEOMETRY_MODES,CONTROL_MODES,fit_metric

WN_ARCHIVE='cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'
WN_NOUN='489f145e0f68877c0be5bd0eb4117adaaac52f38f6204eb8d85dbe2158b614cc'
GROUPS=(4,5,6,8,10,14,15,17,20,23,28)
SEEDS=(100901,100907,100913)
RELATIONS=('@','%p')
RATES=(.003,.01)
WORDS=re.compile(r'[a-z0-9]+')

@dataclass(frozen=True)
class Node:
    source_id:int
    group:int
    lemmas:tuple[str,...]
    definition:str


def parse_noun(data):
    nodes={};edges=[]
    # Header contains license/version, starts with whitespace. Actual offsets
    # must begin in column 0 with exactly eight decimal digits.
    for line in data.decode('ascii').splitlines():
        if not re.match(r'^\d{8} ',line):continue
        q,sep,g=line.partition('|');fields=q.split()
        if not sep or len(fields)<5 or fields[2]!='n':raise ValueError('malformed noun record')
        sid=int(fields[0]);group=int(fields[1]);count=int(fields[3],16);k=4+2*count;n=int(fields[k]);k+=1
        if len(fields)!=k+4*n or sid in nodes:raise ValueError('malformed/duplicate source record')
        lemmas=tuple(fields[4+2*i].lower() for i in range(count));definition=g.strip().split('; "',1)[0].lower()
        nodes[sid]=Node(sid,group,lemmas,definition)
        for i in range(n):
            symbol,target,pos,source_target=fields[k+4*i:k+4*i+4]
            if symbol in RELATIONS and pos=='n' and source_target=='0000':edges.append((sid,int(target),symbol))
    if any(a not in nodes or b not in nodes for a,b,r in edges) or len(set(edges))!=len(edges):raise ValueError('invalid edge endpoints or duplicate')
    return nodes,tuple(edges)


def load_archive(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    if h.hexdigest()!=WN_ARCHIVE:raise ValueError('archive digest changed')
    with zipfile.ZipFile(path) as z:
        b=z.read('wordnet/data.noun');names={int(l.split()[0]):l.split()[1] for l in z.read('wordnet/lexnames').decode().splitlines()};readme=z.read('wordnet/README');license=z.read('wordnet/LICENSE')
    if hashlib.sha256(b).hexdigest()!=WN_NOUN or b'WordNet 3.0' not in readme or b'Princeton University' not in license:raise ValueError('unexpected member/version')
    return (*parse_noun(b),names)


@functools.lru_cache(maxsize=131072)
def _slot(token):
    h=hashlib.sha256(b'GEO10:lexicalhash:v1\0'+token.encode('ascii')).digest();return int.from_bytes(h[:8],'little')%INPUT_DIM,1. if h[8]&1 else -1.


def _hash_text(text):
    counts=collections.Counter();words=WORDS.findall(text.lower())
    for w in words:
        counts['w:'+w]+=1
        p='^'+w+'$'
        for j in range(len(p)-2):counts['c:'+p[j:j+3]]+=1
    a=np.zeros(INPUT_DIM)
    for token,count in sorted(counts.items()):
        j,sign=_slot(token);a[j]+=sign*np.sqrt(count)*(1. if token[0]=='w' else .5)
    return a/max(np.linalg.norm(a),1e-12)


def lexical(node):
    a=_hash_text(' '.join(node.lemmas));b=_hash_text(node.definition);v=.5*(a+b)
    return v/max(np.linalg.norm(v),1e-12)


@dataclass(frozen=True)
class Inventory:
    queries:np.ndarray
    candidates:np.ndarray
    positives:np.ndarray
    source_ids:np.ndarray
    candidate_ids:np.ndarray
    groups:np.ndarray
    relation:str

    @property
    def sha(self):
        h=hashlib.sha256(b'GEO10:inventory:v1\0'+WN_NOUN.encode()+b'\0'+self.relation.encode())
        for a,t in ((self.source_ids,'<i8'),(self.candidate_ids,'<i8'),(self.groups,'<i8'),(self.positives,'<i8'),(self.queries,'<f8'),(self.candidates,'<f8')):
            h.update(str(a.shape).encode()+b'\0');h.update(np.ascontiguousarray(a,dtype=t).tobytes())
        return h.hexdigest()

    @property
    def entity_ids(self):return set(map(int,self.source_ids))|set(map(int,self.candidate_ids.ravel()))


def make_inventory(nodes,edges,features,groups,relation,seed,cap=240):
    q=[];c=[];p=[];ss=[];cc=[];gg=[]
    for group in sorted(groups):
        # Explicit direct pointers restricted to local lexicographer category.
        local=[(a,b) for a,b,r in edges if r==relation and nodes[a].group==group and nodes[b].group==group and a!=b]
        known=collections.defaultdict(set)
        for a,b in local:known[a].add(b)
        targets=np.array(sorted({b for a,b in local}),dtype=np.int64);tx=np.stack([features[int(b)] for b in targets]);rng=np.random.default_rng(seed+group*1009+RELATIONS.index(relation)*1237)
        order=rng.permutation(np.array(sorted(known),dtype=np.int64));added=0
        for source in order:
            source=int(source);pos=int(rng.choice(sorted(known[source])));legal=np.array([i for i,b in enumerate(targets) if int(b) not in known[source] and int(b)!=source],dtype=np.int64)
            if len(legal)<31:continue
            v=features[source];score=tx@v
            # Exact flat local target lexical ranking; no adjacency lookup at query time,
            # no traversal. Gold observed target filter only to construct evaluation list.
            hard=legal[np.lexsort((targets[legal],-score[legal]))[:15]]
            remaining=np.setdiff1d(legal,hard,assume_unique=True);random=rng.choice(remaining,size=16,replace=False)
            ids=np.r_[np.array([pos],dtype=np.int64),targets[hard],targets[random]];perm=rng.permutation(32);ids=ids[perm];positive=int(np.where(perm==0)[0][0])
            if len(set(map(int,ids)))!=32 or any(int(t) in known[source] for k,t in enumerate(ids) if k!=positive):raise AssertionError('candidate leakage')
            q.append(v);c.append(np.stack([features[int(b)] for b in ids]));p.append(positive);ss.append(source);cc.append(ids);gg.append(group);added+=1
            if added==cap:break
        if added==0:raise ValueError(f'empty group {group} for {relation}')
    return Inventory(np.stack(q),np.stack(c),np.asarray(p,dtype=np.int64),np.asarray(ss,dtype=np.int64),np.stack(cc),np.asarray(gg,dtype=np.int64),relation)


def verify_disjoint(*inventories):
    for i,x in enumerate(inventories):
        for y in inventories[:i]:
            if set(x.groups)&set(y.groups) or x.entity_ids&y.entity_ids:raise ValueError('source/entity leakage')
    return True


def rank_stats(score,inv):
    score=np.asarray(score,dtype=np.float64)
    if score.shape!=(len(inv.queries),32) or not np.isfinite(score).all():raise ValueError('invalid fixed candidate score inventory')
    idx=np.arange(len(score));positive=score[idx,inv.positives];rank=1+np.sum((score>=positive[:,None])&(np.arange(score.shape[1])[None,:]!=inv.positives[:,None]),axis=1) # pessimistic ties
    rows={}
    for g in sorted(set(map(int,inv.groups))):
        r=rank[inv.groups==g];rows[str(g)]=dict(count=len(r),mrr=float(np.mean(1/r)),top1=int(np.sum(r==1)),top10=int(np.sum(r<=10)),pairwise_rank_accuracy=float(np.mean((32-r)/31)))
    return dict(count=len(rank),mrr=float(np.mean(1/rank)),macro_mrr=float(np.mean([r['mrr'] for r in rows.values()])),top1=int(np.sum(rank==1)),top10=int(np.sum(rank<=10)),mean_rank=float(np.mean(rank)),pairwise_rank_accuracy=float(np.mean((32-rank)/31)),per_group=rows)


def eval_model(model,inv):
    # Chunk batches bound peak scratch; same list/order for all models.
    t=time.perf_counter();scores=np.concatenate([model.score_list(inv.queries[i:i+128],inv.candidates[i:i+128]) for i in range(0,len(inv.queries),128)]);ms=1000*(time.perf_counter()-t)
    return rank_stats(scores,inv),ms


def lexical_baseline(inv):return rank_stats(np.einsum('nd,nkd->nk',inv.queries,inv.candidates),inv)


def panel(nodes,edges,features,relation,seed,width,cap=240,epochs=20):
    order=np.random.default_rng(seed).permutation(GROUPS)
    fit,cal,held=[make_inventory(nodes,edges,features,groups,relation,seed,cap) for groups in (order[:5],order[5:8],order[8:])];verify_disjoint(fit,cal,held)
    digest=fit.sha;rows={}
    for mode in GEOMETRY_MODES+CONTROL_MODES:
        options=[]
        for lr in RATES:
            t=time.perf_counter();model,history=fit_metric(fit.queries,fit.candidates,fit.positives,mode,width,digest,seed=seed,lr=lr,epochs=epochs);train_ms=1000*(time.perf_counter()-t)
            stats,cal_ms=eval_model(model,cal);options.append((stats['macro_mrr'],lr,model,stats,train_ms,cal_ms,history))
        _,lr,model,stats,train_ms,cal_ms,history=max(options,key=lambda a:a[0]);hs,held_ms=eval_model(model,held)
        rows[mode]=dict(cal=stats,held=hs,lr=lr,train_ms=train_ms,cal_ms=cal_ms,held_ms=held_ms,history=history,retained_numeric_bytes=model.retained_numeric_bytes,state_sha256=model.state_digest,all_cal=[dict(macro_mrr=a[0],lr=a[1]) for a in options])
    geom=max(GEOMETRY_MODES,key=lambda m:rows[m]['cal']['macro_mrr']);control=max(CONTROL_MODES,key=lambda m:rows[m]['cal']['macro_mrr'])
    guarded=geom if rows[geom]['cal']['macro_mrr']>rows[control]['cal']['macro_mrr']+.01 else control
    return dict(relation=relation,width=width,seed=seed,fit_groups=list(map(int,order[:5])),cal_groups=list(map(int,order[5:8])),held_groups=list(map(int,order[8:])),fit_source_sha256=digest,cal_source_sha256=cal.sha,held_source_sha256=held.sha,fit_count=len(fit.queries),cal_count=len(cal.queries),held_count=len(held.queries),fit_entities=len(fit.entity_ids),cal_entities=len(cal.entity_ids),held_entities=len(held.entity_ids),cal_geometry_selected=geom,cal_control_selected=control,guarded_selected=guarded,rows=rows,lexical_control_cal=lexical_baseline(cal),lexical_control_held=lexical_baseline(held))


def summary(rows):
    out={}
    for r in RELATIONS:
        for w in OUTPUT_DIMS:
            rr=[p for p in rows if p['relation']==r and p['width']==w]
            if not rr:continue
            def agg(rs):return dict(macro_mrr=float(np.mean([x['held']['macro_mrr'] for x in rs])),micro_mrr=float(np.mean([x['held']['mrr'] for x in rs])),held_top1=sum(x['held']['top1'] for x in rs),held_top10=sum(x['held']['top10'] for x in rs),held_count=sum(x['held']['count'] for x in rs),mean_ms=float(np.mean([x['held_ms'] for x in rs])),mean_train_ms=float(np.mean([x['train_ms'] for x in rs])),numeric_bytes=rs[0]['retained_numeric_bytes'])
            out[f'{r}/{w}D']={'panels':len(rr),'promoted':sum(p['guarded_selected'] in GEOMETRY_MODES for p in rr),'geometry_held_wins':sum(p['rows'][p['cal_geometry_selected']]['held']['macro_mrr']>p['rows'][p['cal_control_selected']]['held']['macro_mrr'] for p in rr),'geometry_selected':agg([p['rows'][p['cal_geometry_selected']] for p in rr]),'control_selected':agg([p['rows'][p['cal_control_selected']] for p in rr]),'guarded':agg([p['rows'][p['guarded_selected']] for p in rr]),'lexical_baseline_mrr':float(np.mean([p['lexical_control_held']['macro_mrr'] for p in rr])),'arms':{m:agg([p['rows'][m] for p in rr]) for m in GEOMETRY_MODES+CONTROL_MODES}}
    return out


def run(path,quick=False):
    nodes,edges,names=load_archive(path);eligible=[(a,b,r) for a,b,r in edges if nodes[a].group==nodes[b].group and nodes[a].group in GROUPS];ids=sorted({x for a,b,r in eligible for x in (a,b)});t=time.perf_counter();features={i:lexical(nodes[i]) for i in ids};print(f'parsed {len(nodes)} nodes, {len(edges)} explicit pointers, {len(eligible)} eligible edges, {len(features)} lexical rows in {time.perf_counter()-t:.2f}s',flush=True)
    panels=[]
    for seed in SEEDS[:1] if quick else SEEDS:
        for relation in RELATIONS:
            for width in OUTPUT_DIMS:
                t=time.perf_counter();rows=panel(nodes,eligible,features,relation,seed,width,cap=40 if quick else 240,epochs=3 if quick else 20);panels.append(rows);print(f'{seed} {relation} {width} {rows["cal_geometry_selected"]} vs {rows["cal_control_selected"]} {time.perf_counter()-t:.1f}s',flush=True)
    return dict(scope='Detached lexical geometry, exact direct noun hypernym and part meronym pointers only, category/entities disjoint, no graph paths, HKB authority, native cognition, or true-negative fact claims. Source gloss can contain target lemma.',archive_sha256=WN_ARCHIVE,noun_member_sha256=WN_NOUN,source_url='https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip',source_attribution='WordNet 3.0 Copyright 2006 by Princeton University. All rights reserved. Princeton WordNet license applies; external dataset not copied.',nodes=len(nodes),direct_pointers=len(edges),eligible_pointers=len(eligible),feature_entities=len(features),group_names={str(g):names[g] for g in GROUPS},quick=quick,panels=panels,summary=summary(panels))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wordnet',type=Path,required=True);p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO10_WORDNET_RESULTS.json'));a=p.parse_args();d=run(a.wordnet,a.quick);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
