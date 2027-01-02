"""Detached replay on genuinely admitted wrapper training text.
Factorize hashing, stem compression, prefix membership and margin. Native
ontology API and update order retained. Not integrated or proof of semantics.
"""
import argparse,json,math
from collections import defaultdict
import torch
import torch.nn.functional as F
from ziwago.cortex.genesis_engine import EmergentOntologicalRoleDiscovery
from hash_fields import independent
P_STRIP=" .,!?;:'()[]{}"+chr(34)
LIGHT_STOP={"the","a","an","to","of","in","on","is","are","and","or","my","your","his","her","when"}

class Variant(EmergentOntologicalRoleDiscovery):
    def __init__(self,*,full=False,exact=False,ind=False,margin=0.):
        super().__init__(2048)
        self.full=full;self.exact=exact;self.ind=ind;self.margin=margin
    def _ctx_token_bits(self,word,d):
        return independent((d,word),self.n_bins) if self.ind else super()._ctx_token_bits(word,d)
    def observe_sentence_stdp(self,sentence,register_as_canonical=False,lr=1.):
        if not self.full:return super().observe_sentence_stdp(sentence,register_as_canonical,lr)
        w=[x.strip(P_STRIP).lower() for x in sentence.split() if x.strip(P_STRIP)]
        w=[x for x in w if len(x)>=3 and x not in LIGHT_STOP]
        for i,t in enumerate(w):
            if t in self.FUNCTION_WORDS_ONLY:continue
            if register_as_canonical and len(t)>=4:self.canonical_anchors.add(t)
            elif not register_as_canonical and t in self.canonical_anchors:continue
            vec=self.word_context_sdr.setdefault(t,torch.zeros(self.n_bins))
            for d in (-2,-1,1,2):
                j=i+d
                if 0<=j<len(w):
                    for b in self._ctx_token_bits(w[j],d):vec[b]+=float(lr)*1.2
                    for b in self._ctx_token_bits(w[j],-1 if d<0 else 1):vec[b]+=float(lr)*.8
    def discover_emergent_role_bindings(self,utterance,similarity_threshold=.34):
        if not self.exact and not self.margin:
            return super().discover_emergent_role_bindings(utterance,similarity_threshold)
        w=[x.strip(P_STRIP).lower() for x in utterance.split() if len(x.strip(P_STRIP))>=4 and x.strip(P_STRIP).lower() not in self.FUNCTION_WORDS_ONLY]
        words=set(w)
        def contains(term,vocab):
            return term in vocab or (not self.exact and len(term)>=5 and any(x.startswith(term[:5]) for x in vocab))
        slots=set();vocab=set()
        for va,vs in self.schema_records:
            if sum(contains(x,va) for x in words)>=2:
                slots|=vs;vocab|=va
        fillers=[x for x in w if x in self.word_context_sdr and not contains(x,vocab)]
        candidates=sorted(x for x in slots if not contains(x,words))
        per_slot=defaultdict(list)
        for filler in fillers:
            v=self.word_context_sdr[filler]
            if float(v.norm())<1e-5:continue
            scores=[]
            for canon in candidates:
                c=self.word_context_sdr.get(canon)
                if c is not None and float(c.norm())>=1e-5:
                    scores.append((float(torch.dot(F.normalize(v,dim=0),F.normalize(c,dim=0))),canon))
            scores.sort(key=lambda t:(-t[0],t[1]))
            if not scores or scores[0][0]<similarity_threshold:continue
            if self.margin and (len(scores)>1 and scores[0][0]-scores[1][0]<self.margin):continue
            per_slot[scores[0][1]].append((scores[0][0],filler))
        result={}
        for canon,scores in per_slot.items():
            scores.sort(key=lambda t:-t[0])
            if self.margin:
                unique={f:s for s,f in scores}
                if len(unique)>1 and sorted(unique.values(),reverse=True)[0]-sorted(unique.values(),reverse=True)[1]<self.margin:continue
                if fillers.count(scores[0][1])!=1:continue
            result[canon]=(scores[0][1],round(scores[0][0],4))
        return result

def normalize(m):return {k.lower():v.lower() for k,v in m.items()}

def main():
    p=argparse.ArgumentParser();p.add_argument('receipts',nargs='+');a=p.parse_args()
    arms={'native':{},'independent':{'ind':True},'full':{'full':True},
          'exact_schema':{'exact':True},'full_exact_independent':{'full':True,'exact':True,'ind':True},
          'full_exact_margin':{'full':True,'exact':True,'ind':True,'margin':.05}}
    rows=[]
    for path in a.receipts:
        receipt=json.load(open(path))
        for run in receipt['runs']:
            train=[v for r in run['training'] for v in r['observed']]
            queries=[r for r in run['queries'] if r['arm']=='stock']
            for name,args in arms.items():
                o=Variant(**args);replay=[]
                for x in train:
                    d=o.register_training_pair(x['prompt'],x['response'],lr=1.5)
                    if name=='native':assert {k:list(v) for k,v in d.items()}==x['discovery']
                    replay.append(d)
                for q in queries:
                    d=o.discover_emergent_role_bindings(q['source'])
                    if name=='native':assert {k:list(v) for k,v in d.items()}==q['native_discovery']
                    m={k:v[0] for k,v in d.items()}
                    rows.append(dict(seed=run['seed'],fixture=run.get('fixture','base'),name=name,index=q['index'],kind=q['kind'],
                                     expected=q['expected'],binding=m,correct=normalize(m)==normalize(q['expected'])))
    out={}
    for name in arms:
        a=[r for r in rows if r['name']==name];pos=[r for r in a if r['kind']=='supported'];neg=[r for r in a if r['kind']!='supported']
        out[name]=dict(pos_correct=sum(r['correct'] for r in pos),pos_total=len(pos),neg_nonempty=sum(bool(r['binding']) for r in neg),neg_total=len(neg))
    print(json.dumps(dict(metrics=out,rows=rows),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
