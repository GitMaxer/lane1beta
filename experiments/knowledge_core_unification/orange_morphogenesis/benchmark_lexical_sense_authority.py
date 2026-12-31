"""M166 actual native64 cue -> decoded observed lexical sense set.
WordNet source membership is HDC relation memory, no direct ID query.
Context from current corpus ranks observed definitions as hypotheses.
OEWN source revocation and independent corpus change invalidate receipts.
WiC is noncommercial independent contextual audit, no gold labels fitted.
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
from .benchmark_wic_context_senses import WIC_SHA,WIC_URL
from .typed_semantic_microzone import RelationAtlas
from .lexical_sense_authority import SenseRecord,LexicalSenseAuthority

def run(assets):
    _,_,vocab,ix,_,_=source(assets);bank,comp,old,new,_,_=prepare_corpus(assets);p=bank.pin();native=Native(assets,148101)
    cache={}
    def key(w):
        if w not in cache:cache[w]=np.asarray(feature(native.views(tuple(native.ids(w))),'position_map'))
        return cache[w]
    path=assets/'oewn'/'english-wordnet-2025-json.zip';assert sha256(path.read_bytes()).hexdigest()==OEWN_SHA;records=[];ids=[];membership=defaultdict(set);examples=set()
    with zipfile.ZipFile(path) as z:
        for f in z.namelist():
            if not f.startswith(('noun.','verb.','adj.','adv.')):continue
            for sid,s in json.load(z.open(f)).items():
                ids.append(sid);members=sorted({ix[w.lower()] for w in s['members'] if w.lower() in ix})
                if not members:continue
                raw=sha256(json.dumps((OEWN_SHA,sid,s),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest();tokens=[w for text in s['definition'] for w in WORD.findall(text.lower()) if w not in STOP]
                records.append(SenseRecord.observe(sid,raw,members,tokens))
                for i in members:membership[i].add(sid)
                for ex in s.get('example',()):
                    t=ex.get('text') if isinstance(ex,dict) else ex
                    if isinstance(t,str):examples.add(' '.join(WORD.findall(t.lower())))
    atlas=RelationAtlas(tuple(sorted(ids))+tuple(f'lex:{i}' for i in range(len(vocab))),('has_sense',),166101);au=LexicalSenseAuthority(bank,comp,atlas,records,key);pin=au.pin()
    # Source-degree stratified lexical cue audit; no WiC label selection.
    rng=np.random.default_rng(166101);chosen=[]
    for lo,hi in ((1,1),(2,4),(5,10),(11,100000)):
        v=sorted(i for i,s in membership.items() if lo<=len(s)<=hi);chosen+=list(map(int,rng.choice(v,min(48,len(v)),replace=False)))
    before={};counts={};widths={str(x):0 for x in (256,512,1024)}
    for i in chosen:
        q=au.query(key(vocab[i]),(),expected_pin=pin);stats=counts.setdefault(str(min(len(membership[i]),11)),dict(total=0,member_exact=0,unqualified=0));stats['total']+=1
        if q is None or q.membership_receipt is None:stats['unqualified']+=1;continue
        assert q.lexical_receipt.row==i and {x[0] for x in q.hypotheses}==membership[i]
        stats['member_exact']+=1;widths[str(q.membership_receipt.candidate.width)]+=1;before[i]=q
    # Fixed independent contextual examples; no gold used to select sense.
    wpath=assets/'wic'/'WiC_dataset.zip';assert sha256(wpath.read_bytes()).hexdigest()==WIC_SHA
    with zipfile.ZipFile(wpath) as z:
        data=z.read('test/test.data.txt').decode().splitlines();labels=z.read('test/test.gold.txt').decode().splitlines()
    order=rng.permutation(len(data))[:256];wic=[]
    for i in order:
        w,tag,idx,s1,s2=data[i].split('\t');w=w.lower();pos=tuple(map(int,idx.split('-')));xx=[]
        for sentence,j in zip((s1,s2),pos):
            seq=sentence.split()
            if not 0<=j<len(seq):xx=[];break
            toks=[t for t in WORD.findall(' '.join(seq[:j]+seq[j+1:]).lower()) if t not in STOP];xx.append(tuple(key(t) for t in toks[:32]))
        if len(xx)!=2:continue
        qs=[au.query(key(w),ctx,expected_pin=pin) for ctx in xx];valid=all(q is not None and q.status=='context_ranked' and q.hypotheses[0][1] is not None for q in qs)
        if valid:
            for q,ctx in zip(qs,xx):assert au.requalify(q,key(w),ctx,expected_pin=pin)==q
        wic.append(dict(valid=valid,correct=int(qs[0].hypotheses[0][0]==qs[1].hypotheses[0][0])==int(labels[i]=='T') if valid else False,overlap=any(' '.join(WORD.findall(s.lower())) in examples for s in (s1,s2))))
    # One actual observed synset record revoked after all queries. Verify
    # affected membership vs independent rebuilt current source owner.
    target=next(q.hypotheses[0][0] for q in before.values());rec=next(r for r in records if r.synset==target);affected=set(rec.members);prior={i:au.diagnostic_membership(i) for i in before}
    pp=au.revoke(target,expected_pin=pin,expected_source=rec.digest());ref=LexicalSenseAuthority(bank,comp,atlas,[r for r in records if r.synset!=target],key)
    stale=0;unchanged=0;exact=0;removed=0
    for i,q in before.items():
        assert au.requalify(q,key(vocab[i]),(),expected_pin=pin) is None;stale+=1
        x=au.query(key(vocab[i]),(),expected_pin=pp);y=ref.query(key(vocab[i]),(),expected_pin=ref.pin())
        assert (x is None)==(y is None)
        if x is not None:
            assert x.hypotheses==y.hypotheses and x.status==y.status
            assert not any(z[0]==target for z in x.hypotheses)
        exact+=1
        if i not in affected:assert au.diagnostic_membership(i)==prior[i];unchanged+=1
        else:removed+=1
    bank.replace(old.source,new,expected_pin=p,expected_old=old.pin);assert all(au.query(key(vocab[i]),(),expected_pin=pp) is None for i in chosen[:64])
    p2=au.refresh_context(expected_pin=pp);after=sum(au.query(key(vocab[i]),(),expected_pin=p2) is not None for i in chosen[:64]);assert native.pins()==native.initial
    def audit(z):
        a=[q for q in z if q['valid']];return dict(total=len(z),covered=len(a),top_sense_overlap_accuracy=float(np.mean([q['correct'] for q in a])) if a else None)
    return dict(scope='observed lexical membership HDC decode through actual native64 cue, contextual sense hypotheses only, current lexical and corpus source lifecycle, WiC noncommercial audit',sources=[OEWN_URL,WIC_URL,WIKI_URL],oewn_sha=OEWN_SHA,wic_sha=WIC_SHA,wiki_sha=WIKI_SHA,assets=ASSETS,atlas_identities=len(atlas.ids),observed_sense_records=len(records),observed_words=len(membership),cue_queries=len(chosen),qualified=len(before),degree_audit=counts,width_counts=widths,wic=dict(all=audit(wic),no_exact_example=audit([z for z in wic if not z['overlap']])),lexical_revoke=dict(stale=stale,unaffected_exact=unchanged,affected_checked=removed,independent_exact=exact),corpus_swap=dict(stale_refused=64,refreshed_available=after),complete=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=run(a.assets);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print(z,flush=True)
