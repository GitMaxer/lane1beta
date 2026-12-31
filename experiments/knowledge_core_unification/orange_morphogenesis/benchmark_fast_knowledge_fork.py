"""M370 compare exact in-memory knowledge fork vs archive reconstruction.
Same actual three-owner observed source transaction, failed late operation,
original generation unchanged, new coherent M and full bundle byte parity.
No durability or native state clone claim for in-memory fork.
"""
import argparse,json,random,time,threading
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .benchmark_corpus_hdc_geometry import source,WIKI_SHA,WIKI_URL
from .benchmark_oewn_source_acquisition import held_rows
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .typed_source_journal import TypedSourceJournal
from .lexical_sense_authority import LexicalSenseAuthority,SenseRecord
from .corpus_context_bank import Packet
from .knowledge_bundle import BundleOwners,seal_bundle,restore_bundle
from .knowledge_generation_store import KnowledgeGenerationStore,ObservedMutation,generation
from .benchmark_knowledge_bundle import audit,encoder_id
def run(core,seed,data,assets):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;stock,key,keys,fixed=prepare(core,seed,data,transactional_index=True,advanced_paths=True);a=stock.lexical;b=a.base;c=a.composer;atlas=a.atlas;ep=encoder_id(core);clock=int(core.chemistry.tick);rng=np.random.default_rng(seed+370000)
    l=LexicalSenseAuthority(b,c,atlas,records,key,merkle_pin=True);j=TypedSourceJournal(atlas,sources);owner=BundleOwners(b,c,j,l);store=KnowledgeGenerationStore(owner,keys,b._projection,c._weights,key,encoder_pin=ep);p=store.pin()
    # Actual source packets; controlled disclosure subset from observed source.
    docs,encoded,v,ix,counts,sl=source(assets);existing=set(b._fit)|set(b._support);available=[i for i in range(len(docs)) if f'{WIKI_SHA}:article:{i}' not in existing];i=int(rng.choice(available));pkt=Packet.observe(f'{WIKI_SHA}:article:{i}',encoded[i])
    h=held_rows(assets/'oewn'/'english-wordnet-2025-json.zip',ids,graph);src=h[str(rng.choice(sorted(s for s,x in h.items() if x.edges)))];candidate=[r for r in records if len(r.members)>=2];old=None
    for i in rng.permutation(len(candidate)):
        r=candidate[i]
        if all(a.base.admit_prepared(key(vocab[k]),expected_pin=b.pin()) is None for k in r.members):continue
        old=r;break
    assert old is not None
    new=SenseRecord.observe(old.synset,sha256(repr(('controlled-membership-subset-v1',old.raw_pin,old.members[:1])).encode()).hexdigest(),old.members[:1],old.gloss_words)
    pool=sorted(i for i,s in membership.items() if 1<=len(s)<=5);rows=list(dict.fromkeys(list(old.members)+[int(x) for x in rng.choice(pool,size=24,replace=False)]))[:24];queries=[[i,[]]for i in rows];before=audit(l,j,key,vocab,queries)
    prefix=(ObservedMutation('corpus.add',pkt),ObservedMutation('typed.admit',src));plan=prefix+(ObservedMutation('lexical.replace',new,expected_source=old.digest()),)
    # Independent fresh reference prepared from same coherent base.
    blob,receipt=seal_bundle(b,j,l,expected_corpus=b.pin(),expected_typed=j.owner.pin(),expected_lexical=l.pin(),encoder_pin=ep);ref=restore_bundle(blob,keys,b._projection,c._weights,atlas,key,expected=receipt,encoder_pin=ep)
    ref.corpus.add(pkt,expected_pin=ref.corpus.pin());ref.typed.admit(src,expected_pin=ref.typed.owner.pin());q=ref.lexical.refresh_context(expected_pin=ref.lexical.pin());ref.lexical.replace_source(new,expected_pin=q,expected_source=old.digest());after=audit(ref.lexical,ref.typed,key,vocab,queries);refpin=generation(ref,ep)
    modes={};blobs=[]
    for mode in (False,True):
        o=KnowledgeGenerationStore(owner,keys,b._projection,c._weights,key,encoder_pin=ep,fast_fork=mode);oldpin=o.pin();assert oldpin==p;t0=time.perf_counter()
        try:o.prepare(prefix+(ObservedMutation('lexical.replace',new,expected_source='bad'),),expected_pin=p)
        except ValueError:pass
        else:raise AssertionError('late staged fault must refuse')
        failure=time.perf_counter()-t0
        with o.current(expected_pin=p) as x:assert x is owner and audit(x.lexical,x.typed,key,vocab,queries)==before
        t0=time.perf_counter();stage=o.prepare(plan,expected_pin=p);elapsed=time.perf_counter()-t0;assert stage.current==refpin and o.pin()==p
        with o.current(expected_pin=p) as x:assert x is owner and audit(x.lexical,x.typed,key,vocab,queries)==before
        q=o.publish(stage,expected_pin=p)
        with o.current(expected_pin=q) as x:
            assert x is not owner and audit(x.lexical,x.typed,key,vocab,queries)==after
            blob,rc=seal_bundle(x.corpus,x.typed,x.lexical,expected_corpus=x.corpus.pin(),expected_typed=x.typed.owner.pin(),expected_lexical=x.lexical.pin(),encoder_pin=ep);blobs.append((blob,rc))
        with o.current(expected_pin=p) as x:assert x is None
        modes['fast' if mode else 'archive']=dict(stage_seconds=elapsed,failed_stage_seconds=failure,reference_exact=True,old_exact=True,stale_refused=True)
    assert blobs[0]==blobs[1] and generation(owner,ep)==p and audit(l,j,key,vocab,queries)==before and input_weights(core)==fixed and int(core.chemistry.tick)==clock
    return dict(seed=seed,queries=len(queries),modes=modes,exact_bundle_bytes=True,old_objects_unchanged=True)

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);panels=[]
    for seed in (370101,370111,370121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data,a.assets);panels.append(x);print(x,flush=True)
        finally:core.close()
        report=dict(scope='actual stock cue coherent cross-owner in-memory fork vs archive reconstruction, exact full bundle bytes and reference, late fault discard, original references unchanged, no durability or native live replacement claim',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
