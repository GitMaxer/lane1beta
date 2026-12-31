"""M358 coherent corpus/typed/lexical M independent-process recovery.
Actual WikiText/OEWN observed packets, stock Flat ordinary 64D receiver
recomputed from separately pinned input geometry, no candidate/native state
in archive, exact current and future mutation proof digests.
"""
import argparse,json,random,time,subprocess,sys,tempfile
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .benchmark_corpus_hdc_geometry import source,WIKI_SHA,WIKI_URL
from .benchmark_oewn_source_acquisition import held_rows
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_observed_source_revision import packet
from .typed_semantic_microzone import RelationAtlas
from .typed_source_journal import TypedSourceJournal,_record,_parse
from .corpus_context_bank import Packet
from .lexical_sense_authority import LexicalSenseAuthority,SenseRecord,SensePin
from .lexical_source_archive import _record as sense_record,_parse as sense_parse
from .lexical_path_authority import LexicalPathAuthority
from .lexical_hierarchy_field import LexicalHierarchyField
from .lexical_path_field import LexicalPathField
from .knowledge_bundle import seal_bundle,restore_bundle,write_new_bundle,BundleReceipt
def core_for(seed,assets):
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1)
    return Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
def encoder_id(core):return sha256(repr(input_weights(core)).encode()).hexdigest()
def audit(a,typed,key,vocab,queries):
    owner=LexicalPathAuthority(a,typed.owner);f=LexicalHierarchyField(owner,incremental_degree=True);g=LexicalPathField(owner);l=a.pin();p=typed.owner.pin();out=[]
    for i,ctx in queries:
        c=key(vocab[i]);context=tuple(key(vocab[j]) for j in ctx);x=a.query(c,context,expected_pin=l);y=owner.query(c,context,('hypernym','hypernym'),expected_lexical=l,expected_paths=p);z=g.read(c,context,('hypernym','hypernym'),expected_lexical=l,expected_paths=p);h=f.read(c,context,expected_lexical=l,expected_paths=p,width=1024,mode='specific')
        if h is not None:assert f.verify(h,c,context,expected_lexical=l,expected_paths=p)
        if z is not None:assert g.verify(z,c,context,expected_lexical=l,expected_paths=p)
        out.append([sha256(repr(x).encode()).hexdigest(),sha256(repr(y).encode()).hexdigest(),None if z is None else z.field_pin,None if h is None else h.field_pin,None if h is None else sha256(repr(tuple(q.evidence for q in h.hierarchy)).encode()).hexdigest()])
    return out
def sender(seed,assets,work):
    data=source_data(assets);vocab,fit,support,weights,ids,graph,sources,records,membership=data;core=core_for(seed,assets)
    try:
        full,key,keys,fixed=prepare(core,seed,data,transactional_index=True,advanced_paths=True);a=full.lexical;atlas=full.paths.atlas;corpus=a.base;composer=a.composer;ep=encoder_id(core);clock=int(core.chemistry.tick);rng=np.random.default_rng(seed+358000)
        # Controlled lexical observation subsets from actual independent records.
        cand=[r for r in records if len(r.members)>=2];chosen=[];used=set()
        for ix in rng.permutation(len(cand)):
            r=cand[ix]
            if used.intersection(r.members):continue
            if all(a.base.admit_prepared(key(vocab[i]),expected_pin=a.base.pin()) is None for i in r.members):continue
            chosen.append(r);used.update(r.members)
            if len(chosen)==3:break
        assert len(chosen)==3;r0,r1,r2=chosen;lex=LexicalSenseAuthority(corpus,composer,atlas,[r for r in records if r.synset!=r0.synset],key,merkle_pin=True);l=lex.pin()
        partial=SenseRecord.observe(r0.synset,sha256(repr(('controlled-source-subset-v1',r0.raw_pin,r0.members[:1])).encode()).hexdigest(),r0.members[:1],r0.gloss_words)
        l=lex.admit_source(partial,expected_pin=l);l=lex.replace_source(r0,expected_pin=l,expected_source=partial.digest());l=lex.revoke(r1.synset,expected_pin=l,expected_source=r1.digest())
        # Actual corpus support source withdrawal and held actual article addition.
        docs,encoded,v,ix,counts,sl=source(assets);assert tuple(v)==tuple(vocab);existing=set(corpus._fit)|set(corpus._support);available=[i for i in range(len(docs)) if f'{WIKI_SHA}:article:{i}' not in existing];assert len(available)>=2
        add0,add1=[int(x) for x in rng.choice(available,size=2,replace=False)];p0=Packet.observe(f'{WIKI_SHA}:article:{add0}',encoded[add0]);p1=Packet.observe(f'{WIKI_SHA}:article:{add1}',encoded[add1]);old=sorted(corpus._support)[0];corpus.revoke(old,expected_pin=corpus.pin());corpus.add(p0,expected_pin=corpus.pin());l=lex.refresh_context(expected_pin=l)
        # Actual typed source journal, fixed atlas including lexical IDs.
        h=held_rows(assets/'oewn'/'english-wordnet-2025-json.zip',ids,graph);held=sorted(x for x,s in h.items() if s.edges);addids=[str(x) for x in rng.choice(held,size=2,replace=False)];j=TypedSourceJournal(atlas,sources);p=j.owner.pin();p=j.admit(h[addids[0]],expected_pin=p);known={s.subject:s for s in sources};rv=[str(x) for x in rng.choice(sorted(s for s,x in known.items() if x.edges),size=2,replace=False)];r,t=known[rv[0]].edges[0];p=j.revoke(rv[0],r,t,expected_pin=p,expected_source=known[rv[0]].digest());src=known[rv[1]];new=packet(src,set(src.edges)-{src.edges[0]});p=j.replace(new,expected_pin=p,expected_source=src.digest())
        # Prospective mixture fixed before measurements. Actual affected rows
        # and randomly sampled independent lexical members.
        pool=sorted(i for i,s in membership.items() if 1<=len(s)<=5);rows=list(dict.fromkeys(list(r0.members)+list(r1.members)+list(r2.members)+[int(x) for x in rng.choice(pool,size=32,replace=False)]))[:32];queries=[[i,[] if k%2==0 else [int(x) for x in rng.choice(pool,size=2,replace=False)]] for k,i in enumerate(rows)]
        current=audit(lex,j,key,vocab,queries);start=time.perf_counter();blob,receipt=seal_bundle(corpus,j,lex,expected_corpus=corpus.pin(),expected_typed=p,expected_lexical=l,encoder_pin=ep);seal=time.perf_counter()-start;write_new_bundle(work/'M.bundle',blob,receipt)
        # Externally pinned geometry (not knowledge bundle / native checkpoint).
        np.save(work/'projection.npy',corpus._projection,allow_pickle=False);np.save(work/'weights.npy',composer._weights,allow_pickle=False)
        geometry=dict(vocab=list(vocab),atlas_ids=list(atlas.ids),roles=list(atlas._roles),width=atlas.width);(work/'geometry.json').write_text(json.dumps(geometry,ensure_ascii=False))
        # Future three-owner update used to compare deterministic continuation.
        nextsrc=h[addids[1]];nextlex=SenseRecord.observe(r2.synset,sha256(repr(('controlled-next-subset-v1',r2.raw_pin,r2.members[:1])).encode()).hexdigest(),r2.members[:1],r2.gloss_words)
        corpus.add(p1,expected_pin=corpus.pin());l=lex.refresh_context(expected_pin=l);l=lex.replace_source(nextlex,expected_pin=l,expected_source=r2.digest());p=j.admit(nextsrc,expected_pin=p);future=audit(lex,j,key,vocab,queries)
        meta=dict(seed=seed,receipt=asdict(receipt),queries=queries,proof=current,next_proof=future,next_corpus=dict(source=p1.source,rows=p1.rows),next_typed=_record(nextsrc),next_lexical=sense_record(nextlex),expected_lexical_old=r2.digest(),old_partial=sense_record(partial),old_partial_current=r0.digest(),future_pins=[corpus.pin(),p,asdict(l)],bundle_bytes=len(blob),seal_seconds=seal,native_clock=clock)
        (work/'sender.json').write_text(json.dumps(meta,ensure_ascii=False));assert input_weights(core)==fixed and int(core.chemistry.tick)==clock
    finally:core.close()
def receiver(seed,assets,work):
    m=json.loads((work/'sender.json').read_text());g=json.loads((work/'geometry.json').read_text());r=m['receipt'];r['lexical_pin']=SensePin(**r['lexical_pin']);receipt=BundleReceipt(**r);core=core_for(seed,assets)
    try:
        assert encoder_id(core)==receipt.encoder_pin;clock=int(core.chemistry.tick);fixed=input_weights(core);vocab=g['vocab']
        from ziwago.organism.trainer_handoff import data_sha256
        snap=core.export_runtime_state();root=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
        def key(w):return core.compute_stimulus_vec64(core.encode_text(w)).detach().float().cpu().contiguous().numpy().reshape(-1).copy()
        t=time.perf_counter();keys=np.asarray([key(w) for w in vocab],dtype=np.float64);core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==root;cue_seconds=time.perf_counter()-t
        atlas=RelationAtlas(tuple(g['atlas_ids']),tuple(g['roles']),seed,g['width'],packed=True,packed_popcount=True);projection=np.load(work/'projection.npy',allow_pickle=False);weights=np.load(work/'weights.npy',allow_pickle=False);blob=(work/'M.bundle').read_bytes();t=time.perf_counter();o=restore_bundle(blob,keys,projection,weights,atlas,key,expected=receipt,encoder_pin=receipt.encoder_pin);restore=time.perf_counter()-t
        proof=audit(o.lexical,o.typed,key,vocab,m['queries']);assert proof==m['proof'];rejected=0
        for bad,ep in [(blob+b'x',receipt.encoder_pin),(blob,'0'*64)]:
            try:restore_bundle(bad,keys,projection,weights,atlas,key,expected=receipt,encoder_pin=ep)
            except ValueError:rejected+=1
        try:o.lexical.replace_source(sense_parse(m['old_partial']),expected_pin=o.lexical.pin(),expected_source=m['old_partial_current'])
        except ValueError:rejected+=1
        q=o.lexical.pin();p=o.typed.owner.pin();npkt=m['next_corpus'];o.corpus.add(Packet.observe(npkt['source'],npkt['rows']),expected_pin=o.corpus.pin());q=o.lexical.refresh_context(expected_pin=q);q=o.lexical.replace_source(sense_parse(m['next_lexical']),expected_pin=q,expected_source=m['expected_lexical_old']);p=o.typed.admit(_parse(m['next_typed']),expected_pin=p)
        assert [o.corpus.pin(),p,asdict(q)]==m['future_pins'] and audit(o.lexical,o.typed,key,vocab,m['queries'])==m['next_proof'];assert rejected==3 and int(core.chemistry.tick)==clock and input_weights(core)==fixed
        out=dict(seed=seed,queries_exact=len(proof),next_queries_exact=len(m['next_proof']),bundle_bytes=m['bundle_bytes'],seal_seconds=m['seal_seconds'],restore_seconds=restore,native_cue_rebuild_seconds=cue_seconds,refusals=rejected,receiver_packed=True,unpinned_native_state=False)
        (work/'receiver.json').write_text(json.dumps(out));print(out,flush=True)
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--mode',choices=('sender','receiver'));p.add_argument('--work',type=Path);p.add_argument('--seed',type=int);a=p.parse_args()
    if a.mode:(sender if a.mode=='sender' else receiver)(a.seed,a.assets,a.work)
    else:
        panels=[]
        for seed in (358101,358111,358121):
            with tempfile.TemporaryDirectory(prefix='orange-coherent-M-') as tmp:
                work=Path(tmp)
                for mode in ('sender','receiver'):subprocess.run([sys.executable,'-m',__spec__.name,'--assets',str(a.assets.resolve()),'--mode',mode,'--work',str(work),'--seed',str(seed)],check=True)
                panels.append(json.loads((work/'receiver.json').read_text()))
            a.out.write_text(json.dumps(dict(scope='actual independent process coherent corpus+typed+lexical recovery under separately pinned ordinary native64 cues, exact current and future proof, no native state archive',source=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,panels=panels,complete=len(panels)==3),indent=2,sort_keys=True)+'\n')
