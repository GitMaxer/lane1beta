"""M367 actual independent-process durable manifest failure/recovery.
Three segments of four real observed source updates; commit marker last,
injected pre-link crash, missing file, forged final header, orphan future
segment. Trusted manifest hash and expected generation required.
"""
import argparse,json,time,subprocess,sys,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_source_acquisition import held_rows
from .benchmark_observed_source_revision import packet
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas
from .typed_source_journal import TypedSourceJournal,_record,_parse
from .typed_journal_segments import seal_segment,write_new_segment
from .typed_segment_manifest import manifest_bytes,publish_manifest,recover_manifest
from .benchmark_typed_source_journal import audit
def sender(seed,assets,work):
    path=assets/'oewn'/'english-wordnet-2025-json.zip';ids,g,s=load(path);h=held_rows(path,ids,g);rng=np.random.default_rng(seed+367000);a=RelationAtlas(ids,REL,seed,1024);j=TypedSourceJournal(a,s);known={v.subject:v for v in s};p=j.owner.pin();bp=p;anchor=j.write_new(work/'base',expected_pin=p);m,h0=manifest_bytes(sequence=0,base_archive=anchor,base_pin=bp,segment_hashes=(),final_pin=bp);publish_manifest(work,m,expected_hash=h0)
    add=[str(x) for x in rng.choice(sorted(t for t,x in h.items() if x.edges),size=7,replace=False)];rev=[str(x) for x in rng.choice(sorted(t for t,x in known.items() if x.edges),size=6,replace=False)];queries=[[x,['hypernym','hypernym']] for x in add[:6]+rev]+[[str(x),['hypernym','hypernym','hypernym']] for x in rng.choice(sorted(g),size=20,replace=False)];prev_proof=audit(j,queries);parent=h0;prev_pin=bp;hashes=[];manifests=[dict(seq=0,hash=h0,pin=bp,proof=prev_proof)];stats=[]
    for seg in range(3):
        for i in range(2*seg,2*seg+2):
            p=j.admit(h[add[i]],expected_pin=p);src=known[rev[i]]
            if i%2==0:r,t=src.edges[0];p=j.revoke(src.subject,r,t,expected_pin=p,expected_source=src.digest())
            else:new=packet(src,set(src.edges)-{src.edges[0]});p=j.replace(new,expected_pin=p,expected_source=src.digest())
        b,hsh=seal_segment(j,start=4*seg,end=4*(seg+1),expected_pin=p,anchor_archive=anchor);hashes.append(hsh);m,mh=manifest_bytes(sequence=seg+1,base_archive=anchor,base_pin=bp,segment_hashes=tuple(hashes),final_pin=p,parent=parent);path=work/f'seg-{seg:08d}'
        if seg==0:
            write_new_segment(path,b,hsh)
            with patch('experiments.knowledge_core_unification.orange_morphogenesis.typed_journal_segments.os.link',side_effect=OSError('injected before manifest link')):
                try:publish_manifest(work,m,expected_hash=mh)
                except OSError:pass
                else:raise AssertionError('commit fault must refuse')
        elif seg==1:
            try:publish_manifest(work,m,expected_hash=mh)
            except FileNotFoundError:pass
            else:raise AssertionError('missing segment must refuse')
            write_new_segment(path,b,hsh)
        else:
            write_new_segment(path,b,hsh);bad,bh=manifest_bytes(sequence=seg+1,base_archive=anchor,base_pin=bp,segment_hashes=tuple(hashes),final_pin='0'*64,parent=parent)
            try:publish_manifest(work,bad,expected_hash=bh)
            except ValueError:pass
            else:raise AssertionError('wrong final header must refuse')
        assert not (work/f'manifest-{seg+1:08d}').exists()
        # Prior commit remains exact even if later segment already exists.
        previous=recover_manifest(a,work,seg,expected_hash=parent,expected_final=prev_pin);assert audit(previous,queries)==prev_proof
        t=time.perf_counter();publish_manifest(work,m,expected_hash=mh);dt=time.perf_counter()-t;proof=audit(j,queries);manifests.append(dict(seq=seg+1,hash=mh,pin=p,proof=proof));prev_proof=proof;prev_pin=p;parent=mh;stats.append(dict(segment_bytes=len(b),manifest_bytes=len(m),commit_seconds=dt,failed_stage_prior_exact=True))
    # Orphan later segment is deliberately present without commit marker.
    q=j.admit(h[add[-1]],expected_pin=p);b,hsh=seal_segment(j,start=12,end=13,expected_pin=q,anchor_archive=anchor);write_new_segment(work/'seg-00000003',b,hsh);assert not (work/'manifest-00000004').exists()
    (work/'sender.json').write_text(json.dumps(dict(seed=seed,manifests=manifests,queries=queries,stats=stats,next_source=_record(h[add[-1]]),next_pin=q,next_proof=audit(j,queries))))
def receiver(seed,assets,work):
    path=assets/'oewn'/'english-wordnet-2025-json.zip';ids,g,s=load(path);del g,s;m=json.loads((work/'sender.json').read_text());a=RelationAtlas(ids,REL,seed,1024,packed=True,packed_popcount=True);exact=0;times=[]
    for record in m['manifests']:
        t=time.perf_counter();j=recover_manifest(a,work,record['seq'],expected_hash=record['hash'],expected_final=record['pin']);times.append(time.perf_counter()-t);assert audit(j,m['queries'])==record['proof'];exact+=len(record['proof'])
    assert j.owner.pin()==m['manifests'][-1]['pin'];p=j.admit(_parse(m['next_source']),expected_pin=j.owner.pin());assert p==m['next_pin'] and audit(j,m['queries'])==m['next_proof']
    out=dict(seed=seed,transactions=12,committed_manifests=4,failed_stage_prior_exact=3,orphan_ignored=True,all_manifest_queries_exact=exact,next_queries_exact=len(m['next_proof']),restore_seconds=times,stats=m['stats']);(work/'receiver.json').write_text(json.dumps(out));print(out,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--mode',choices=('sender','receiver'));p.add_argument('--work',type=Path);p.add_argument('--seed',type=int);a=p.parse_args()
    if a.mode:(sender if a.mode=='sender' else receiver)(a.seed,a.assets,a.work)
    else:
        panels=[]
        for seed in (367101,367111,367121):
            with tempfile.TemporaryDirectory(prefix='orange-durable-manifest-') as tmp:
                work=Path(tmp)
                for mode in ('sender','receiver'):subprocess.run([sys.executable,'-m',__spec__.name,'--assets',str(a.assets.resolve()),'--mode',mode,'--work',str(work),'--seed',str(seed)],check=True)
                panels.append(json.loads((work/'receiver.json').read_text()))
            a.out.write_text(json.dumps(dict(scope='actual independent process durable source segment commit markers, previous recovery on injected failures, orphan ignored, exact committed and next proofs',source=OEWN_URL,archive_sha=OEWN_SHA,panels=panels,complete=len(panels)==3),indent=2,sort_keys=True)+'\n')
