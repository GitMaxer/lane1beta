"""M168 independent-process strict source archive recovery after real swap.
Archive private token coordinates only; source pins and independently
supplied fixed native cue/projection geometry. Exact numerical state,
current receipt, tombstones and next mutation. No raw archive committed.
"""
import argparse,json,subprocess,sys,tempfile,gc
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from .benchmark_compositional_context_authority import prepare_corpus
from .benchmark_corpus_hdc_geometry import source,codes,WIKI_SHA,WIKI_URL
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
from .corpus_source_archive import export_source_archive,restore_source_archive
from .corpus_context_bank import _digest_array
MODULE='experiments.knowledge_core_unification.orange_morphogenesis.benchmark_corpus_source_archive'
def geometry(assets):
    _,_,vocab,ix,_,_=source(assets);n=Native(assets,148101);keys=np.asarray([feature(n.views(tuple(n.ids(w))),'position_map') for w in vocab],dtype=np.float64);proj=codes(len(vocab),256,147256)
    assert n.pins()==n.initial;return keys,proj
def query_digest(bank,keys):
    rng=np.random.default_rng(168101);p=bank.pin();result=[];valid=0
    for i in rng.choice(len(keys),1024,replace=False):
        r=bank.admit_prepared(keys[i],expected_pin=p)
        if r is None:result.append((int(i),None));continue
        f=bank.resolve_prefix_prepared(r,keys[i],bank.projection_width(),expected_pin=p);assert f is not None
        result.append((int(i),r,_digest_array(f)));valid+=1
    return dict(valid=valid,queries=len(result),sha=sha256(repr(result).encode()).hexdigest())
def child(assets,archive,sha,pin,after_source):
    t=perf_counter();keys,proj=geometry(assets);gt=perf_counter()-t;t=perf_counter();b=restore_source_archive(archive.read_bytes(),keys,proj,expected_archive=sha,expected_owner=pin);rt=perf_counter()-t
    old=dict(state=b.diagnostic_state(),pin=b.pin(),queries=query_digest(b,b._keys))
    p=b.revoke(after_source,expected_pin=b.pin());new=dict(state=b.diagnostic_state(),pin=p,queries=query_digest(b,b._keys))
    return dict(geometry_seconds=gt,restore_seconds=rt,before=old,after=new)
def run(assets):
    bank,comp,old,new,_,_=prepare_corpus(assets);bank.replace(old.source,new,expected_pin=bank.pin(),expected_old=old.pin);p=bank.pin();keys,proj=bank._keys,bank._projection
    t=perf_counter();blob,sha=export_source_archive(bank,expected_pin=p);dt=perf_counter()-t
    assert export_source_archive(bank,expected_pin=p)==(blob,sha)
    before=dict(state=bank.diagnostic_state(),pin=p,queries=query_digest(bank,keys))
    bad=0
    for b,h,owner,k,pp in [(blob+b'x',sha,p,keys,proj),(blob,sha,'0'*64,keys,proj),(blob[:-2],sha256(blob[:-2]).hexdigest(),p,keys,proj)]:
        try:restore_source_archive(b,k,pp,expected_archive=h,expected_owner=owner)
        except ValueError:bad+=1
        else:raise AssertionError('foreign or damaged archive accepted')
    after_source=sorted(bank._support)[0];t=perf_counter();p2=bank.revoke(after_source,expected_pin=p);revoke_seconds=perf_counter()-t;after=dict(state=bank.diagnostic_state(),pin=p2,queries=query_digest(bank,keys));arrays=bank.logical_arrays();del bank,comp,keys,proj;gc.collect()
    with tempfile.TemporaryDirectory(prefix='orange-src-archive-') as folder:
        src=Path(folder)/'observed.archive';out=Path(folder)/'restore.json';src.write_bytes(blob)
        t=perf_counter();subprocess.run([sys.executable,'-m',MODULE,'--assets',str(assets),'--restore-only',str(src),'--archive-sha',sha,'--owner-pin',p,'--after-source',after_source,'--out',str(out)],check=True);wall=perf_counter()-t
        z=json.loads(out.read_text());reference={'before':json.loads(json.dumps(before)),'after':json.loads(json.dumps(after))};assert all(z[k]==reference[k] for k in reference), {k:[f for f in reference[k] if z[k][f]!=reference[k][f]] for k in reference}
    return dict(scope='private source-coordinate archive, fresh process restore with separately pinned native geometry, exact lifecycle and subsequent mutation',source=WIKI_URL,wiki_sha=WIKI_SHA,assets=ASSETS,archive_bytes=len(blob),archive_sha=sha,owner_pin=p,logical_arrays=arrays,export_seconds=dt,child_restore_seconds=z['restore_seconds'],child_geometry_seconds=z['geometry_seconds'],child_wall_seconds=wall,valid_before=before['queries']['valid'],valid_after=after['queries']['valid'],query_exact=2048,complete_state_before_after_exact=True,malformed_refused=bad,next_revoke_seconds=revoke_seconds,raw_archive_deleted=True,complete=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--restore-only',type=Path);p.add_argument('--archive-sha');p.add_argument('--owner-pin');p.add_argument('--after-source');a=p.parse_args()
    z=child(a.assets,a.restore_only,a.archive_sha,a.owner_pin,a.after_source) if a.restore_only else run(a.assets)
    a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print({k:v for k,v in z.items() if k not in ('before','after')},flush=True)
