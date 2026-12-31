"""M357 independent-process exact actual OEWN source journal recovery.
Sender dense atlas, receiver exact packed-popcount atlas. Only sealed
source archive restores current M; native state never written or read.
"""
import argparse,json,time,subprocess,sys,tempfile
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_source_acquisition import held_rows
from .benchmark_observed_source_revision import packet
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_source_journal import TypedSourceJournal,_record,_parse
from .hierarchical_source_field import HierarchicalSourceField
def audit(j,queries):
    o=j.owner;p=o.pin();f=HierarchicalSourceField(o,one_hop_limit=256,incremental_degree=True);proof=[]
    for s,roles in queries:
        x=o.query(s,tuple(roles),expected_pin=p);assert o.verify(x,expected_pin=p);h=f.read(s,expected_pin=p,width=1024,mode='specific')
        if h is not None:assert f.verify(h,expected_pin=p)
        proof.append([sha256(repr(x).encode()).hexdigest(),None if h is None else h.field_pin,None if h is None else sha256(repr(h.evidence).encode()).hexdigest()])
    return proof
def sender(seed,assets,work):
    path=assets/'oewn'/'english-wordnet-2025-json.zip';ids,g,s=load(path);h=held_rows(path,ids,g);rng=np.random.default_rng(seed+357000);a=RelationAtlas(ids,REL,seed,1024);j=TypedSourceJournal(a,s);known={v.subject:v for v in s};p=j.owner.pin()
    held=sorted(t for t,x in h.items() if x.edges);add=[str(x) for x in rng.choice(held,size=5,replace=False)];rev=[str(x) for x in rng.choice(sorted(t for t,x in known.items() if x.edges),size=8,replace=False)]
    for x in add[:4]:p=j.admit(h[x],expected_pin=p)
    for x in rev[:4]:
        src=known[x];r,t=src.edges[0];p=j.revoke(x,r,t,expected_pin=p,expected_source=src.digest())
    old_revisions=[]
    for x in rev[4:]:
        src=known[x];n=packet(src,set(src.edges)-{src.edges[0]});p=j.replace(n,expected_pin=p,expected_source=src.digest());old_revisions.append((_record(src),n.digest()))
    queries=[[x,['hypernym','hypernym']] for x in add[:4]+rev]+[[str(x),['hypernym','hypernym','hypernym']] for x in rng.choice(sorted(g),size=20,replace=False)]
    current=audit(j,queries);t=time.perf_counter();archive=j.write_new(work/'source.journal',expected_pin=p);seal=time.perf_counter()-t;size=(work/'source.journal').stat().st_size
    # Future exact update, not in sealed previous generation.
    nextsrc=h[add[-1]];q=j.admit(nextsrc,expected_pin=p);future=audit(j,queries);meta=dict(seed=seed,archive_hash=archive,pin=p,queries=queries,proof=current,next_source=_record(nextsrc),next_pin=q,next_proof=future,old_revisions=old_revisions,source_rows=len(s),archive_bytes=size,seal_seconds=seal)
    (work/'sender.json').write_text(json.dumps(meta))
def receiver(seed,assets,work):
    path=assets/'oewn'/'english-wordnet-2025-json.zip';ids,g,s=load(path);del g,s
    m=json.loads((work/'sender.json').read_text());a=RelationAtlas(ids,REL,seed,1024,packed=True,packed_popcount=True);blob=(work/'source.journal').read_bytes();t=time.perf_counter();j=TypedSourceJournal.restore(a,blob,expected_pin=m['pin'],expected_archive=m['archive_hash']);restore=time.perf_counter()-t;proof=audit(j,m['queries']);assert proof==m['proof'];rejected=0
    for bad,pin,h in [(blob[:-1]+bytes([blob[-1]^1]),m['pin'],m['archive_hash']),(blob,m['next_pin'],m['archive_hash']),(blob,m['pin'],'0'*64)]:
        try:TypedSourceJournal.restore(a,bad,expected_pin=pin,expected_archive=h)
        except ValueError:rejected+=1
    for record,expected in m['old_revisions']:
        try:j.replace(_parse(record),expected_pin=m['pin'],expected_source=expected)
        except ValueError:rejected+=1
    q=j.admit(_parse(m['next_source']),expected_pin=m['pin']);assert q==m['next_pin'] and audit(j,m['queries'])==m['next_proof'];assert rejected==7
    out=dict(seed=seed,source_rows=m['source_rows'],transactions=12,archive_bytes=m['archive_bytes'],seal_seconds=m['seal_seconds'],restore_seconds=restore,current_queries_exact=len(proof),next_queries_exact=len(m['next_proof']),refusals=rejected,packed_receiver=True)
    (work/'receiver.json').write_text(json.dumps(out));print(out,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--mode',choices=('sender','receiver'));p.add_argument('--work',type=Path);p.add_argument('--seed',type=int);a=p.parse_args()
    if a.mode:
        (sender if a.mode=='sender' else receiver)(a.seed,a.assets,a.work)
    else:
        panels=[]
        for seed in (357101,357111,357121):
            with tempfile.TemporaryDirectory(prefix='orange-typed-journal-') as tmp:
                work=Path(tmp)
                for mode in ('sender','receiver'):subprocess.run([sys.executable,'-m',__spec__.name,'--assets',str(a.assets.resolve()),'--mode',mode,'--work',str(work),'--seed',str(seed)],check=True)
                panels.append(json.loads((work/'receiver.json').read_text()))
        a.out.write_text(json.dumps(dict(scope='actual typed source journal independent-process restore exact across dense/packed atlas and next mutation, no native state',source=OEWN_URL,archive_sha=OEWN_SHA,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
