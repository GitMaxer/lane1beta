"""M360 actual incremental durable typed source segment recovery.
Measure complete archive snapshots vs one base+ordered segment files under
same actual operations. Independent packed receiver exact proof and next
mutation. No WAL durability claim before segment/manifest persistence.
"""
import argparse,json,time,subprocess,sys,tempfile
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_source_acquisition import held_rows
from .benchmark_observed_source_revision import packet
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas
from .typed_source_journal import TypedSourceJournal,_record,_parse
from .typed_journal_segments import seal_segment,write_new_segment,recover_segments
from .benchmark_typed_source_journal import audit
def sender(seed,assets,work):
    path=assets/'oewn'/'english-wordnet-2025-json.zip';ids,g,s=load(path);h=held_rows(path,ids,g);rng=np.random.default_rng(seed+360000);a=RelationAtlas(ids,REL,seed,1024);j=TypedSourceJournal(a,s);known={v.subject:v for v in s};p=j.owner.pin();base_pin=p;anchor=j.write_new(work/'base',expected_pin=p);base_size=(work/'base').stat().st_size
    held=sorted(t for t,x in h.items() if x.edges);add=[str(x) for x in rng.choice(held,size=17,replace=False)];rev=[str(x) for x in rng.choice(sorted(t for t,x in known.items() if x.edges),size=32,replace=False)]
    groups=[];hashes=[]
    for seg in range(8):
        for i in range(2*seg,2*seg+2):
            p=j.admit(h[add[i]],expected_pin=p);src=known[rev[i]];r,t=src.edges[0];p=j.revoke(src.subject,r,t,expected_pin=p,expected_source=src.digest());src=known[rev[16+i]];n=packet(src,set(src.edges)-{src.edges[0]});p=j.replace(n,expected_pin=p,expected_source=src.digest())
        t=time.perf_counter();b,hsh=seal_segment(j,start=6*seg,end=6*(seg+1),expected_pin=p,anchor_archive=anchor);enc=time.perf_counter()-t;t=time.perf_counter();write_new_segment(work/f'seg-{seg}',b,hsh);flush=time.perf_counter()-t;t=time.perf_counter();full=j.seal(expected_pin=p);full_enc=time.perf_counter()-t;groups.append(dict(segment_bytes=len(b),segment_encode_seconds=enc,segment_write_seconds=flush,full_bytes=len(full),full_encode_seconds=full_enc));hashes.append(hsh)
    queries=[[x,['hypernym','hypernym']] for x in add[:8]+rev[:8]]+[[str(x),['hypernym','hypernym','hypernym']] for x in rng.choice(sorted(g),size=16,replace=False)];cur=audit(j,queries);nextsrc=h[add[-1]];q=j.admit(nextsrc,expected_pin=p);future=audit(j,queries)
    (work/'sender.json').write_text(json.dumps(dict(seed=seed,base_pin=base_pin,anchor=anchor,base_bytes=base_size,final_pin=p,segment_hashes=hashes,groups=groups,queries=queries,proof=cur,next_source=_record(nextsrc),next_pin=q,next_proof=future)))
def receiver(seed,assets,work):
    path=assets/'oewn'/'english-wordnet-2025-json.zip';ids,g,s=load(path);del g,s;m=json.loads((work/'sender.json').read_text());a=RelationAtlas(ids,REL,seed,1024,packed=True,packed_popcount=True);b=(work/'base').read_bytes();parts=tuple((work/f'seg-{i}').read_bytes() for i in range(8));hashes=tuple(m['segment_hashes'])
    t=time.perf_counter();j=recover_segments(a,b,parts,base_archive=m['anchor'],base_pin=m['base_pin'],expected_segments=hashes,expected_final=m['final_pin']);restore=time.perf_counter()-t;assert audit(j,m['queries'])==m['proof'];bad=0
    for seg,dig in [(parts[:-1],hashes[:-1]),((parts[1],parts[0])+parts[2:],(hashes[1],hashes[0])+hashes[2:]),((parts[0]+b'x',)+parts[1:],hashes)]:
        try:recover_segments(a,b,seg,base_archive=m['anchor'],base_pin=m['base_pin'],expected_segments=dig,expected_final=m['final_pin'])
        except ValueError:bad+=1
    assert bad==3;q=j.admit(_parse(m['next_source']),expected_pin=m['final_pin']);assert q==m['next_pin'] and audit(j,m['queries'])==m['next_proof']
    out=dict(seed=seed,base_bytes=m['base_bytes'],transactions=48,segments=8,groups=m['groups'],restore_seconds=restore,current_queries_exact=len(m['proof']),next_queries_exact=len(m['next_proof']),refusals=bad);(work/'receiver.json').write_text(json.dumps(out));print(out,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--mode',choices=('sender','receiver'));p.add_argument('--work',type=Path);p.add_argument('--seed',type=int);a=p.parse_args()
    if a.mode:(sender if a.mode=='sender' else receiver)(a.seed,a.assets,a.work)
    else:
        panels=[]
        for seed in (360101,360111,360121):
            with tempfile.TemporaryDirectory(prefix='orange-typed-segments-') as tmp:
                work=Path(tmp)
                for mode in ('sender','receiver'):subprocess.run([sys.executable,'-m',__spec__.name,'--assets',str(a.assets.resolve()),'--mode',mode,'--work',str(work),'--seed',str(seed)],check=True)
                panels.append(json.loads((work/'receiver.json').read_text()))
            a.out.write_text(json.dumps(dict(scope='actual typed source segment history exact independent recovery and next mutation; complete snapshot alternative measured after every six operations',source=OEWN_URL,archive_sha=OEWN_SHA,panels=panels,complete=len(panels)==3),indent=2,sort_keys=True)+'\n')
