"""M377 actual HAPT independent evidence journal cold recovery.
Independent process recreates exact signed observation groups, conflict and
duplicate handling, current HDC proofs, then same next participant packet.
Only source references/claims archived, no raw sensor data or native state.
"""
import argparse,json,sys,subprocess,tempfile,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,PHRASES
from .benchmark_independent_evidence_hapt import packet
from .typed_semantic_microzone import RelationAtlas
from .independent_evidence_owner import EvidencePacket
from .independent_evidence_journal import IndependentEvidenceJournal,_record,_parse
SUBJECTS=[f'action:{a}'for a in PHRASES];TARGETS=[f'channel:{i}'for i in range(6)]
def audit(j):
    o=j.owner;p=o.pin();out={}
    for s in SUBJECTS:
        for t in TARGETS:
            x=o.query(s,'delta_positive',t,expected_pin=p);assert o.verify(x,expected_pin=p);out[s+'|'+t]=sha256(repr(x).encode()).hexdigest()
    return out
def sender(seed,assets,work):
    events,users=load(assets/'hapt'/'hapt.zip');rng=np.random.default_rng(seed);group=list(rng.permutation(users));initial=[packet(events,int(u),a)for u in group[:20]for a in PHRASES];atlas=RelationAtlas(tuple(SUBJECTS+TARGETS),('delta_positive:+','delta_positive:-'),seed,1024);j=IndependentEvidenceJournal(atlas,initial);p=j.owner.pin();src=next(x for x in initial if x.claims);duplicates=[EvidencePacket.observe(f'dup:{i}',src.group,src.subject,src.raw_pin,src.claims) for i in range(10)]
    for x in duplicates:p=j.add(x,expected_pin=p)
    conflict=next(j.owner.query(s,'delta_positive',t,expected_pin=p)for s in SUBJECTS for t in TARGETS if j.owner.query(s,'delta_positive',t,expected_pin=p).status=='conflict');minor=set(conflict.positive_groups if len(conflict.positive_groups)<=len(conflict.negative_groups) else conflict.negative_groups);retire=[x for x in list(j.owner._packets.values())if x.subject==conflict.subject and x.group in minor]
    for x in retire:p=j.withdraw(x.source,expected_pin=p,expected_source=x.digest())
    cur=audit(j);t=time.perf_counter();blob,h=j.seal(expected_pin=p);seal=time.perf_counter()-t;(work/'evidence.bin').write_bytes(blob)
    nextsrc=packet(events,int(group[20]),next(iter(PHRASES)));q=j.add(nextsrc,expected_pin=p);future=audit(j)
    (work/'sender.json').write_text(json.dumps(dict(seed=seed,pin=p,hash=h,proof=cur,next_source=_record(nextsrc),next_pin=q,next_proof=future,retired=_record(retire[0]),seal_seconds=seal,archive_bytes=len(blob),withdrawals=len(retire))))
def receiver(seed,assets,work):
    m=json.loads((work/'sender.json').read_text());a=RelationAtlas(tuple(SUBJECTS+TARGETS),('delta_positive:+','delta_positive:-'),seed,1024,packed=True,packed_popcount=True);b=(work/'evidence.bin').read_bytes();t=time.perf_counter();j=IndependentEvidenceJournal.restore(a,b,expected_archive=m['hash'],expected_pin=m['pin']);restore=time.perf_counter()-t;assert audit(j)==m['proof'];refused=0
    try:j.add(_parse(m['retired']),expected_pin=m['pin'])
    except ValueError:refused+=1
    try:IndependentEvidenceJournal.restore(a,b,expected_archive=m['hash'],expected_pin=m['next_pin'])
    except ValueError:refused+=1
    try:IndependentEvidenceJournal.restore(a,b+b'x',expected_archive=m['hash'],expected_pin=m['pin'])
    except ValueError:refused+=1
    q=j.add(_parse(m['next_source']),expected_pin=m['pin']);assert q==m['next_pin'] and audit(j)==m['next_proof'] and refused==3
    x=dict(seed=seed,archive_bytes=m['archive_bytes'],seal_seconds=m['seal_seconds'],restore_seconds=restore,current_exact=36,next_exact=36,refusals=refused,withdrawals=m['withdrawals']);(work/'receiver.json').write_text(json.dumps(x));print(x,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--mode',choices=('sender','receiver'));p.add_argument('--work',type=Path);p.add_argument('--seed',type=int);a=p.parse_args()
    if a.mode:(sender if a.mode=='sender' else receiver)(a.seed,a.assets,a.work)
    else:
        panels=[]
        for seed in (377101,377111,377121):
            with tempfile.TemporaryDirectory(prefix='orange-evidence-journal-') as tmp:
                work=Path(tmp)
                for mode in ('sender','receiver'):subprocess.run([sys.executable,'-m',__spec__.name,'--assets',str(a.assets.resolve()),'--mode',mode,'--work',str(work),'--seed',str(seed)],check=True)
                panels.append(json.loads((work/'receiver.json').read_text()))
            a.out.write_text(json.dumps(dict(scope='actual independent participant signed evidence journal cold recovery and next observation proof exact, no raw sensor archive',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels,complete=len(panels)==3),indent=2,sort_keys=True)+'\n')
