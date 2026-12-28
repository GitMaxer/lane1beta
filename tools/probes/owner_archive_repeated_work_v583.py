#!/usr/bin/env python3
"""Count repeated logical payload/ancestor visits in actual authenticated frame metadata."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research.owner_archive.prepared_owner_archive import PreparedOwnerArchive
from tools.probes.deep_research.owner_archive.durable_owner_history import sha,take_file


def run(work,expected,out):
    blob=(work/'manifest.json').read_bytes();assert sha(blob)==expected;manifest=json.loads(blob);rep=[]
    for r in manifest['records']:
        for mode,fmt in r['formats'].items():
            p=PreparedOwnerArchive(take_file(work/fmt['file']),r['scope'],fmt['sha256']);total=dup=cnt=0
            for frame in p.tensor.frames:
                seen=set()
                for entry in frame['local_keys']:
                    key=entry if type(entry) is str else entry[0]
                    while True:
                        rec=p.tensor.records[key][0];n=rec['raw_bytes'];total+=n;cnt+=1
                        if key in seen:dup+=n
                        seen.add(key)
                        if rec['codec']!='xor_ref':break
                        key=rec['ref']
            rep.append(dict(source=r['index'],mode=mode,logical_work_bytes=total,repeated_payload_work_bytes=dup,payload_visits=cnt))
    out.write_text(json.dumps(rep,indent=2)+'\n')

if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--work',type=Path,required=True);q.add_argument('--expected',required=True);q.add_argument('--out',type=Path,required=True);a=q.parse_args();run(a.work,a.expected,a.out)
