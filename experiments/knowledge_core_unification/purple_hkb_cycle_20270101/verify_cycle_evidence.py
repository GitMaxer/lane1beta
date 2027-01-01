"""Reproduce the published transparent evidence without private organism states.
Use from an ordinary checkout of the research branch; no network or writes.
"""
from pathlib import Path
from hashlib import sha256
import json
from ..purple_json_rows_jan01.transport import verify as restore_rows
from ..purple_native_hkb_p390.split_evidence import restore as restore_native
from ..purple_native_hkb_p390.physical_ledger import ledger

def run(root):
    geometry=[]
    for p in sorted(root.rglob('manifest.json')):
        m=json.loads(p.read_bytes())
        if m.get('format')!='canonical-json-row-groups-v1':continue
        raw=restore_rows(p)
        geometry.append(dict(path=str(p.relative_to(root)),raw_bytes=len(raw),sha256=sha256(raw).hexdigest()))
    ev=root/'purple_native_hkb_p390'/'evidence';native=[]
    for p in sorted((ev/'split').glob('*/manifest.json')):
        m=json.loads(p.read_bytes());raw=restore_native(p)
        existing=ev/m['source_name']
        if existing.is_file()and existing.read_bytes()!=raw:raise ValueError('raw native source does not match transparent reconstruction')
        native.append(dict(name=m['source_name'],raw_bytes=len(raw),sha256=sha256(raw).hexdigest(),parts=sum(len(n['parts'])for n in m['nodes'].values())))
    l=ledger(ev)
    if len(geometry)!=57 or sum(x['raw_bytes']for x in geometry)!=232213720:raise ValueError('geometric receipt inventory mismatch')
    if len(native)!=23 or sum(x['parts']for x in native)!=105:raise ValueError('native receipt inventory mismatch')
    if l['total_physical_ticks']!=78589 or len(l['components'])!=75:raise ValueError('nonoverlap native physical ledger mismatch')
    return dict(geometry_count=len(geometry),geometry_raw_bytes=sum(x['raw_bytes']for x in geometry),native_count=len(native),native_parts=sum(x['parts']for x in native),physical_ticks=l['total_physical_ticks'],physical_components=len(l['components']),geometry=geometry,native=native)
if __name__=='__main__':
    print(json.dumps(run(Path(__file__).resolve().parent.parent),indent=2,sort_keys=True))
