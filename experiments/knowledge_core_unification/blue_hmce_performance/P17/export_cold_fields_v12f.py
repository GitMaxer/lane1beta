"""Prospective export-only helper: durable typed field tree, NEVER a native owner.
Invoke while existing checked cold_fields data-only tree is already in scope.
Does not alter cache/state, timestamps, admission policy, credit or owner execution.
"""
import gzip,hashlib,json
from pathlib import Path
def hex64(s):return type(s)is str and len(s)==64 and all(c in '0123456789abcdef'for c in s)
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def durable_export(out:Path,cold_fields:dict,historical_stamp:dict,cold_stamp:dict,field_diff:dict):
    """Write exactly native canonical typed tree, bounded incremental UTF8/gzip."""
    require(type(cold_fields)is dict and type(cold_fields['n'])is int and cold_fields['n']==len(cold_fields['fields']) and hex64(cold_fields['field_merkle']) and cold_fields['fields']['[]']['sha']==cold_fields['field_merkle'],'complete existing typed fields')
    require(cold_fields['raw_owner']==cold_stamp['owner'] and hex64(cold_stamp['owner']) and cold_stamp['owner']!=historical_stamp['owner'] and all(cold_stamp[k]==historical_stamp[k] for k in ('W','tick','updates')),'actual exact existing cold owner W/tick/update')
    rows=field_diff['non_timestamp_differences']
    require(rows and not field_diff['reviewed_timestamp_differences'] and all(r['path'][:2]==['core','_apical_episode_cache']for r in rows),'actual cold diff limited to exact cache subtree, no timestamp waiver')
    p=out/'explicit_cold.fields.json.gz'
    h=hashlib.sha256();n=0;encoder=json.JSONEncoder(ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
    # iterencode() avoids creating a second giant canonical bytes object during actual owner slot.
    # Gzip is deterministic, exclusive creation; a write exception is not normalized into success.
    with p.open('xb') as f:
        with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0)as g:
            buf=bytearray()
            for item in encoder.iterencode(cold_fields):
                buf.extend(item.encode('utf-8'))
                if len(buf)>=1048576:h.update(buf);n+=len(buf);g.write(buf);buf.clear()
            if buf:h.update(buf);n+=len(buf);g.write(buf)
    gz=hashlib.sha256();size=0
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):gz.update(chunk);size+=len(chunk)
    return dict(file=p.name,raw_sha=h.hexdigest(),raw_bytes=n,gzip_sha=gz.hexdigest(),gzip_bytes=size,fields=cold_fields['n'],field_merkle=cold_fields['field_merkle'],raw_owner=cold_fields['raw_owner'])
