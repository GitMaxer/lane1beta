"""Lossless part archive and independent hash reconstruction for native query receipts.
Usage: python -m ...split_native_query_evidence split|verify <seed-index-or-full-XZ>.
No runtime or compute ticks; original monolith remains local; no owner checkpoint.
"""
import argparse,collections,hashlib,json,lzma,statistics
from pathlib import Path

def _hash(b):return hashlib.sha256(b).hexdigest()
def _read(p):return json.loads(lzma.decompress(p.read_bytes()))
def _logical(r):return _hash(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def _part(p,r):
    p.write_bytes(lzma.compress(json.dumps(r,separators=(',',':'),allow_nan=False).encode(),preset=6))
    if p.stat().st_size>600*1024:raise ValueError(f'part exceeds 600KiB: {p.name}')
def _ref(p):return dict(file=p.name,bytes=p.stat().st_size,sha256=_hash(p.read_bytes()))

def enrich(r,s):
    costs={};dur=[];changes=0;mask=0;got=collections.Counter();case_rows=[]
    for c in r['cases']:
        a=c['arms'].get('reference',{});b=c['arms'].get('cache',{})
        if 'result' not in a or 'result' not in b:continue
        x=[x for x in b['logs'] if x.get('kind')=='post_read'];changes+=sum(a['g']!=b['g'] for a,b in zip(x,x[1:]));mask+=sum(a['pages']!=b['pages'] for a,b in zip(x,x[1:]));got[c['family']+'_n']+=1;rr=a['result']['rows'][0];got[c['family']+'_correct']+=int(rr['completed_correct']);got['EOS']+=int(rr['learned_eos'])
        for mode in ('reference','cache'):
            cc=costs.setdefault(mode,collections.Counter())
            for log in c['arms'][mode]['logs']:
                if 'operator_cost' in log:cc.update(log['operator_cost'])
        ar=(sum(a['timing']['reader_ns'])+a['lifecycle']['lifecycle_ns'])/1000;br=(sum(b['timing']['reader_ns'])+b['lifecycle']['lifecycle_ns'])/1000;dur.append(ar-br)
        case_rows.append(dict(case_id=c['case_id'],reference_total_reader_us=ar,cache_total_reader_us=br,bridge_calls=len(b['lifecycle']['cache_events']),page_hits=sum(z['page_hits']for z in b['lifecycle']['cache_events'])))
    s.update(operator_cost={k:dict(v)for k,v in costs.items()},g_changes_adjacent=changes,mask_changes_adjacent=mask,query_pairs_reader_faster=sum(x>0 for x in dur),query_pair_reader_delta_median_us=statistics.median(dur) if dur else None,query_pair_reader_delta_mean_us=statistics.mean(dur) if dur else None,case_rows=case_rows,output_metrics=dict(got),full_runtime_case_rollbacks=sum(x.get('rollback_exact',False)for c in r['cases']for x in c['arms'].values()),verified_total_ticks=r['new_training_ticks']+r['new_eval_ticks'])
    return s

def split(p):
    r=_read(p);stem=p.name.removesuffix('.json.xz');files=[]
    for i,c in enumerate(r['cases']):
        f=p.with_name(f'{stem}_case{i:02d}.json.xz');_part(f,c);files.append(f)
    cases=[x.name for x in files];header={k:v for k,v in r.items()if k!='cases'};f=p.with_name(f'{stem}_header.json.xz');_part(f,header);files.append(f)
    header_name=f.name
    summary=p.with_name(f'{stem}_summary.json');s=enrich(r,json.loads(summary.read_text()));summary.write_text(json.dumps(s,indent=2));files.append(summary)
    index=dict(seed=r['seed'],verified_training_ticks=r['new_training_ticks'],verified_eval_ticks=r['new_eval_ticks'],checkpoint=r.get('persisted_owner'),header=header_name,case_file_order=cases,parts=[_ref(x)for x in files],full_local_xz=_ref(p),canonical_logical_sha256=_logical(r),reassembled_json_exact=True,raw_checkpoint_local_only=True)
    idx=p.with_name(f'{stem}_index.json');idx.write_text(json.dumps(index,indent=2));assert verify(idx,p)==r
    return idx

def verify(idx,original=None):
    s=json.loads(idx.read_text());allowed=set()
    for item in s['parts']:
        p=idx.with_name(item['file']);assert _ref(p)==item;allowed.add(p.name)
    assert s['header'] in allowed and set(s['case_file_order'])<=allowed
    r=_read(idx.with_name(s['header']));r['cases']=[_read(idx.with_name(x))for x in s['case_file_order']]
    assert _logical(r)==s['canonical_logical_sha256']
    if original is not None:assert _ref(original)==s['full_local_xz'] and _read(original)==r
    return r

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['split','verify']);p.add_argument('path',type=Path);p.add_argument('--original',type=Path);a=p.parse_args()
    if a.action=='split':print(split(a.path))
    else:print('verified canonical logical receipt',verify(a.path,a.original)['seed'])
