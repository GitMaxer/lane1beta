#!/usr/bin/env python3
"""Read-only actual G13c source budget audit leading to clean common-base G13d control."""
import argparse,collections,hashlib,json
from pathlib import Path
from source_protocol_common import canonical,require
from chronology_typed_filter import registry,choose_clean
from run_g13c_native import PACKET

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();packet=json.loads(PACKET.read_text());src={r['source_id']:r for r in packet['rows']};ev={};rows=[];term=None
 with a.raw.open('rb')as f:
  for l in f:
   h.update(l);r=json.loads(l)
   if r['stage']=='start':ev={x['source']:x for x in r['event_sources']}
   if r['stage']=='terminal':term=r
   if r['stage']=='event_observation':
    e=ev[r['source']];w,_=registry(src[e['parent_source']],e);stock=r['receipt']['actual_retained_ids'];_,rr=choose_clean(w,stock,'ref');_,mm=choose_clean(w,stock,'mass');_,both=choose_clean(w,stock,'full_descriptive');rows.append(dict(where='actual_pristine_fallback',source=e['source'],group=e['group'],ordinal=e['position'],stock=len(stock),total=len(w.ids),clean_pool=len(rr['clean_pool']),ref_missing=len(rr['missing']),mass_missing=len(mm['missing']),ref_clean_status=rr['status'],mass_clean_status=mm['status'],full_added=len(both['added_sites']),raw_sha=e['raw_sha']))
   if r['stage']=='panel'and r['arm']=='base_source_qualified':
    s=src[r['key']];full,ws=registry(s)
    for c in r['chronology']:
     if c['stage']!='chronology_clause_cleanup'or c['ordinal']>=2:continue
     w=ws[s['events'][c['ordinal']]['span']['literal']];require(c['actual_ids']==list(w.ids),'exact actual primary source BPE');stock=c['retained'];_,rr=choose_clean(w,stock,'ref');_,mm=choose_clean(w,stock,'mass');_,both=choose_clean(w,stock,'full_descriptive');rows.append(dict(where='actual_retrieval_primary',source=s['source_id'],group=s['group'],ordinal=c['ordinal'],stock=len(stock),total=len(w.ids),clean_pool=len(rr['clean_pool']),ref_missing=len(rr['missing']),mass_missing=len(mm['missing']),ref_clean_status=rr['status'],mass_clean_status=mm['status'],full_added=len(both['added_sites']),raw_sha=s['raw_sha']))
 require(term and term['status']=='COMPLETE_SOURCE_QUALIFIED_DEDUP_DIAGNOSTIC','actual terminal');groups={}
 for where in ('actual_pristine_fallback','actual_retrieval_primary'):
  z=[r for r in rows if r['where']==where];groups[where]=dict(n=len(z),counts={k:dict(collections.Counter(str(r[k])for r in z))for k in ('stock','clean_pool','ref_missing','mass_missing','ref_clean_status','mass_clean_status','full_added')})
 require(groups['actual_pristine_fallback']['n']==12 and groups['actual_retrieval_primary']['n']==24,'complete actual source occurrence cohort');a.out.write_text(canonical(dict(raw_sha256=h.hexdigest(),groups=groups,rows=rows,scope='actual source-only budget feasibility; no source effect/threshold tuning, common lexical base prospective'))+'\n');print(canonical(groups))
if __name__=='__main__':main()
