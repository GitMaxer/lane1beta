#!/usr/bin/env python3
"""Compact exact typed frame receipts for the unchanged R18 archive analysis, no model tuning."""
import argparse,json,hashlib
from pathlib import Path
from audit_r18_actual_chronology_trajectory import D,read_raw,PINNED

def main():
 p=argparse.ArgumentParser();p.add_argument('--g13e',type=Path,required=True);p.add_argument('--g13c',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();packet=json.loads((D/'R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text());sources={r['source_id']:r for r in packet['rows']};rec=[]
 for name,path in [('e',a.g13e),('c',a.g13c)]:
  panels,teacher,obs=read_raw(path,name,sources)
  for r in [*panels.values(),*teacher.values()]:
   x={k:v for k,v in r.items()if k not in ('pre','on','read')};x.update(seed=3665 if name=='e' else 3659,source_raw_sha=sources[r['source']]['raw_sha'],prep=[dict(tick=f['tick'],receipt=f['receipt'])for f in r['pre']],onset=[dict(tick=f['tick'],receipt=f['receipt'])for f in r['on']]);rec.append(x)
 out=dict(raw_pins=PINNED,analysis_sha=hashlib.sha256((D/'R18_ACTUAL_CHRONOLOGY_TRAJECTORY.json').read_bytes()).hexdigest(),typed_frame_observations=rec,scope='Exact typed frame digest and source pair provenance for unique native observations; values remain in existing lossless archives, no target fields and no additional model fit.')
 a.out.write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n');print(len(rec))
if __name__=='__main__':main()
