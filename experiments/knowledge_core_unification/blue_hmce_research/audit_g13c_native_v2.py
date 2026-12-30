#!/usr/bin/env python3
"""Strict v2 source receipt replay plus independent frozen native v1 audit."""
import argparse,json,sys
from pathlib import Path
import audit_g13c_native as base
from source_protocol_common import canonical,sha,require,OfflineBPE
from source_qualified_dedup_v2 import v2_source_receipt,verify_offline_inventory
from run_g13c_native import PACKET

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--preflight',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();packet=json.loads(PACKET.read_text());src={r['source_id']:r for r in packet['rows']};pre=json.loads(a.preflight.read_text());pins=json.loads(Path(__file__).with_name('G13C_V2_SOURCE_PINS.json').read_text());bpe=OfflineBPE(a.assets/'data/gpt2/vocab.json',a.assets/'data/gpt2/merges.txt');expected=verify_offline_inventory(packet['rows'],bpe);expected['source_pins']=pins;require(pre==expected and bpe.pins['tokenizer_sha']==pins['runtime']['ziwago/app/tokenizer.py'],'exact independent all48 source preflight replay');del bpe,expected;count=0
 with a.raw.open('rb')as f:
  for line in f:
   r=json.loads(line)
   if r['stage']!='panel' or r['mode'] is None:continue
   z=[x for x in r['chronology']if x['stage']=='g13c_v2_source_span'];require(len(z)==1 and z[0]['intervention']==r['mode']and z[0]['receipt']==v2_source_receipt(src[r['key']]),'actual panel strict v2 byte and occurrence certificate');count+=1
 # Run independent v1 native physical/score/memory/predicate audit on same raw.
 old=sys.argv;v1=a.out.with_suffix('.v1.json');sys.argv=[old[0],str(a.raw),'--out',str(v1)]
 try:base.main()
 finally:sys.argv=old
 result=json.loads(v1.read_text());result['strict_v2_span_panels']=count;result['strict_v2_preflight_sha']=sha(a.preflight.read_bytes());result['strict_v2_source_inventory_sha']=pre['inventory_sha'];result['strict_v2_independent_source_count']=pre['source_count'];result['strict_v2_native_audit_sha']=sha(v1.read_bytes());a.out.write_text(canonical(result)+'\n');print(canonical(dict(strict_v2_span_panels=count,source_inventory_sha=pre['inventory_sha'])))
if __name__=='__main__':main()
