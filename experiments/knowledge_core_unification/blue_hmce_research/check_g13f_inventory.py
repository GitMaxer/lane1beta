#!/usr/bin/env python3
import argparse,json
from pathlib import Path
from source_protocol_common import canonical,sha,OfflineBPE,require
from source_qualified_dedup_v2 import verify_offline_inventory
from chronology_spiking_acquisition import verify_authority_choice
from run_g13f_marker_native import paired_inventory,SEED,INPUT_MODE
from query_marker_motor import marker_ids,ANGLE,MODES

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=Path(__file__).parent
 packet=json.loads((d/'R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text());bpe=OfflineBPE(a.assets/'data/gpt2/vocab.json',a.assets/'data/gpt2/merges.txt');z=verify_offline_inventory(packet['rows'],bpe);pairs=paired_inventory(packet);rows=[marker_ids(r)for pair in pairs for r in pair];require(len(rows)==24,'fixed marker pairs');ids={}
 for x in rows:
  for n,i in ((x['marker'],x['marker_id']),('event',x['common_id'])):
   if n in ids:require(ids[n]==i,'same literal ID every source')
   ids[n]=i
 require(len(set(ids.values()))==3,'distinct source marker/common IDs')
 out=dict(seed=SEED,shape=[4,256],input_mode=INPUT_MODE,authority_choice=verify_authority_choice(json.loads((d/'G13D_3663_AUDIT.json').read_text())),offline_source_count=z['source_count'],offline_source_inventory_sha=z['inventory_sha'],tokenizer_pins=z['tokenizer_pins'],pairs=[[x['source_id'],y['source_id']]for x,y in pairs],literal_marker_ids=ids,marker_receipts=rows,angle=ANGLE,arms=list(MODES),targets_supplied=0,native_owner_created=False,scope='independent all48 exact native tokenizer source/standalone re-encoding, 12 query-marker-only same-event pairs, no knowledge target')
 with a.out.open('x')as file:file.write(canonical(out)+'\n')
 print('G13f independent marker preflight',len(rows),'source rows',len(pairs),'pairs',ids,'no owner')
if __name__=='__main__':main()
