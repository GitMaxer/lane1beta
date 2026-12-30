#!/usr/bin/env python3
"""Independent frozen factorial literal source/BPE preflight, no native owner."""
import argparse,json
from pathlib import Path
from source_protocol_common import canonical,sha,OfflineBPE,require
from source_qualified_dedup_v2 import verify_offline_inventory
from chronology_spiking_acquisition import verify_authority_choice
from chronology_motor_factorial import CELLS,assignment,paired_inventory
from audit_g13h_factorial_native import SEED,INPUT_MODE

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=Path(__file__).parent
 packet=json.loads((d/'R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text());bpe=OfflineBPE(a.assets/'data/gpt2/vocab.json',a.assets/'data/gpt2/merges.txt');z=verify_offline_inventory(packet['rows'],bpe);pairs=paired_inventory(packet);panel_rows=[r for p in pairs for r in p];assignments=[[assignment(r,c)for c in CELLS]for r in panel_rows];require(len(pairs)==6 and len(panel_rows)==12 and len({r['source_id']for r in panel_rows})==12 and all(len(q)==4 and sum(x['native_diagonal']for x in q)==2 and sum(x['native_source_order']and x['native_diagonal']for x in q)==1 for q in assignments),'fixed genuine source order × native derived motor cohort');choice=verify_authority_choice(json.loads((d/'G13D_3663_AUDIT.json').read_text()));require(choice['input_mode']==INPUT_MODE,'prior authority-only full source typed mode');out=dict(seed=SEED,shape=[4,256],input_mode=INPUT_MODE,authority_choice=choice,offline_source_count=z['source_count'],offline_source_inventory_sha=z['inventory_sha'],tokenizer_pins=z['tokenizer_pins'],pairs=[[x['source_id'],y['source_id']]for x,y in pairs],assignments=assignments,cells=list(CELLS),bare_count=2,planned_factorial_panels=48,targets_supplied=0,native_owner_created=False,scope='independent all48 full and standalone tokenizer re-encoding, 6 literal AB/BA group pairs, 12 actual source rows, 48 factorial cells; no external cue/target/phase or native owner')
 with a.out.open('x')as file:file.write(canonical(out)+'\n')
 print('G13h independent source preflight',len(pairs),'pairs',len(panel_rows),'literal source rows',sum(len(q)for q in assignments),'fixed cells; no owner')
if __name__=='__main__':main()
