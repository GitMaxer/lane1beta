#!/usr/bin/env python3
"""Additive strict source preflight then exact frozen v1 runner (scope subclass only)."""
import argparse,json,sys
from pathlib import Path
import run_g13c_native as base
from source_protocol_common import canonical,sha,require,OfflineBPE
from source_qualified_dedup_v2 import G13cV2Scope,verify_offline_inventory

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();d=Path(__file__).parent;root=d.parents[2];pins=json.loads((d/'G13C_V2_SOURCE_PINS.json').read_text());require(all(sha((root/k).read_bytes())==v for k,v in pins['blue'].items())and all(sha((a.repo/k).read_bytes())==v for k,v in pins['runtime'].items()),'exact strict v2 inputs/source/runtime pins');packet=json.loads(base.PACKET.read_text());bpe=OfflineBPE(a.assets/'data/gpt2/vocab.json',a.assets/'data/gpt2/merges.txt');require(bpe.pins['tokenizer_sha']==pins['runtime']['ziwago/app/tokenizer.py'],'offline and pinned native tokenizer exact source')
 audit=verify_offline_inventory(packet['rows'],bpe);audit['source_pins']=pins;pre=a.out.with_suffix('.v2_preflight.json');
 with pre.open('x')as f:f.write(canonical(audit)+'\n')
 del bpe,audit
 # Keep exact original entry point and arguments; only strict source scope subclass.
 old=base.G13cScope;base.G13cScope=G13cV2Scope
 try:base.main()
 finally:base.G13cScope=old
if __name__=='__main__':main()
