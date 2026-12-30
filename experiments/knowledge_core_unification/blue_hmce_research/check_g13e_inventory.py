#!/usr/bin/env python3
import argparse,json
from pathlib import Path
from source_protocol_common import canonical,sha,OfflineBPE,require
from source_qualified_dedup_v2 import verify_offline_inventory
from chronology_spiking_acquisition import source_design,visible_teacher,teacher_schedule,verify_authority_choice,SEED

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=Path(__file__).parent;packet=json.loads((d/'R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text());s,tr,first,base,last=source_design(packet);bpe=OfflineBPE(a.assets/'data/gpt2/vocab.json',a.assets/'data/gpt2/merges.txt');z=verify_offline_inventory(packet['rows'],bpe);teachers={r['source_id']:r for r in json.loads((d/'R10_VISIBLE_TEACHER_SEPARATE.json').read_text())['rows']};rec=[]
 for k,r in s.items():
  label=visible_teacher(r);ids=bpe.encode(label.encode())['ids'];require(len(ids)==1 and teachers[k]['expected_bpe']==ids and teachers[k]['visible_label']==label and label in r['raw'],'independent exact native visible source teacher BPE');rec.append(dict(source=k,source_sha=r['raw_sha'],group=r['group'],bits=r['bits'],teacher_bpe_count=1,teacher_bpe_sha=sha(canonical(ids).encode())))
 out=dict(seed=SEED,authority_choice=verify_authority_choice(json.loads((d/'G13D_3663_AUDIT.json').read_text())),offline_source_count=z['source_count'],offline_source_inventory_sha=z['inventory_sha'],tokenizer_pins=z['tokenizer_pins'],source_teacher_receipts=rec,train_sources=[r['source_id']for r in tr],teacher_schedule=[[r['source_id']for r in teacher_schedule(tr,w)]for w in range(1,7)],first_sources=[r['source_id']for r in first],base_sources=[r['source_id']for r in base],last_sources=[r['source_id']for r in last],scope='exact independent all48 literal source/standalone BPE and visible teacher single-token offline verification; no owner or output');a.out.write_text(canonical(out)+'\n');print('exact preflight:',z['source_count'],'source rows,',len(rec),'visible single-BPE teachers,',sum(len(x)for x in out['teacher_schedule']),'predeclared teacher lessons per arm')
if __name__=='__main__':main()
