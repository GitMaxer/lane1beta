"""Offline evaluator-side export for prospective separate teacher/free processes.
No native permissions, no shell execution, never imported by the native organism.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
from panel import req,sha,write,EOS
from qualify import assess_stage

FREE_KEYS={'case','owner','stage','prompt','prompt_ids'}
FIXED_WAVES=3

def export_free(panel,owner,stage):
 req(stage in ('pre_B','post_B'),'free stage')
 rows=[r for r in panel['free'] if r['owner']==owner and r['stage']==stage]
 req(len(rows)==75 and all(set(r)==FREE_KEYS for r in rows),'fixed prompt-only free inventory')
 return dict(mode='FREE_PROMPTS_ONLY',owner=owner,stage=stage,max_new_tokens=16,greedy_full_vocabulary=True,rows=rows)

def export_teacher(panel,owner,phase,pre_b_receipts=None):
 req(phase in ('A','B'),'teacher phase')
 req((phase=='B')==(pre_b_receipts is not None),'B requires separately examined complete pre-B receipts; A has no prior receipt')
 gate=None
 if phase=='B':
  gate=assess_stage(panel,owner,'pre_B',pre_b_receipts)
  req(gate['passed'],'B training blocked: incomplete A acquisition, negative or integrity failure')
 rows=[r for r in panel['teacher'] if r['owner']==owner and r['phase']==phase]
 req(len(rows)==12 and len({r['occurrence']for r in rows})==12 and all(r['target_ids'][-1]==EOS for r in rows),'fixed exact teacher inventory')
 # Task occurrences are external fixture identities, not native row/source authorization.
 return dict(mode='TEACHER_FIXTURE_ONLY_CONDITIONAL_NO_AUTHORITY',owner=owner,phase=phase,waves=FIXED_WAVES,training_inventory_sha=sha(rows),required_start_checkpoint_sha=gate['checkpoint_sha'] if gate else None,rows=rows)

def main():
 p=argparse.ArgumentParser();p.add_argument('--panel',type=Path,required=True);p.add_argument('--owner',required=True);p.add_argument('--kind',choices=('free','teacher'),required=True);p.add_argument('--stage',required=True);p.add_argument('--pre-b-receipts',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 req(not a.out.exists(),'refusing to overwrite stage packet')
 keys=('free',)if a.kind=='free'else ('teacher','free','oracle') if a.stage=='B' else ('teacher',)
 panel={k:json.loads((a.panel/f'{k}.json').read_text())for k in keys}
 if a.kind=='free':req(a.pre_b_receipts is None,'free process does not consume any receipt/oracle');packet=export_free(panel,a.owner,a.stage)
 elif a.pre_b_receipts is not None:
  with a.pre_b_receipts.open()as f:packet=export_teacher(panel,a.owner,a.stage,(json.loads(line)for line in f if line.strip()))
 else:packet=export_teacher(panel,a.owner,a.stage)
 write(a.out,packet);print(packet['mode'],len(packet['rows']),sha(packet))
if __name__=='__main__':main()
