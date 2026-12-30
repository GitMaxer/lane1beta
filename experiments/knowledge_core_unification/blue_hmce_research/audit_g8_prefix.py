#!/usr/bin/env python3
"""Read only complete G8 prefix lines and audit observed panels, no completion claim."""
from audit_g8 import *
def main():
 p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--merges',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 pieces=load_vocab(a.vocab,a.merges);H=hashlib.sha256();panels={};terminals=[]
 with a.archive.open('rb')as f:
  line=f.readline();require(line.endswith(b'\n'),'complete actual start');H.update(line);start=json.loads(line);require(start['stage']=='start'and start['seed']==3527 and start['teacher_targets']==0 and tuple(start['arms'])==ARMS,'frozen source scope')
  cases={c['key']:c for c in start['cases']};w,pairs=validate_inventory(start['cases'],pieces)
  for n,line in enumerate(f,2):
   if not line.endswith(b'\n'):break
   H.update(line)
   if b'"stage":"panel"'in line:
    r=json.loads(line);pkey=(r['arm'],r['key']);require(pkey not in panels and r['key']in cases,'unique actual arm/source');panels[pkey]=audit_panel(cases[r['key']],w[r['key']],r,start,n,sha(line))
   else:
    r=json.loads(line)
    if r['stage']in ('arm_terminal','terminal'):terminals.append(r)
 bare=[k for arm,k in panels if arm=='stock_bare'and ('stock',k)in panels];require(all(panels['stock_bare',k][0]['parity_sha']==panels['stock',k][0]['parity_sha']for k in bare),'observed stock parity')
 a.out.mkdir(parents=True,exist_ok=False)
 pp=[]
 for pair,z in sorted(pairs.items()):
  for arm in ARMS:
   if (arm,z['base'])in panels and(arm,z['altered'])in panels:pp.append(dict(pair=pair,kind=z['kind'],arm=arm,metric=compare_panels(panels[arm,z['base']],panels[arm,z['altered']])))
 summary=dict(archive_prefix_sha=H.hexdigest(),observed_panels=dict(Counter(k[0]for k in panels)),stock_bare_parity=len(bare),terminals=terminals,pairs=pp,scope='prefix-only observed complete rows, no complete G8 claim')
 gzip_lines(a.out/'compact_receipts.jsonl.gz',[v[0]for v in panels.values()]);(a.out/'report.json').write_text(to_json(summary)+'\n');print(to_json({k:v for k,v in summary.items()if k!='pairs'}))
if __name__=='__main__':main()
