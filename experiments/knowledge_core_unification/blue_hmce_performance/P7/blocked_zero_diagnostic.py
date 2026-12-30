"""Preserve G6 v2 zero-relation owner discrepancy; not a valid transfer arm."""
import argparse,collections,json
from pathlib import Path
import audit_badge as a

def audit(raw,bpe,prior_bytes,limit=None):
 prior=a.load(raw,bpe,prior_bytes);a.req(prior['known']and len(prior['gates'])==2 and prior['acquired']is None,'pinned actual complete direct gate prefix');gate=prior['gates'][-1];known=prior['known'];inv=None;pin=None;active=pending=None;owner_counts=collections.Counter();arms=collections.Counter();checked=[];prefix=None;terminals=[]
 for r,info in a.prefix_read(raw,limit):
  if r is None:prefix=info;break
  st=r['stage']
  if st=='zero_relation_inventory':
   a.req(inv is None and r['owner']==gate['owner']and r['W']==gate['W']and r['tick']==gate['tick']and r['qualified_refs']==sorted(known),'inventory claimed direct acquired owner and actual qualified map');inv=a.relation_inventory(r,known,bpe,False);pin=dict(owner=r['owner'],W=r['W'],tick=r['tick'],qualified_held=r['qualified_held']);a.req(pin['qualified_held']==sum(inv['meta'][k]['qualified_prior']for k in inv['held']),'actual qualified held denominator')
   continue
  if inv is None:continue
  if st in ('hmce_begin','hmce_selected') and r.get('phase')=='zero_relation':active,pending=a.source_event(active,pending,r,inv['meta'],inv['directions'])
  elif st=='panel'and r['tag']=='zero-relation':
   name=r['arm'];k=r['key'];a.req(pending is not None and pending['begin']['source']==k and k==inv['held'][arms[name]],'actual ordered zero source receipt');z=a.free_panel(r,inv['meta'][k],bpe,pending,inv['directions'][k],a.TRANSPORT[name]);pending=None;arms[name]+=1;owner_counts[(name,z['owner_after'])]+=1;checked.append(dict(arm=name,source=k,owner_after=z['owner_after'],W_equals_claim=z['W_after']==pin['W'],tick_equals_claim=z['clock_before']==pin['tick'],owner_equals_claim=z['owner_after']==pin['owner'],native_receipt_sha=z['native_receipt_sha'],score_sha=[q['score_sha']for q in z['scores']]))
  elif st=='arm_terminal'and r.get('phase')=='zero_relation':terminals.append(r['arm'])
 a.req(pin is not None and checked,'actual zero owner discrepancy witness')
 return dict(scope='BLOCKED_ZERO_OWNER_MISMATCH; source/teacher/physical/score receipts checked for diagnosis only. Not a qualified zero-transfer arm or efficacy result.',direct_prefix_sha=prior['prefix']['complete_prefix_sha256'],raw_prefix=prefix,qualified_direct_refs=sorted(known),claimed_acquired=pin,
             observed_owner_counts=[dict(arm=k[0],owner=k[1],rows=v)for k,v in owner_counts.items()],structurally_checked_rows=len(checked),owner_mismatches=sum(not x['owner_equals_claim']for x in checked),W_mismatches=sum(not x['W_equals_claim']for x in checked),tick_mismatches=sum(not x['tick_equals_claim']for x in checked),observed_zero_arm_terminals=terminals,qualified_outcome_arms=[],rows=checked)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--direct-prefix-bytes',type=int,required=True);p.add_argument('--prefix-bytes',type=int);p.add_argument('--out',type=Path,required=True);x=p.parse_args();r=audit(x.raw,a.BPE(x.vocab),x.direct_prefix_bytes,x.prefix_bytes);x.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print({k:v for k,v in r.items()if k!='rows'})
