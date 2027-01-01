"""Audit all fresh 3-class source qualification attempts (no target feedback)."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
from .spectral_birth import SEEDS,OLD,OLD_HELD,A,B,fit_gate,CHECKS
from .fit_stop import stop_at
def table(rs,cases):
 labels={hashlib.sha256(q.encode()).hexdigest():t for q,t in cases};assert len(rs)==len(labels)
 out={}
 for r in rs:
  k=labels[r['source']];c=out.setdefault(k,Counter());c['n']+=1;c['exact_content']+=r['free_ids']==r['target'];c['natural_eos']+=r['free_eos'];c['correct']+=r['free_correct'];c['teacher_event']+=r['teacher'].get('event')is True;c['teacher_top1']+=r['teacher'].get('top1')is True;c['full_vocab']+=r['teacher'].get('candidate_count')==50257
 return {k:dict(v)for k,v in out.items()}
def summarize(root):
 out=[]
 for seed in SEEDS:
  p=root/f'spectral-birth-{seed}.json';b=root/f'spectral-birth-{seed}.B-sealed.json'
  if not p.is_file():continue
  q=json.loads(p.read_text());confirm=json.loads(b.read_text());assert hashlib.sha256(b.read_bytes()).hexdigest()==q['confirmation_sha'];assert q['final_pin']==confirm['pin']and q['classes']==3
  n=q['stop_wave'];assert [c['wave']for c in q['fit_checks']]==[i for i in CHECKS if i<=n]and all(c['fit_gate']==fit_gate(c['rows'])for c in q['fit_checks'])and n==stop_at([(c['wave'],c['fit_gate'])for c in q['fit_checks']])
  assert q['physical_ticks']==q['training_ticks']+q['fit_ticks']+q['terminal_ticks']
  g=dict(q['groups'],confirmation=confirm['rows']);case=dict(old=OLD+OLD_HELD,monitor=A,confirmation=B)
  out.append(dict(seed=seed,qualified=q['qualified'],stop_wave=n,physical_ticks=q['physical_ticks'],training_ticks=q['training_ticks'],fit_ticks=q['fit_ticks'],terminal_ticks=q['terminal_ticks'],scores={k:sum(r['free_correct']for r in v)for k,v in g.items()},by_class={k:table(v,case[k])for k,v in g.items()},fit_checks=[dict(wave=c['wave'],fit_gate=c['fit_gate'],by_class=table(c['rows'],OLD),physical_ticks=c['physical_ticks'])for c in q['fit_checks']]))
 return dict(scope='prospective independent three-class source qualification; no HKB target data',attempts=out,qualified=sum(r['qualified']for r in out),attempted=len(out),physical_ticks=sum(r['physical_ticks']for r in out),complete=len(out)==len(SEEDS))
def main():
 p=argparse.ArgumentParser();p.add_argument('receipts',type=Path);a=p.parse_args();print(json.dumps(summarize(a.receipts),sort_keys=True,indent=2))
if __name__=='__main__':main()
