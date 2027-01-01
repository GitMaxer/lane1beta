"""Reproduce sealed native triadic physical first-loss/class audit."""
import argparse,json,hashlib
from collections import Counter
from pathlib import Path
from .spectral_birth import OLD,OLD_HELD,A,B,SEEDS
from .summarize_prospective_32 import first_loss
LABELS={hashlib.sha256(q.encode()).hexdigest():t for q,t in OLD+OLD_HELD+A+B}
FIT={hashlib.sha256(q.encode()).hexdigest()for q,t in OLD}
def panel(rs):
 return dict(n=len(rs),correct=sum(r['free_correct']for r in rs),first_loss=Counter(first_loss(r)for r in rs),teacher_event=sum(r['teacher'].get('event')is True for r in rs),teacher_top1=sum(r['teacher'].get('top1')is True for r in rs),teacher_missing=sum(r['teacher'].get('event')is not True for r in rs),teacher_full_vocab=sum(r['teacher'].get('candidate_count')==50257 for r in rs),teacher_eventful_wrong=sum(r['teacher'].get('event')is True and r['teacher'].get('top1')is not True for r in rs),teacher_eos=sum(r['teacher'].get('eos')is True for r in rs),classes={lab:dict(first_loss=Counter(first_loss(r)for r in rs if LABELS[r['source']]==lab),teacher_top1=sum(r['teacher'].get('top1')is True for r in rs if LABELS[r['source']]==lab),correct=sum(r['free_correct']for r in rs if LABELS[r['source']]==lab))for lab in ('white','black','blue')})
def summarize(root):
 summary=[]
 for seed in SEEDS:
  q=json.loads((root/f'spectral-birth-{seed}.json').read_text());confirm=json.loads((root/f'spectral-birth-{seed}.B-sealed.json').read_text());assert hashlib.sha256((root/f'spectral-birth-{seed}.B-sealed.json').read_bytes()).hexdigest()==q['confirmation_sha']
  g=dict(q['groups'],confirmation=confirm['rows']);g['fit_terminal']=[r for r in g['old']if r['source']in FIT];g['held_old']=[r for r in g['old']if r['source']not in FIT]
  summary.append(dict(seed=seed,groups={k:panel(v)for k,v in g.items()},checks={str(c['wave']):panel(c['rows'])for c in q['fit_checks']},physical_ticks=q['physical_ticks']))
 return dict(scope='sealed terminal and fit-only receipts analysis; no new native ticks',results=summary,qualification=False)
def main():
 p=argparse.ArgumentParser();p.add_argument('receipts',type=Path);a=p.parse_args();print(json.dumps(summarize(a.receipts),sort_keys=True,indent=2))
if __name__=='__main__':main()
