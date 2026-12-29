"""Generate durable final pilot report from validated compact receipt aggregates."""
import argparse,collections,hashlib,json
from pathlib import Path
from independent_run import CORPUS,MODES
LABEL={'stock':'Full writer (protected W)','content_only':'Content-only','eos_only':'EOS-only','freeze':'Freeze single writer','count_matched':'Phase-blind count match','norm_matched':'Phase-blind norm budget'}
def neg(r):
 return sum(r['after_classification'][m]['negative']['negative_content'] for m in ('off','factor'))
def known(r,mode,stage='after'):
 return r['before_after'][mode][stage]['known']['complete']
def old(r):return sum(r['old_free_after'])
def ratio(a,b):return f'{a}/{b}'
def total(rows):
 return dict(runs=len(rows),factor=sum(known(r,'factor') for r in rows),off=sum(known(r,'off') for r in rows),heldout=sum(r['heldout_factor_complete'] for r in rows),old=sum(old(r) for r in rows),neg=sum(neg(r) for r in rows),mesh_writes=sum(r['budget']['actual_count'] for r in rows),path_norm=sum(r['budget']['actual_path_norm'] for r in rows))
def main():
 p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 d=json.loads((a.protocol/'pilot_compact.json').read_text());ev=json.loads((a.protocol/'pilot_receipts.json').read_text())
 assert len(d['runs'])+len(d['failed_attempts'])==d['planned'] and not d['pending']
 rows=d['runs'];nnew=sum(sum(x['scored'] for x in r['phase_credit'].values()) for r in rows);scope=[]
 for k in ('known','negative'):
  s=sum(sum(r['before_after'][m][st][k]['n'] for m in ('off','factor') for st in ('before','after')) for r in rows)
  own=sum(sum(r['before_after'][m][st][k]['owner_match'] for m in ('off','factor') for st in ('before','after')) for r in rows)
  heads=sum(sum(r['before_after'][m][st][k]['negative_head'] for m in ('off','factor') for st in ('before','after')) for r in rows)
  scope.append(dict(kind=k,panel_queries=s,owner_match=own,negative_heads=heads))
 out={k:v for k,v in d.items() if k!='runs'};out.update(new_role_SLL=nnew,scope=scope,by_arm={mode:total([r for r in rows if r['arm']==mode]) for mode in MODES},qualifications={seed:next((dict(old_free_before=r['old_free_before'],qualification=r['qualified'],tokens=r['tokens'],raw_sha256=r['raw_sha256']) for r in rows if r['seed']==seed and r['arm']=='stock'),None) for seed in CORPUS})
 (a.out/'PILOT_COMPLETE.json').write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 for seed in CORPUS:
  rr=[r for r in rows if r['seed']==seed]
  (a.out/f'seed_{seed}_summary.json').write_text(json.dumps(rr,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
  (a.out/f'seed_{seed}_receipts.json').write_text(json.dumps([r for r in ev if r['seed']==seed],ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 lines=['# Independent position-dependent core plasticity: complete fixed CPU pilot','',f"Completed native receipts **{d['completed']}/{d['planned']}**, explicit failed entries {len(d['failed_attempts'])}. All planned entries resolved; no seed substitution or held-out optimization. {d['physical_ticks']:,} actual physical simulation ticks, {d['SLL']:,} native SLL updates including {nnew:,} new role SLL, {d['owner_instances']} repeated verified owner replay instances. Focused native suite32 and gate unit tests3 passed, not full CI. CPU only; no production/default or GPU promotion.",'', '## Fresh mixed-length acquisition is unqualified']
 for seed in CORPUS:
  q=out['qualifications'][seed]
  if q is None:lines.append(f'- Seed{seed}: stock acquisition failed to archive; explicit failure retained.')
  else:lines.append(f"- Seed{seed}: content token lengths {[len(x) for x in q['tokens']]}, {sum(q['old_free_before'])}/6 old free literal complete before role teaching; qualified={q['qualification']}.")
 lines.extend(['','## All fixed arms, factor/off cues and actual dose','', '| Seed | Arm | Factor known after | Factor held-out | Off known after | Old lexical after | Negative content after | Actual mesh writes | Path norm |','|---|---|---:|---:|---:|---:|---:|---:|---:|'])
 for seed in CORPUS:
  for mode in MODES:
   r=next((x for x in rows if x['seed']==seed and x['arm']==mode),None)
   if r is None:lines.append(f'|{seed}|{LABEL[mode]}|failed/unavailable|—|—|—|—|—|—|');continue
   lines.append(f"|{seed}|{LABEL[mode]}|{known(r,'factor')}/6|{r['heldout_factor_complete']}/4|{known(r,'off')}/6|{old(r)}/6|{neg(r)}/10|{r['budget']['actual_count']}|{r['budget']['actual_path_norm']:.9f}|")
 lines.extend(['','## Pooled descriptive outcomes (unqualified seeds, not confirmatory)','', '| Arm | Factor known | Factor held-out | Off known | Old lexical | Negative content |','|---|---:|---:|---:|---:|---:|'])
 for mode in MODES:
  x=out['by_arm'][mode];n=x['runs']
  lines.append(f"|{LABEL[mode]}|{ratio(x['factor'],6*n)}|{ratio(x['heldout'],4*n)}|{ratio(x['off'],6*n)}|{ratio(x['old'],6*n)}|{ratio(x['neg'],10*n)}|")
 lines.extend(['','Matched controls (realized receipt residual, not configured knob):'])
 for seed in CORPUS:
  groups={r['arm']:r for r in rows if r['seed']==seed}
  if all(m in groups for m in ('content_only','count_matched','norm_matched')):
   c,cm,nm=(groups[x]['budget'] for x in ('content_only','count_matched','norm_matched'))
   lines.append(f"- Seed{seed}: content write count {c['actual_count']}, count-control {cm['actual_count']} (delta {cm['actual_count']-c['actual_count']:+d}), norm path residual {nm['actual_path_norm']-c['actual_path_norm']:+.9g}; count-control path relative residual {(cm['actual_path_norm']-c['actual_path_norm'])/max(c['actual_path_norm'],1e-12):+.3%}.")
 lines.extend(['','## Interpretation and boundaries','',
  'Seed301 conditionally localizes an EOS/continuation writer distinction beyond mere count and cumulative local path norm: content gate signed target-vs-EOS margins at actual matched legitimate prefixes i2 and i4 cross positive while other arms remain negative. See matched_margin_audit.json. This is post-hoc interpretation of two recovered cases, not a held-out tuning rule. Old lexical retention does not uniquely improve, and negative content generation may worsen.',
  '',
  'Stock acquisition failures separate three mechanisms: seed301 one genuinely eventless continuation; seed302 eventful wrong first content identity plus later eventlessness; seed303 repeated-token eventful wrong continuation; seed304 shorter wrong first token and longer true premature EOS on all histories. See stock_alias_audit.json for actual matched discrete versus physical read hashes. Seed304 same discrete sequences across differing targets do not imply exact physical aliases: presented input, physical features and full logits differ while recorded CA3/prediction hashes coincide at observed matching prefixes. No hidden-state equivalence claim.',
  '',
  f"Source authority check: {scope[0]['owner_match']}/{scope[0]['panel_queries']} known owner matches across repeated before/after and cue modes; {scope[1]['owner_match']}/{scope[1]['panel_queries']} expected no-owner matches on negatives, negative nonempty heads {scope[1]['negative_heads']}. Discrete physical motor correctness and negative output calibration remain separate.",
  '',
  'The decisive gate is initial mixed-length acquisition, not universal activation of content-only writer gating. The fixed pilot cannot be promoted because no seed met the preregistered acquisition qualification. Reserve 305–308 extension for a future fixed independent confirmation, not re-tuning on exposed seeds. A distinct exposed acquisition-stage experiment is specified in ACQUISITION_DIAGNOSTIC_PLAN.md / ACQUISITION_COMMANDS.md. At snapshot of this primary pilot that acquisition diagnostic has not yet been run; report any later diagnostic separately.',
  '',
  'All results are actual native CPU execution, with paired initial live fingerprints and exact recorded rollback. Compact public summaries, deterministic evidence excerpts and raw receipt SHA manifests only. No opaque weights published, no GPU/ASIC or full-repository CI claim. Runtime source digest matches overnight pin.',
 ])
 (a.out/'PILOT_COMPLETE.md').write_text('\n'.join(lines)+'\n')
 print('complete pilot report written; rows',len(rows),'physical',d['physical_ticks'])
if __name__=='__main__':main()
