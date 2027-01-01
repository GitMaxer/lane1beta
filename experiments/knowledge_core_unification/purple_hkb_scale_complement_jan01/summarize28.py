import json,pathlib,statistics,collections
P=pathlib.Path('.')
def load(p):return json.loads(P.joinpath(p).read_bytes())
def med(xs):return statistics.median(xs) if xs else None
W=[load(p) for p in sorted(P.glob('world-*.json'))];R=[load(p) for p in sorted(P.glob('packed-replay-*.json'))];proof=load('proof-only.json');rowstripe=load('rowstripe-profile.json')
orig={(w['seed'],p['phase']):p for w in W for p in w['phases']};replays={(w['seed'],p['phase']):p for w in R for p in w['phases']}
rows=[];verified=[]
for (seed,phase),p in orig.items():
 ql=replays[seed,phase]; 
 if ql['manifest_sha']!=p['manifest_sha']:raise ValueError('hardened source manifest mismatch')
 for q,z in zip(p['queries'],ql['queries'],strict=True):
  if q['frame_sha']!=z['sha'] or q['bnb_cert_sha']!=z['cert_sha'] or q['rank']['top']!=z['rank']['top'] or q['rank']['runner']!=z['rank']['runner']:raise ValueError('packed exact replay mismatch')
  rows.append(q|dict(seed=seed,phase=phase));verified.append(z|dict(seed=seed,phase=phase))
groups=[]
for seed in sorted(set(x['seed'] for x in rows)):
 x=[q for q in rows if q['seed']==seed];v=[q for q in verified if q['seed']==seed];ps=[p for (s,k),p in orig.items() if s==seed];last=orig[seed,'same_cas_aba'];lastpacked=replays[seed,'same_cas_aba'];pro=[p for p in proof if p['seed']==seed];rpro=[p for p in rowstripe if p['seed']==seed]
 out=dict(seed=seed,initial_products=orig[seed,'initial']['memory']['possible_products'],final_products=last['memory']['possible_products'],final_active=last['memory']['qualified_routes'],queries=len(x),expected=sum(q['truth'] is not None for q in x),correct=sum(q['correct'] for q in x),false=sum(q['false'] for q in x),active_false=sum(q['active_false'] for q in x),median_times={k:med([q[k] for q in x]) for k in ('dense_ns','tiled_ns','bnb_ns','certificate_verify_ns','source_adjudicate_ns','prepare_ns')},median_peak={k:med([q['heap'][k] for q in x if q['heap'] is not None]) for k in ('dense','tiled','bnb','active')},median_bnb_work_ratio=med([q['bnb']['coords']/q['tiled']['coords'] for q in x if q['tiled']['coords']]),median_omitted_ratio=med([q['bnb']['omitted_count']/q['bnb']['products'] for q in x]),median_cert_B=med([q['bnb']['certificate_B'] for q in x]),max_cert_B=max(q['bnb']['certificate_B'] for q in x),median_follow_ns=med([p['follow_ns'] for p in ps if p['follow_ns'] is not None]),median_full_ns=med([p['full_boot_ns'] for p in ps if p['follow_ns'] is not None]),final_memory=last['memory'],packed=dict(median_ns=med([q['packed_ns'] for q in v]),same_replay_dense_ns=med([q['dense_ns'] for q in v]),peak=med([q['heap'] for q in v if q['heap'] is not None]),fallbacks=sum(q['packed']['fallback'] for q in v),median_word_ops=med([q['packed']['word_ops'] for q in v]),final_memory=lastpacked['memory']),proof_only=dict(n=len(pro),median_ns=med([p['ns'] for p in pro]),median_peak=med([p['peak'] for p in pro]),rows=pro),rowstripe_profile={name:dict(ns=med([m['ns'] for q in rpro for m in q['methods'] if m['method']==name]),peak=med([m['peak'] for q in rpro for m in q['methods'] if m['method']==name])) for name in ('dense','tiled','rowstripe','packed')},phases=[dict(phase=p['phase'],state=p['state'],delta=p['delta'],follow=p['follow'],source_update_ns=p['update_ns'],source_follow_ns=p['follow_ns'],full_source_ns=p['full_boot_ns'],memory=p['memory'],packed_reuse=replays[seed,p['phase']]['packed_reuse']) for p in ps])
 groups.append(out)
summary=dict(original_queries=len(rows),hardened_packed_replay=len(verified),expected=sum(x['truth'] is not None for x in rows),correct=sum(x['correct'] for x in rows),false=sum(x['false'] for x in rows),active_false_cases=[dict(seed=x['seed'],phase=x['phase'],kind=x['kind'],candidate=x['active_candidate']) for x in rows if x['active_false']],proof_only_count=len(proof),rowstripe_control_count=len(rowstripe),worlds=groups)
P.joinpath('aggregate.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
print('TOTAL',summary['original_queries'],summary['hardened_packed_replay'],summary['expected'],summary['correct'],summary['false'],summary['active_false_cases'],summary['proof_only_count'],summary['rowstripe_control_count'])
for g in groups:
 print(g['seed'],g['initial_products'],g['final_products'],g['median_times'],g['median_peak'],g['median_bnb_work_ratio'],g['median_omitted_ratio'],g['median_cert_B'],g['max_cert_B'],g['packed'],g['proof_only']['median_ns'],g['proof_only']['median_peak'],g['rowstripe_profile'])
