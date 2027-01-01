"""Re-execute all original incremental decision phases with hardened closure; match immutable evidence."""
import json
from pathlib import Path
from bench import issue,lock,fresh_ops,revise,TRIALS,answer,raw_packet
from panel import create,SPLITS
from world import packet,EMPTY
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.hkb.contract import encode
from factor import sha
out=[]
for seed in TRIALS:
 source=json.loads(Path(f'world-{seed}.json').read_bytes());train=[create(s,'train') for s in SPLITS['train']];cal=[create(s,'cal') for s in SPLITS['cal']];w=create(seed,'held');cap,base,a,c=issue(train,cal,lock());rows=[next(r for r in w['rows'] if r['factor']==f and r['domain']=='old' and r['kind']=='clean') for f in ('context','role')];checks=[]
 def check(name):
  p=next(p for p in source['phases'] if p['name']==name);assert cap.validity()==p['valid'];cur=[sha(answer(cap,w,r,'incremental',base,train,cal,a,c)) for r in rows];expect=[r['methods']['incremental']['proof_sha'] for r in p['results']];assert cur==expect;(checks.append(dict(phase=name,proofs=cur,valid=cap.validity())))
 check('initial');i=TRIALS.index(seed);tw=train[i];n=f'train-{tw["seed"]}';body=tw['interface'];cap.update(n,fresh_ops(tw,'unrelated'));check('unrelated_graph_only');rr=next(r for r in tw['rows'] if r['label'] is not None);p=rr['supervision_pins'][0];bad=tuple((*p[:1],p[1]+1,*p[2:]));before=body._state();
 try:cap.update(n,fresh_ops(tw,'rollback')+(Revoke(bad),));raise AssertionError('rollback accepted')
 except (ValueError,TypeError,KeyError):pass
 assert body._state()==before;check('rolled_back_batch');target=cal[i] if i==1 else tw;nm=f'cal-{target["seed"]}' if i==1 else n;bd=target['interface'];f='role' if i==1 else 'context';r=next(r for r in target['rows'] if r['factor']==f and r['label'] is not None);p=r['supervision_pins'][0];ops=(Revoke(p),) if i==0 else (revise(bd,p),) if i==1 else fresh_ops(target,'hidden_competitor');cap.update(nm,ops);check('support_change');p2=next(r for r in target['rows'] if r['factor']==f and r['label'] is not None and r['supervision_pins'][0][0] in bd.owner._active)['supervision_pins'][0];oldpin=_receipt(bd.owner._active[p2[0]][0]);cap.update(nm,(revise(bd,oldpin),));new=_receipt(bd.owner._active[p2[0]][0]);cap.update(nm,(revise(bd,new),));
 try:cap.update(nm,(Revoke(oldpin),));raise AssertionError('stale accepted')
 except (ValueError,TypeError,KeyError):pass
 check('aba_stale_receipt');other='role' if f=='context' else 'context';qr=next(row for row in rows if row['factor']==other);qb=w['interface'];reg=w['registry'];v=w['banks'][other][qr['label']][0];identity=qr['key'][5];tag=reg[0];qb.write(tuple(Write(packet(f'{tag}-hidden-query',f'{tag}-hidden-query-{g}',identity,other+'-descriptor','descriptor-value',EMPTY,v,reg),None) for g in (0,1)));check('query_hidden_duplicate');out.append(dict(seed=seed,checks=checks));print(seed,12,flush=True)
Path('hardened-replay.json').write_bytes(encode(out))
