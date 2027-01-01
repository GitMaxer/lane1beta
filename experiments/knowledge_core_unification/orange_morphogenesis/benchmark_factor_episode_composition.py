"""M455: archived actual Blue Wave22 physical episode qualification.
Read fixed Git raw XZ receipts; only training cases enter role model/skill
bank. Held labels are consulted after the detached plans are all frozen.
No new physical generation, no oracle target in the router.
"""
import argparse,json,lzma,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from .factor_episode_composition import Episode,FactorEpisodeRouter

ARCHIVES={11543:'c535330174b1a17a1e0b598b33b2ef3920dfc486be0864962ad9061f41548c9c',11549:'edd022a9f7e9fd9530bc0e5e055d2248478612eff5cb673fc8a8d97f7b5ef6a7'}
def run(path):
    raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    if digest not in ARCHIVES.values():raise ValueError('exact Wave20 archived native receipt required')
    j=json.loads(lzma.decompress(raw));assert ARCHIVES[j['seed']]==digest and j['status']=='complete' and j['mode']=='geometry'
    a=j['arms']['M0'];by=defaultdict(list)
    for r in a['transport']:by[r['prompt']].append(r)
    native={r['case_id']:r for r in a['post']['rows']};training=[r for r in j['cases'] if r['split']=='train']
    bank=[]
    for r in training:
        observed=native[r['key']];out=observed['observed_output'].split();teach=r['teacher'].split()
        assert len(teach)==2 and len(r['expected_factors'][0])==2 and observed['native_surface_verified'] is True
        roles=[]
        for i in range(2):
            valid=(len(out)==2 and len(observed['surface_ids'])==2 and len(observed['raw_decisions'])>i)
            if valid:
                d=observed['raw_decisions'][i]
                valid=d['eventful'] is True and d['vocabulary']==50257 and d['argmax']==d['selected']==observed['surface_ids'][i] and out[i]==teach[i]
            roles.append(bool(valid))
        # An episode carries the complete observed cleanup sequence. Do not
        # claim each raw CA3 row is an independently acquired role skill.
        bank.append(Episode(r['key'],tuple(r['visible']),tuple(r['expected_factors'][0]),tuple(roles),tuple(x['selected_index']for x in by[r['prompt']]),observed['observed_receipt_sha256']))
    owner=j['source']['owners'][0]+':'+j['frozen_pin']
    router=FactorEpisodeRouter(bank,source_owner=owner);lookup={r.identity:r for r in bank}
    # Target labels below are not passed to either selector.
    held=[r for r in j['cases'] if r['split']!='train']
    plans={r['key']:router.plan(r['visible'],expected_owner=owner,expected_generation=router.generation)for r in held}
    counts=Counter();detail=[]
    for r in held:
        p=plans[r['key']];truth=tuple(r['expected_factors'][0]);row=native[r['key']]
        # Historical one-row baseline: its chosen training episode may have
        # correct source pair but still fail the actual native content witness.
        first=by[r['prompt']][0]['selected_index'];matches=[v for v in bank if v.cleanup[0]==first]
        baseline=any(v.labels==truth and all(v.observed_roles)for v in matches)
        correct=p is not None and all(lookup[k].labels[i]==truth[i] and lookup[k].observed_roles[i]for i,k in enumerate(p.episodes))
        if p is not None:assert router.verify(p) and p.execution_permitted is False
        g=r['split'];counts[(g,'n')]+=1;counts[(g,'plan')]+=p is not None;counts[(g,'both_observed')]+=correct;counts[(g,'single_historical')]+=baseline;counts[(g,'native_complete')]+=row['completed_correct']
        detail.append(dict(key=r['key'],split=g,qualified=bool(p),both_observed=bool(correct),single_historical=baseline,archived_native_completed=row['completed_correct'],episodes=None if p is None else list(p.episodes)))
    revoked=[]
    for b in bank:
        newer=FactorEpisodeRouter(tuple(r for r in bank if r.identity!=b.identity),source_owner=owner)
        old=[p for p in plans.values()if p is not None]
        assert all(not newer.verify(p)for p in old)
        rebound=0;refused=0
        for p in old:
            try:current=newer.rebind(p,old=router)
            except ValueError:refused+=1
            else:
                assert newer.verify(current) and current.episodes==p.episodes and current.role_support==p.role_support
                rebound+=1
        revoked.append(dict(removed=b.identity,old_refused=len(old),exact_rebound=rebound,requalification_required=refused))
    return dict(seed=j['seed'],archive_sha=hashlib.sha256(raw).hexdigest(),models=router.models,context_checks=router.context_checks,training_success={f'{i}:{k}':sum(r.observed_roles[i]and r.labels[i]==k for r in bank)for i in range(2)for k in range(3)},results={g:{metric:n for (h,metric),n in counts.items()if h==g}for g in sorted({h for h,_ in counts})},details=detail,revocation=revoked,additional_native_ticks=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--paths',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    out=[run(p)for p in a.paths];assert {r['seed'] for r in out}==set(ARCHIVES) and len(out)==2;print([{k:r[k]for k in ('seed','models','context_checks','training_success','results')}for r in out])
    a.out.write_text(json.dumps(dict(complete=len(out)==2,scope='actual archived native TRAIN successful per-role witnesses; detached visible-input factor episode selection; no generation or execution authority',panels=out),indent=2,sort_keys=True)+'\n')
