"""Actual archived source M0/M1/M2 revisions over frozen physical role skills."""
import argparse,json,lzma,hashlib
from pathlib import Path
from .benchmark_text_source_role_plan import PINS
from .benchmark_factor_episode_composition import ARCHIVES
from .source_role_readback_bank import SourceExample,AcquiredRole,SourceRoleReadbackBank
from .context_role_revision import ContextRoleRevision

def prepare(archive,native):
    raw=archive.read_bytes();j=json.loads(lzma.decompress(raw));sha=hashlib.sha256(raw).hexdigest();assert ARCHIVES[j['seed']]==sha
    st={r['key']:r for r in j['cases'] if r['split']=='train'};train={r['key']:r for r in native['train']};acquired=[]
    for r in native['single']['rows']:
        if not (r['completed_correct'] and r['native_surface_verified'] and r['learned_eos'] and r['eventless_decisions']==0 and len(r['surface_ids'])==1):continue
        lesson=train[r['case_id']];src=st[lesson['source_case']]
        d=r['raw_decisions'][0]
        if d['vocabulary']==50257 and d['eventful']and d['argmax']==r['surface_ids'][0]:
            acquired.append(AcquiredRole(lesson['role'],lesson['code'],lesson['key'],src['key'],tuple(src['visible']),r['observed_receipt_sha256']))
    versions=[tuple(SourceExample(tuple(r['visible']),tuple(r['expected_factors'][i]),r['key'])for r in st.values())for i in range(3)]
    bank=SourceRoleReadbackBank(versions[0],acquired,owner=native['frozen'],source_sha=sha)
    a=ContextRoleRevision.initial(bank,j['source']['source_pins'][0]);b=a.revise(versions[1],source=j['source']['source_pins'][1],expected_generation=a.generation)
    c=b.revise(versions[2],source=j['source']['source_pins'][2],expected_generation=b.generation)
    assert a.offsets==c.offsets and a.generation!=c.generation
    return j,(a,b,c)

def run(archive,path):
    raw=path.read_bytes();n=json.loads(raw);assert hashlib.sha256(raw).hexdigest()==PINS[n['seed']]
    j,states=prepare(archive,n);held=[r for r in j['cases']if r['split']!='train']
    # Select all plans from visible input alone before scoring source labels.
    plans=[[s.plan(r['visible'],owner=s.bank.owner,generation=s.generation)for r in held]for s in states]
    details=[];rebound=0;refused=0;stale=0;changed_eligible=0;changed_unique=set()
    for i,r in enumerate(held):
        expected=r['expected_factors'];codes=[s.codes(r['visible'])for s in states];p=[v[i]for v in plans]
        assert all(list(codes[k])==expected[k]for k in range(3))
        if not r['affected']:assert codes[0]==codes[1]
        assert codes[0][1]==codes[1][1]and codes[0]==codes[2]
        if p[0]:
            assert not states[1].verify(p[0]) and not states[2].verify(p[0]);stale+=2
            try:new=states[1].rebind(p[0],old=states[0])
            except ValueError:refused+=1
            else:
                assert states[1].verify(new) and new.roles==p[0].roles;rebound+=1
        if p[0] and p[1] and p[2] and codes[0]!=codes[1]:
            changed_eligible+=1;changed_unique.add(tuple(r['visible']))
        details.append(dict(key=r['key'],split=r['split'],affected=r['affected'],codes=[list(v)for v in codes],plans=[None if x is None else list(x.roles)for x in p]))
    return dict(seed=n['seed'],offsets=[s.offsets for s in states],source_pins=[s.source for s in states],owner=states[0].bank.owner,held=len(held),source_exact=3*len(held),qualified=[sum(p is not None for p in v)for v in plans],unique_changed_both_qualified=len(changed_unique),changed_both_qualified=changed_eligible,old_stale_refused=stale,unchanged_support_rebound=rebound,changed_support_requalification=refused,details=details,additional_native_ticks=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archives',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    base=Path(__file__).parent
    out=[run(a.archives/f'{blue}.json.xz',base/f'M458_NATIVE_ROLES_{seed}_PHASE_RESULTS.json')for seed,blue in ((456101,11543),(456111,11549))]
    print([{k:v for k,v in r.items()if k!='details'}for r in out])
    a.out.write_text(json.dumps(dict(complete=True,scope='actual archived TRAIN source revisions M0/M1/M2, frozen learned role receipts, detached new source lease; additional native ticks 0',panels=out),indent=2,sort_keys=True)+'\n')
