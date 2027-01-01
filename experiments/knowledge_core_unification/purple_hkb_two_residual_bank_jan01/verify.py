"""Verify all transparent result paths and scientific/gate invariants."""
from pathlib import Path
from ..purple_hkb_continuous_interaction_jan01.records import load
ARMS=('raw','eager','deferred','two')
def require(c,m):
    if not c:raise ValueError(m)
def stage(s):
    for key in ARMS:
        v=s[key];q=v['scope'];require(q['wrong']==0 and q['near_exact']+q['refused']==32,'held scope mismatch');require(v['heap']<=4096,'model cap');require(v['all_unaffected_exact'] and v['bases_immutable'] and not v['lag']['accepted'],'local proof/guard mismatch');require(len(v['basis'])<=(0 if key=='raw'else 2 if key=='two'else 1),'direction cap')
    for k in ('target_ops','guard_ops','held_truth_ops'):
        require(len({s[z][k]for z in ARMS})==1,'unequal actual source budget')
def main():
    records=list(load(Path(__file__).parent));require(len(records)==3,'expected all preregistered/refused and complete records')
    for d in records:
        if d.get('initial_refusal'):
            require(d['rep']==303200 and not d['baseline']['accepted'] and not d['stages'],'initial scientific refusal changed');continue
        require(len(d['stages'])==16 and len(d['aba'])==2,'missing actual stage/guard ABA')
        for s in d['stages']:stage(s)
        for a in d['aba']:
            for k in ARMS:require(a['arms'][k]['old_stale'] and a['arms'][k]['all_unaffected_exact'] and a['arms'][k]['bases_exact'],'actual source ABA mismatch')
        if d.get('retire_basis'):
            require(d['retire_basis']['retired'] and d['retire_basis']['other_exact'],'unsafe residual recycling')
            for s in d['retire_basis']['stages']:stage(s)
            stage(d['reuse_slot'])
        require(all(d['final'][k]['heap']<=4096 for k in ARMS),'final model cap')
    print('3 actual records (including initial refusal) verified')
if __name__=='__main__':main()
