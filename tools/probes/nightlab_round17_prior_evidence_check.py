"""Read-only independent consistency check of retained R13/R15/R16 evidence.

This is not a reconstruction of omitted native matrices, G3 execution, or
an independent scientific proof from hashes alone.
"""
from pathlib import Path
import copy
import hashlib
import json

EXPECTED={
    'round-13-teacher-alignment-seed19.json':'623842dd1f93942182fb1e02454c282c1f0c6e9e1517c293a0c16f345b5df7c2',
    'round-13-teacher-alignment-seed23.json':'90f551af0ae768699b27a0339828a03309e5e5780314e09d0fe622bcd8b698a5',
    'round-15-speech-margin-seed19.json':'f5e0bf3a122a648ff57ea9452245124cae2bf8b92ed8a01f1e646b175c181b3f',
    'round-15-speech-margin-seed23.json':'e2641c5b83d97cda18baa9e6891496d637dc7b862ad26407e35b1fa6c3f5fd61',
    'round-16-attribution-identity-evidence.json':'b5c26da2ef2e4d10c3be8138e57ea732846c08b97e5336c07d7e36204c22b770'
}


def run():
    path=Path(__file__).resolve().parents[2]/'docs/research/night-lab-20261227'
    artifacts={}
    for file,sha in EXPECTED.items():
        raw=(path/file).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sha,file
        artifacts[file]=json.loads(raw)
    old={}
    for seed in (19,23):
        a=artifacts[f'round-13-teacher-alignment-seed{seed}.json']
        b=artifacts[f'round-15-speech-margin-seed{seed}.json']
        assert a['anchor']==a['restored']==b['raw_anchor']==b['raw_restored']
        assert a['native_data_sha']==b['native_data_sha']
        dev=b['results']['aligned']['geometry']['dev']
        pair=min(p['upper'] for p in dev['pair_geometry'] if p['pair_type']=='content_vs_content')
        full=next(r for r in dev['joint'] if r['selection']=='full' and r['final_delta_radius']>1.)
        assert pair<.1 and full['absolute_common_margin_upper']<.1
        assert full['status']=='NUMERICAL_INFEASIBILITY_WITNESS' and full['independently_rechecked']
        assert abs(sum(w['weight'] for w in full['nonzero_lambda'])-1)<1e-10
        assert a['offline']['aligned']['role_only_dev']['termination']['top1']==8
        assert a['offline']['aligned']['role_only_dev']['termination']['eventful']==8
        old[str(seed)]={'anchor':a['anchor'],'native_data_sha':a['native_data_sha'],
            'aligned_pair_dev_upper':pair,'aligned_full_dev_upper':full['absolute_common_margin_upper'],
            'one_token_position_role_eos_control':'8/8',
            'normalized_full_dev_content':b['results']['aligned']['offline_normalized']['content_and_true_eos']['dev']['content']['top1']}
    r=artifacts['round-16-attribution-identity-evidence.json']
    a,b=r['baseline'],r['candidate']
    assert a['normal_stage']['outcome']==b['normal_stage']['outcome']
    assert a['normal_stage']['seen']==b['normal_stage']['seen']
    normal_a,normal_b=copy.deepcopy(a['normal_wrapper']['outcome']),copy.deepcopy(b['normal_wrapper']['outcome'])
    for n in (normal_a,normal_b):
        n['result']['attribution'].pop('bundle_sha256');n['result']['gates'].pop('bundle_sha256')
    assert normal_a==normal_b and a['normal_wrapper']['seen']==b['normal_wrapper']['seen']
    mixed=a['swap_wrapper']
    assert mixed['outcome']['accepted'] and mixed['outcome']['result']['attribution']['bundle_sha256']==mixed['alternate_bundle_sha']
    assert mixed['admitted_bundle_sha']!=mixed['alternate_bundle_sha']
    assert not b['swap_wrapper']['outcome']['accepted'] and len(b['swap_wrapper']['seen'])==12
    assert a['low_mutation']['outcome']['result']['gates']['fidelity']['predicted_gain']==2
    assert not b['low_mutation']['outcome']['accepted']
    for version in (a,b):
        for trial in version.values():assert trial['raw_anchor']==trial['raw_restored'] and trial['rng_restored']
    return {'verified_file_sha256':EXPECTED,'r13_r15':old,'r16_ordinary_exact':True,
            'r16_mixed_baseline_refused_candidate':True,'r16_mutated_low_fidelity_refused':True,
            'scope':'artifact consistency only; no new native run, no omitted-matrix proof'}
if __name__=='__main__':print(json.dumps(run(),sort_keys=True,allow_nan=False))
