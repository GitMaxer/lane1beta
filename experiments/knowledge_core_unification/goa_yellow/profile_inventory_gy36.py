"""Exact GY36 source profile inventory; immutable local git tree, no activation."""
import argparse,json
from pathlib import Path
import profile_inventory_gy28 as base
import profile_inventory_gy33 as gy33
from profile_inventory_gy28 import PREFIX,PKG,BASE,CORE_SHA,CHESS_SHA,HKB_PIN,sha,blob,git,analyzer,source_bytes

COMMIT='35dbbc7390160afbe1b76d5cc96cd303184bd6c1'
TREE='e4255e003910695d0387a6cc887eade661c8605f'
GY33_REMOTE='17a895e897b74a2eba8d0658ce0ae4ac4106a39c'
GY33_TREE='97ebfab9735203f6cd262035aecb62a1e79f889e'
G105_MANIFEST_SHA='2b177b6b2113897c187158326a61ca1bd4db0133696cb2d0cbd892d9616f1f52'
G105_RESULTS_SHA='b3e9533a69706873ac90b9251f48317a6b328f0fc043869f647d980269f65a76'

def source_data(repo,commit,overlay):return gy33.source_data(repo,commit,overlay)

def specs(old,streaming):
    p=gy33.specs(old,streaming)
    actual=['actual pinned U16 HKB core Map/read; caller explicit current typed declared scope and finite inventory; no HKB write']
    forbid_obs=('fast_menu','observed_sufficient','_dispatch_current_explicit')
    for tag in ('fast_visible_observed','fast_visible_observed_conservative','fast_lawless_strict'):
        p[tag]['exclusions']+=(forbid_obs,);p[tag]['scope']+=' New observed-sufficient task outside this explicitly legacy profile.'
    standard_ex=(
        ('fast_menu','cognitive_menu','dispatch'),
        ('fast_menu','path_read','_dispatch_current_explicit'),
        ('observed_sufficient','pooled_stage_core','_view_probe'),
        ('observed_sufficient','routing_mode','_view_probe'))
    head_only=standard_ex+(
        ('law_catalog','nested_reasoning','nested_from_catalog'),
        ('observed_sufficient','logical_orchestration','read_observed_sufficient'),
        ('observed_sufficient','samecall_logical_reuse','read_observed_sufficient'),
        ('observed_sufficient','logical_orchestration','dispatch_observed_sufficient'))
    def add(name,roots,scope,external=actual,exclusions=()):
        p[name]=dict(roots=tuple(roots),scope=scope,external_contracts=external,table=(),exclusions=tuple(exclusions))
    add('fast_observed_sufficient_ladder',('fast_menu',),
        'Public fast explicit observed-sufficient slot objective; observed/conflict fast; only qualifying missing head lazy conditional closure. No full public menu, strict-path or standalone legacy benchmark probes.',actual,standard_ex)
    add('fast_observed_sufficient_head_only',('fast_menu',),
        'Restricted observed functional singleton/conflict head-only branch. Missing-head conditional fallback outside packaged scope (may raise missing module), not semantic refusal. Prefer full fast ladder for general calls.',actual,head_only)
    add('observed_sufficient_direct',('observed_sufficient',),
        'All explicit direct observed-sufficient modes incl slot/catalog/view/legacy benchmark controls and missing-head conditional ladder; not full public menu.')
    add('observed_cutset_direct',('observed_cutset',),'Explicit finite cutset/residual width2 count, optional exact grouped conditions and finite expansion, no automatic cutset selection.')
    add('observed_distinct_sources_direct',('observed_distinct_sources',),'Explicit selected observed pattern distinct source-label assignment / Hall deficit, not empirical independence.')
    add('observed_source_capacity_direct',('observed_source_capacity',),'Independent maximum distinct source-label capacity via matching and vertex cover, not empirical HKB support.')
    add('hypothetical_conflicts_direct',('hypothetical_conflicts',),'Explicit complete finite incompatible proposal antichain, direct observed/conditional distinction, no global UNSAT.')
    add('hypothetical_joint_prune_direct',('hypothetical_conflict_prune',),'Optional same-current-call complete conflict/completion diagnostic, no actions or cached authority.')
    add('regular_goal_overlays_direct',('regular_goal_overlays',),'Explicit finite typed singleton/pair multi-goal completion membership/witness, exact current closure, no full possible-world/minimal-family or HKB write.')
    add('regular_insertion_impact_direct',('regular_insertion_impact',),'Prospective upper diagnostic on ONE externally supplied positive insertion, demand keys and fit invalidation not predicted gain.')
    add('g94_external_diagnostic_source',('g94_detached_probe',),'Optional external pinned G94 diagnostic only (actual current source externally loaded). No HKB identity, stock/native or execution authority.',
        ['exact separately pinned external Orange G94 source64 incl original author fixture; no vendoring; existing isolated G94 external replay required'])
    p['public_dispatch_full']['scope']='Public explicit menu includes GY36 grouped cutset/source allocation/goal overlay, GY34 observed-sufficient/conflicts and GY31 capped stream. Direct planner/insertion/lifecycle/typed VOI/external G94 separate, no default activation.'
    return p

def inventory(repo,commit,tree,manifest,g105manifest,g105results,remote=None):
    assert commit==COMMIT and tree==TREE and git(repo,'rev-parse',commit+'^{tree}').decode().strip()==tree
    base.source_data=source_data;base.specs=specs
    x=base.inventory(repo,commit,None,manifest)
    raw=git(repo,'show',commit+':'+PREFIX+'/U16_FROZEN_SWITCH_POLICY.json');assert len(raw)==2776 and sha(raw)==gy33.POLICY_SHA
    x['frozen_policy']={'path':PREFIX+'/U16_FROZEN_SWITCH_POLICY.json','sha256':sha(raw),'blob':blob(raw),'bytes':len(raw)}
    x['portable_source_pins']=gy33.SOURCE_FIXED
    x['previous_gy33_pin']={'remote':GY33_REMOTE,'tree':GY33_TREE}
    x['profile_version']='GY36 exact immutable local tree; no remote claim until independently verified'
    x['remote_same_tree_claim_external']=remote
    m=Path(g105manifest).read_bytes();r=Path(g105results).read_bytes();assert sha(m)==G105_MANIFEST_SHA and sha(r)==G105_RESULTS_SHA
    g=json.loads(m);scores=json.loads(r)
    assert len(g['files'])==73 and scores['tests_run']==2 and scores['success']
    x['external_g105_separate_profile']=dict(remote_commit=g['remote_commit'],tree=g['tree'],source_count=len(g['files']),source_bytes=sum(z['bytes'] for z in g['files']),
          source_manifest_sha256=sha(m),independent_results_sha256=sha(r),scope='Separate exact external Orange actual source diagnostic FIT/selection/calibration; no Yellow package import, U16 or native execution. Not counted into GOA internal source union.',source_blobs=g['files'])
    return x

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--commit',default=COMMIT);p.add_argument('--tree',default=TREE);p.add_argument('--remote');p.add_argument('--manifest',required=True);p.add_argument('--g105-manifest',required=True);p.add_argument('--g105-results',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    x=inventory(a.repo,a.commit,a.tree,a.manifest,a.g105_manifest,a.g105_results,a.remote);Path(a.output).write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True))
    for k,v in x['profiles'].items():print(k,len(v['eager_modules']),v['module_count'],v['source_bytes'],v['lazy_only'])
if __name__=='__main__':main()
