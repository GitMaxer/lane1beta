"""Exact GY39 immutable local source-only capability inventory (no activation)."""
import argparse,json
from pathlib import Path
import profile_inventory_gy28 as base
import profile_inventory_gy33 as gy33
import profile_inventory_gy36 as gy36
from profile_inventory_gy28 import PREFIX,PKG,sha,blob,git,analyzer,source_bytes

COMMIT='e8355c1b588d7a58bb4cbf8405e67c369ded9a33'
TREE='25405565e4ebf74985d1bcc7491f6cb0fda2d45b'
PREVIOUS_REMOTE='825972e486c8f8c46dba2d5e4ce6f4311184cac9'
PREVIOUS_TREE='e4255e003910695d0387a6cc887eade661c8605f'
COMPACT_PIN='fd4bde1415023d2b056e984b6cd18b9dcc6833ef28d4fb3503f75a4996d6ce96'
OUTLINE_PIN='bae7d5d1d25cc0e1c67214689c0a4da591d4f9df9fc068494a20b53b918f3cd8'
def source_data(repo,commit,overlay):
    assert not overlay and commit==COMMIT
    old=analyzer(repo);data,tree=old.files_at(repo,commit)
    assert sha(data['compact_transitive_outline'])==COMPACT_PIN and sha(data['transitive_witness_outline'])==OUTLINE_PIN
    return old,data,tree

def specs(old,streaming):
    p=gy36.specs(old,streaming)
    actual=['actual pinned U16 HKB core Map/read; caller explicit current typed declared scope and finite inventory; no HKB write']
    def add(name,roots,scope,external=actual,exclusions=()):
        p[name]=dict(roots=tuple(roots),scope=scope,external_contracts=external,table=(),exclusions=tuple(exclusions))
    # Issue/check only explicitly excludes heavy wrapper import. No global
    # owner scan can be implicit in fast/default observed path.
    add('canonical_lease_issue_only',('canonical_map_admission',),'Explicit O(owner) canonical integrity scan and bounded identity/lease check only; no observed wrapper, no HKB/source auth; trusted immutable local process required.',
        actual,(('canonical_map_admission','cognitive_menu','dispatch_admitted_observed'),('law_catalog','nested_reasoning','nested_from_catalog')))
    add('canonical_lease_admitted_dispatch',('canonical_map_admission',),'Explicit admitted observed graph/count/source wrapper with pre+final lease checks, calls existing full public menu; never fast/default, no other purposes; caller authorizes one owner-wide admission.')
    add('fact_only_direct',('fact_dispatch',),'Explicit observation-only complete declared catalog, competing law keys but no evaluation, query-local exact Fact/Role guard; not world integrity or negative proof.',
        actual,(('law_catalog','nested_reasoning','nested_from_catalog'),))
    add('observed_source_stability_direct',('observed_source_stability',),'Explicit finite source-label matching stability, alternating path evidence, not empirical source independence.')
    add('observed_source_resilience_direct',('observed_source_resilience',),'Explicit finite source group deletion resilience under exact current observations; not probability or source trust.')
    add('typed_voi_post_bound_direct',('typed_voi_post_bound',),'Explicit current exact narrow three-query post read bounded grammar; no provider action, artifact policy inference, law learning or native.')
    add('typed_voi_post_shared_direct',('typed_voi_post_shared',),'Explicit same-current shared catalog issue/selection for three independent current endpoint proofs; no copied facts/authority/provider action.')
    add('transitive_scc_direct',('transitive_copy_scc',),'Explicit current nonlinear copy-SCC closure and selected bounded witness; conditional declared law only, no empirical support.')
    add('transitive_copy_cone_direct',('transitive_copy_cone',),'Explicit current conservative query-forward proof cone and selected witness; independently verified actual conditional closure, no inferred facts.')
    add('transitive_shared_witness_direct',('transitive_shared_witness',),'Explicit selected root shared DAG and exact current all-selected-root replay; no physical chronology or source identity.')
    add('transitive_outline_verbose_direct',('transitive_witness_outline',),'Explicit current selected nonexecuting verbose outline, compact alternative excluded from packaged scope; no stock/source authority.',
        actual,(('transitive_witness_outline','compact_transitive_outline','_build_transitive_outline'),('transitive_witness_outline','compact_transitive_outline','_build_transitive_outline.out')))
    add('transitive_outline_compact_direct',('compact_transitive_outline',),'Explicit distinct compact non-executing selected SCC outline; exact independent semantic+canonical current replay; no source/candidate/native authority.')
    add('episodic_count_direct',('episodic_count',),'Explicit bounded detached count episode/plan reuse, current independently verified output required; no permanent knowledge cache.')
    add('projected_count_router_direct',('projected_count_router',),'Detached explicit projected count method selection; no automatic public routing or empirical confidence.')
    p['public_dispatch_full']['scope']='GY39 public explicit menu includes new transitive SCC/cone, observed source stability/resilience, local exact component guards. Canonical Map lease is separate explicit owner admission/wrapper; typed post-bound/shared and compact outline direct optional. No default graph/native activation.'
    return p

def inventory(repo,commit,tree,manifest,remote=None):
    assert commit==COMMIT and tree==TREE and git(repo,'rev-parse',commit+'^{tree}').decode().strip()==tree
    base.source_data=source_data;base.specs=specs
    x=base.inventory(repo,commit,None,manifest)
    raw=git(repo,'show',commit+':'+PREFIX+'/U16_FROZEN_SWITCH_POLICY.json');assert len(raw)==2776 and sha(raw)==gy33.POLICY_SHA
    x['frozen_policy']={'path':PREFIX+'/U16_FROZEN_SWITCH_POLICY.json','sha256':sha(raw),'blob':blob(raw),'bytes':len(raw)}
    x['previous_gy36_pin']={'remote':PREVIOUS_REMOTE,'tree':PREVIOUS_TREE}
    x['profile_version']='GY39 exact immutable local tree; observed remote same-tree only if supplied and independently verified'
    if remote:assert git(repo,'rev-parse',remote+'^{tree}').decode().strip()==TREE
    x['remote_same_tree_claim_external']=remote
    x['compact_explicit_pin']={'compact_sha256':COMPACT_PIN,'shared_outline_sha256':OUTLINE_PIN}
    return x

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--commit',default=COMMIT);p.add_argument('--tree',default=TREE);p.add_argument('--remote');p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    x=inventory(a.repo,a.commit,a.tree,a.manifest,a.remote);Path(a.output).write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True))
    for k,v in x['profiles'].items():print(k,len(v['eager_modules']),v['module_count'],v['source_bytes'],v['lazy_only'])
if __name__=='__main__':main()
