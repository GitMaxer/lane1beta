"""Recompute exact GY33 source-only profiles. No branch worktree or activation."""
import argparse,json,sys
from pathlib import Path
import profile_inventory_gy28 as prior
from profile_inventory_gy28 import PREFIX,PKG,BASE,CORE_SHA,CHESS_SHA,HKB_PIN,sha,blob,git,analyzer,source_bytes

# Historical GY28 snapshot is preserved, not redefined.
GY28_REMOTE='2aa4e4987254cce932882621babfef59ab1792f5'
GY28_TREE='dfa276b3d4298932a3c1f6bde9918bd0fc722e21'
SOURCE_FIXED={
 'typed_voi_advisory':'d0cc7600cc740428882eca9304ad9ec62a7288a60332c83a4a11a1bfb9867596',
 'fixture_voi_action_menu':'5df0128c0a79f2170aa7da017ec9dfdd57620e676c959f269ae01e267d24c0a3',
 'frozen_voi_zero_filter_shadow_portable':'3a83c369c5ab59f2b51cf685a1321268118a34b590448ba16768cb7ab6f0158b',
 'frozen_voi_zero_filter_shadow_guard_portable':'bb4d5d0604c42e5e7a2969decd1b80ba75afa3179e232cc91ef0114aaff33cc5',
}
POLICY_SHA='13381e3ff69c98353e409d468889f6c9bee0a25f13d75edd098275b9f513703b'
PROFILE_BASE=prior.specs
def source_data(repo,commit,overlay):
    assert not overlay
    old=analyzer(repo)
    data,tree=old.files_at(repo,commit)
    assert all(sha(data[k])==v for k,v in SOURCE_FIXED.items()),'explicit new adapter sources differ; requalify'
    return old,data,tree

def specs(old,streaming):
    assert streaming
    p=PROFILE_BASE(old,streaming)
    actual=['actual pinned U16 HKB core Map/read; caller explicit current typed declared scope and finite domains, no HKB write']
    exbyte=(('large_cardinality_admission','view_digest_byte_limit','_validate_optional_byte_limit'),('large_cardinality_admission','view_digest_byte_limit','read_large_cardinality.finish'))
    for tag in ('large_cardinality_legacy_direct','public_dispatch_legacy_only'):
        p[tag]['exclusions']+=exbyte
        p[tag]['scope']+=' Byte-capped intent construction is outside this profile.'
    p['large_cardinality_stream_direct']['exclusions']=exbyte
    p['large_cardinality_stream_direct']['scope']+=' Uncapped streaming only; optional serialized byte limit outside this profile.'
    def add(name,roots,scope,external=actual,exclusions=()):
        p[name]=dict(roots=tuple(roots),scope=scope,external_contracts=external,table=(),exclusions=tuple(exclusions))
    add('large_cardinality_byte_limit_direct',('large_cardinality_admission',),'Explicit streaming with optional exact canonical UTF-8 byte limit. Not Map, query heap, CPU, scalar work or ATP limit.')
    add('observed_conjunctive_direct',('observed_conjunctive',),'Bounded observed pattern enumeration under explicit current finite typed domain; no negative/global completeness/identity.')
    add('observed_factorized_direct',('observed_factorized',),'Explicit finite path/cycle count, optional complete factor blocks/expansion; exact support-key qualification; no logical or native claim.')
    add('observed_treewidth_direct',('observed_treewidth',),'Explicit caller order width<=2 and independently replayed count/decomposition; optional table and expansion; no automatic policy.')
    add('observed_order_planner_direct',('observed_order_planner',),'Explicit caller any_width2_order authorization, bounded detached structural ordering/arc filter and optional count. Not public dispatch, measured CPU or epistemic authority.')
    add('finite_hypothetical_direct',('regular_hypothetical',),'Explicit finite declared proposal universe and exact completion family. Not all possible worlds or observation, no writes.')
    add('hypothetical_lifecycle_direct',('hypothetical_lifecycle',),'Explicit old/current HKB snapshots and prior exact hypothetical receipt; external actual revision and caller reissue only; no GOA memory/write.')
    add('frozen_shadow_guard_direct',('frozen_voi_shadow_guard',),'Detached frozen feature recommendation, bounded length and SHA-256 before read/delegate; no actual HKB proof or authority.',
        ['exact published 2776-byte frozen policy; caller aggregate features not independently qualified; no HKB required'])
    add('frozen_filtered_portable_direct',('frozen_voi_zero_filter_shadow_guard_portable',),'Portable hard-zero advisory filter, using same frozen bytes and class within package; external complete proof required; no standalone alias.',
        ['exact published 2776-byte frozen policy; caller aggregate features and hard-zero bound untrusted; no HKB required'])
    add('fixture_voi_menu_issuer_direct',('fixture_voi_action_menu',),'Actual typed external fixture availability sanitized into bounded menu with live weak-issued identity; no provider execution or source authority.',
        actual+['independent external fixture provider Map; no production provider authorization'])
    add('typed_voi_advisory_direct',('typed_voi_advisory',),'Explicit current three-query typed fixture advisory, exact narrow two guarded length2 functional grammar, separate issued sanitized fixture menu, actual current demand replay; no HKB write/provider execution/native/production.',
        actual+['independent fixture issuer/current Map, caller-declared laws+catalog, exact published 2776-byte frozen policy; not original author Law issuance or real provider authority'])
    p['public_dispatch_full']['scope']='Public explicit menu includes GY31 capped stream, hypothetical, factorized and GY33 width2. Direct planner, lifecycle and learned typed advisory separate; no automatic/default admission.'
    return p

def inventory(repo,commit,tree,manifest,remote=None):
    assert git(repo,'rev-parse',commit+'^{tree}').decode().strip()==tree
    if remote:
        # Remote SHA may map to identical local tree but absent object.
        # Parent separately verifies published ref/tree; this script never
        # claims remote verification based on a caller's string.
        assert len(remote)==40
    prior.source_data=source_data;prior.specs=specs
    x=prior.inventory(repo,commit,None,manifest)
    x['previous_gy28_pin']={'remote':GY28_REMOTE,'tree':GY28_TREE}
    x['remote_same_tree_claim_external']=remote
    x['profile_version']='GY33 exact local git-tree source, external remote ref not independently checked by script'
    raw=git(repo,'show',commit+':'+PREFIX+'/U16_FROZEN_SWITCH_POLICY.json')
    assert len(raw)==2776 and sha(raw)==POLICY_SHA
    x['frozen_policy']={'path':PREFIX+'/U16_FROZEN_SWITCH_POLICY.json','sha256':sha(raw),'blob':blob(raw),'bytes':len(raw)}
    x['portable_source_pins']=SOURCE_FIXED
    return x

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--commit',required=True);p.add_argument('--tree',required=True);p.add_argument('--remote');p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    x=inventory(a.repo,a.commit,a.tree,a.manifest,a.remote);Path(a.output).write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True))
    for k,v in x['profiles'].items():print(k,len(v['eager_modules']),v['module_count'],v['source_bytes'],v['lazy_only'],sorted({e['target'] for e in v['external_imports']}))
if __name__=='__main__':main()
