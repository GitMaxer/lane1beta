#!/usr/bin/env python3
"""Actual DHT/PPR recall + native CA3 continuation with attested time routing.

Synthetic fact families with intentionally colliding addresses and explicit
version/time labels. This probes existing native evidence, not free speech
or semantic-key extraction. No G3/master/checkpoint or corpus is accessed.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.memory import EpisodeVersion
from ziwago.research.versioned_routes import NativeVersionRoute,capture_native_version_binding
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def run(seeds=(42,43,44,45,46),families=8):
    if type(families) is not int or not 1<=families<=16: raise ValueError('bounded fixture family count required')
    rows=[]
    for seed in seeds:
        d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=64,seed=seed)
        h=d.episodic;g=torch.Generator().manual_seed(seed)
        fixtures=[]
        for family in range(families):
            ec=torch.randn(1,32,generator=g)
            q=(torch.rand(64,generator=g)>.5).float()
            dg=h.dg_code(ec,track_usage=False);ctx=torch.zeros(32)
            h.reset_ca3_sequence();h.ca3_store(q);h.ca3_store(q)
            key=(f'fixture-entity-{family}','directed_relation','fixture_scope')
            versions=[];bindings=[];expected=[]
            for version in range(3):
                # Half of the families include A->B->A; owner identity remains distinct.
                token=100+family*3+(0 if family%2==0 and version==2 else version)
                source=hashlib.sha256(f'{seed}:{family}:{version}'.encode()).hexdigest()
                chronology={'source_sha256':source,'trajectory_id':'observed-fixture','step':0,
                            'tick':family*3+version,'previous_tick':None}
                assert d.store_episode(ec,dg,q[None],.1,.1,context=ctx,
                    language_payload={'query':q,'target_ids':[token],
                                      'query_ca3_prediction':q,'key':f'{family}:{version}'},
                    chronology=chronology)
                eid=h.episodes[-1][5]['dht_episode_id']
                row=EpisodeVersion(key,f'{family}:v{version}',str(eid),source,version,None,
                                   version+1,None if version==0 else f'{family}:v{version-1}')
                versions.append(row);bindings.append(capture_native_version_binding(h,row));expected.append(token)
            assert len({h.vsa_dht.episode_slot_codes[int(r.episode_id)] for r in versions})==1
            fixtures.append((family,ec,q,dg,NativeVersionRoute(tuple(versions),tuple(bindings),key,2,3),expected))
        for family,ec,q,dg,route,expected in fixtures:
            rec=SimpleNamespace(**d.verify(ec,dg=dg,ca3=q[None]))
            before=data_sha256(export_runtime_tree(d))
            for world,known,version in [(0,3,0),(2,1,0),(2,2,1),(2,3,2),(2,0,None)]:
                selected=replace(route,valid_at=world,known_at=known)
                normal,_,normal_diag=d.language_evidence(rec,q,[],return_diagnostics=True)
                gated,_,diag=d.language_evidence(rec,q,[],return_diagnostics=True,research_version_route=selected)
                target=expected[version] if version is not None else None
                eid=int(route.versions[version].episode_id) if version is not None else None
                def sources(diag):
                    return sorted({r['dht_episode_id'] for r in diag['episode_comparisons'] if r['status']=='positive'})
                normal_ids,gated_ids=sources(normal_diag),sources(diag)
                report=diag['research_version_route']
                assert set(gated_ids)<=set(normal_ids)
                assert all(gated[t]==normal[t] for t in gated)
                assert report['injected_episode_ids']==()
                rows.append({'seed':seed,'family':family,'valid_at':world,'known_at':known,
                    'native_version_recalled':eid in rec.recalled_episode_ids if eid is not None else False,
                    'expected_version_available':eid in normal_ids if eid is not None else False,
                    'baseline_expected_vote':target in normal if target is not None else False,
                    'gated_expected_vote':target in gated if target is not None else False,
                    'baseline_other_owner_count':len([i for i in normal_ids if i!=eid]),
                    'gated_other_owner_count':len([i for i in gated_ids if i!=eid]),
                    'baseline_unique_expected':bool(target is not None and set(normal)=={target} and normal_ids==[eid]),
                    'gated_unique_expected':bool(target is not None and set(gated)=={target} and gated_ids==[eid]),
                    'gate_status':report['status'],'gated_votes':len(gated)})
            assert data_sha256(export_runtime_tree(d))==before
    return {'schema':'ziwago.research.native_version_routes.fixture.v1','seeds':list(seeds),'families':families,
            'rows':rows,'release_permitted':False,
            'claim':'attested native DHT recall scope filter + continuation evidence, not free speech'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--families',type=int,default=8)
    args=parser.parse_args();torch.set_num_threads(1)
    result=run(families=args.families)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f"rows={len(result['rows'])} release_permitted=false")
    return 0
if __name__=='__main__': raise SystemExit(main())
