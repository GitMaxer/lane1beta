"""N20 exact latest HKB-U16/Yellow API schema + refusal, no native ticks.

External exact files supplied from authorized Git objects, not vendored into
Orange. Use actual immutable Map constructors/direct observed row only, no
graph dispatch or proof solver. Controlled explicit Map fixture labels match
Orange query labels intentionally; no shared source identity fabricated.
"""
from dataclasses import asdict,replace,fields
from pathlib import Path
from hashlib import sha256
import importlib,importlib.util,types,sys,json,os
from experiments.knowledge_core_unification.goa_orange_native_authority_gap.witness import setup_external,refused
from experiments.knowledge_core_unification.hkb.contract import LABELS
from experiments.knowledge_core_unification.goa_orange_native_current_compatibility.diagnostic import GeometryObservationSession
from experiments.knowledge_core_unification.goa_orange_native_current_compatibility.witness import spec_for
from .matrix import MapRowSession,audit_current,refuse_native_claim

YELLOW_HEAD='e44cf9e120fa9cc1e591611a2cce218d6c2dfc18'
U16_HEAD='8cfbb195f8884e46a73074b7478d3adc4c03ca13'
U16_CORE_SHA='68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998'
YELLOW_FILES={'stock_role_transport.py': 'b44b4dfdda14d9f4a119f7b5f1d2d689866a2edf5098623e7efddcee60ac376b', 'hkb_direct.py': '5e31b400641b64c10db07e7d855c5fe817091e2802e89815e1f578c7a0da9a07', 'observed_source_contract.py': 'dd95466f440e7bb3b8046750b8ecc9e7b10c751df53a68984af3488fe45a3c25', 'recursive_reasoning.py': 'e010356f5d4ae3d35fd651cef8219ebea3f4ccaad95243e4cfbe2a2dc57f198c', 'extraction.py': 'fbf8af39fa0c4ed95328c00301e2fbc407036f51233daa60997c52c150eb7a83', 'law_catalog.py': '3034553aee6fd2bb387917620fd68ded23cb9e4f68e893b8f8a56db10fb5d361', 'slot_signatures.py': 'a241ec1b9365ff48418dee69d7007e4c0c431f18bde012fe93e0c3f444f7a155', 'goa_native.py': '33e895e7b163e22a79c90b7524894bd913adc20118b003c513c54273db168027', 'nested_handoff.py': 'c61be0ffc036a9fb4296fcc7d43239f1e902ce7ea8396c4dd28fc43e10d51022', 'recursive_source_association.py': '7596d00a0b75385b2530e157169035101d5a288bd3dc0e3913b21ff49d2b39e5', 'linear_recursive.py': '9d432f747b13521de9fbbbd4371d6baa23245e09c67394c71576312491483a98', 'recursive_handoff.py': 'ea6246d096ffc90631a7c1dac5cae4bdc88ae10ea3da486bf95c1bfe0e1a7bb8', 'left_regular.py': 'f54d1088bda9423b8970448b17fc97b5d8bf1e37df3370f3d49651f52cc2cd45', 'proofs.py': '8938cc2fe2ed7228e14c5a84be68e20a66b9809a6c358f5b7a95ead11c49a4ce', 'live_cut_guard.py': 'b19c2c1b1c24370a486d53c632a8ed72f99092d376d77cfe1c62291b4daef614', 'regular_recursive.py': 'c6ec38a8af2b03eb0c569c31c8481e04fcf4452119e63b8f602e5adb3271b5e3', 'physical_window_sidecar.py': '2cd89694a03cc5151064ba13c22e627cfc50a5c0f40ac1b057075aaf40c9e9a8', 'nested_reasoning.py': 'bfbc9dfcf38af66c844b9095e64610279536972378297ee4a4494de8d3673cb1'}


def load(hkb_core,yellow_dir):
    p=Path(hkb_core);assert sha256(p.read_bytes()).hexdigest()==U16_CORE_SHA,'actual HKB-U16 core pin differs'
    name='n20_actual_u16_core';spec=importlib.util.spec_from_file_location(name,p);core=importlib.util.module_from_spec(spec);sys.modules[name]=core;spec.loader.exec_module(core)
    folder=Path(yellow_dir);name='n20_latest_yellow_schema';package=types.ModuleType(name);package.__path__=[str(folder)];sys.modules[name]=package
    for p,want in YELLOW_FILES.items():assert sha256((folder/p).read_bytes()).hexdigest()==want,'pinned Yellow source drift'
    modules={k:importlib.import_module(name+'.'+k)for k in('goa_native','observed_source_contract','recursive_source_association','physical_window_sidecar','nested_handoff')}
    return core,modules


def pin_for(y,world,scope,key):
    r=world.records[key];role=world.schema[r.role]
    return y.FactPin(r.key,r.subject,r.role,r.obj,r.scope,r.source,world.version,1,'observation',role.functional,world.scope_versions[scope])


def run_pair(core,modules,seed):
    y=modules['goa_native'];source=modules['observed_source_contract'];rec=modules['recursive_source_association'];phys=modules['physical_window_sidecar']
    # Actual U16 immutable Map API, controlled observed rows. Similar names
    # are deliberately NOT an assertion of a shared sensor/native event.
    row=core.Fact('map-observation-0','north','held-0','sense','sensor','red')
    other=core.Fact('map-observation-1','north','held-1','sense','sensor','blue')
    w=core.Map({'held-0':'agent','held-1':'agent','sensor':'patient'},(core.Role('sense','agent','patient'),core.Role('alternative','agent','patient')),(row,other))
    snapshot=y.SnapshotPin('measurement',w.version,'north',w.scope_versions['north']);p=pin_for(y,w,'north',row.key)
    ms=MapRowSession(core,y,w,snapshot,p);mrow=ms.observation
    body,m,states,a,b,qa,qb=setup_external(seed);labels=tuple(LABELS[k]for k in sorted(states[a]));spec=spec_for(qa,labels);g=GeometryObservationSession(m,qa,spec);o=g.observation
    args=dict(world=w,snapshot=snapshot,fact_pin=p,geometry=g,geometry_obs=o,memory=m,qualified=qa,spec=spec)
    matrix=audit_current(ms,mrow,**args);assert matrix.status=='separate_current_observations_no_production_association'
    # Actual names match in this explicit adversarial fixture: owner label,
    # context label, predicate and directed subject/target. They are still
    # different evidence systems and there is no source association producer.
    assert snapshot.owner==o.owner and row.scope==o.address[1]and row.role==o.address[3]and row.subject==o.address[5]and row.obj==o.identity
    fail={}
    fail['no_native_claim_from_separate_rows']=refused(lambda:refuse_native_claim(matrix))
    clone=core.Map.load(w.dump());assert clone is not w and clone.version==w.version and clone.scope_versions==w.scope_versions
    fail['same_content_map_clone']=refused(lambda:audit_current(ms,mrow,**(args|dict(world=clone))))
    changed=w.revise(retract=(row.key,),add=(replace(row,source='green'),));assert changed.version!=w.version
    aba=changed.revise(retract=(row.key,),add=(row,));assert aba.version==w.version and aba.scope_versions==w.scope_versions and aba is not w
    fail['map_aba_same_digest_other_object']=refused(lambda:audit_current(ms,mrow,**(args|dict(world=aba))))
    fail['new_map_old_snapshot']=refused(lambda:MapRowSession(core,y,changed,snapshot,p))
    fail['current_role_substitution']=refused(lambda:MapRowSession(core,y,w,snapshot,replace(p,predicate='alternative')))
    fail['current_source_group_substitution']=refused(lambda:MapRowSession(core,y,w,snapshot,replace(p,source='green')))
    fail['snapshot_scope_substitution']=refused(lambda:MapRowSession(core,y,w,replace(snapshot,scope_version='other-scope-version'),p))
    fail['detached_equal_map_observation']=refused(lambda:ms.validate(replace(mrow),w,snapshot,p))
    removed=w.revise(retract=(row.key,));rs=y.SnapshotPin('measurement',removed.version,'north',removed.scope_versions['north'])
    fail['retracted_row_fresh_version_label']=refused(lambda:MapRowSession(core,y,removed,rs,replace(p,version=rs.generation,scope_version=rs.scope_version)))
    cs=y.SnapshotPin('measurement',changed.version,'north',changed.scope_versions['north']);cp=pin_for(y,changed,'north',row.key);cms=MapRowSession(core,y,changed,cs,cp)
    new=audit_current(cms,cms.observation,**(args|dict(world=changed,snapshot=cs,fact_pin=cp)));assert new.map_observed_row.fact_pin!=matrix.map_observed_row.fact_pin and new.orange_pins==matrix.orange_pins and not new.source_identity_joined
    # Actual latest Yellow entrypoints reject absent production acquisition
    # and physical cut/stock owner. No fake Event, Page, lane or callback.
    fail['yellow_observed_source_claim_missing']=refused(lambda:source.verify_observed_source(world=w,snapshot=snapshot,expected_fact=p,expected_group=row.source,claim=None,native_owner=None,bank=None,lease=None,activation=None,binding=None,cut_tick=0,authenticate=None))
    fail['yellow_recursive_association_missing_producer']=refused(lambda:rec.RecursiveSourceGuard(read_batch=None,authenticate_acquisition=None,authority=None,clock=None,owner=None,bank=None,view=None))
    fail['yellow_physical_sidecar_missing_current_cut']=refused(lambda:phys.PhysicalWindowSidecar(owner=None,bank=None,view=None,lease=None,cut=None,qualify_cut=None,authenticate_frame=None))
    return dict(seed=seed,matrix=asdict(matrix),map_after_source_revision=asdict(new),label_coincidence_only=True,actual_u16_map_type=type(w).__name__,same_content_clone_version_equal=True,aba_version_equal=True,refusals=fail,native_ticks=0,graph_search_calls=0)


def run(hkb_core,yellow_dir):
    core,modules=load(hkb_core,yellow_dir);rows=[run_pair(core,modules,s)for s in(28461,28463)]
    y=modules['goa_native'];source=modules['observed_source_contract'];rec=modules['recursive_source_association'];phys=modules['physical_window_sidecar'];dag=modules['nested_handoff']
    classes=[core.Map,core.Fact,core.Role,y.SnapshotPin,y.FactPin,y.NativeBinding,dag.DAGSource,source.ObservedSourceClaim,source.VerifiedObservedSource,rec.RecursiveAssociationBatch,rec.RecursiveSourceAdmission,phys.PhysicalSessionCut,phys.CompletePhysicalAudit]
    schemas={c.__name__:[f.name for f in fields(c)]for c in classes}
    return dict(yellow_head=YELLOW_HEAD,hkb_ultimate_head=U16_HEAD,schemas=schemas,rows=rows,native_ticks=0,graph_search_calls=0,production_association_permitted=False,execution_permitted=False)


if __name__=='__main__':print(json.dumps(run(os.environ['N20_HKB_CORE'],os.environ['N20_YELLOW_SOURCE']),allow_nan=False))
