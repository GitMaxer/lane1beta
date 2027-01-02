"""Read-only actual pinned Yellow schema fixture plus actual Orange HKB.

Yellow source files supplied externally from git show, not vendored/modified.
Only stock Yellow dataclass constructors and its lookup-only fixture Map; no
extractor, dispatch, theorem prover, graph expansion or geometry resolver.
The declared proof key is synthetic fixture metadata, not proof replay.
"""
from dataclasses import asdict,replace
from hashlib import sha256
from pathlib import Path
import importlib,os,sys,types,json
from experiments.knowledge_core_unification.goa_orange_native_authority_gap.witness import setup_external,refused
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from .audit import audit_explicit,refuse_target_generation

YELLOW_PIN='b7425802ec61d9bb837085cf85cdb4022ee29adc'
YELLOW_FILES={'goa_native.py': '33e895e7b163e22a79c90b7524894bd913adc20118b003c513c54273db168027', 'extraction.py': 'fbf8af39fa0c4ed95328c00301e2fbc407036f51233daa60997c52c150eb7a83', 'test_extraction.py': '0161a76ddbfce8def9fd6045463a43189c36b83c79b06a03e6e03fa386279dd6'}


def load_yellow(path):
    p=Path(path);name='n16_pinned_yellow_schema';package=types.ModuleType(name);package.__path__=[str(p)];sys.modules[name]=package
    for key,want in YELLOW_FILES.items():
        data=(p/key).read_bytes();assert sha256(data).hexdigest()==want,'pinned Yellow source drift'
    return importlib.import_module(name+'.goa_native'),importlib.import_module(name+'.test_extraction')


def run_pair(native,fixtures,seed):
    # Separate explicit Yellow fixture inventory. No mapping between these
    # opaque graph rows and Orange HKB sensor observations is fabricated.
    Role,Fact,Map=fixtures.Role,fixtures.Fact,fixtures.FixtureMap
    world=Map({'a':'T','b':'T','c':'T','g':'T'},(Role('p','T','T'),Role('q','T','T'),Role('guard','T','T')),(Fact('p0','ctx','a','p','b','group-0'),Fact('p1','ctx','a','p','b','group-1'),Fact('q0','ctx','b','q','c','group-2'),Fact('g0','ctx','a','guard','g','group-guard')))
    get_snapshot=lambda:native.SnapshotPin('yellow-fixture-owner',world.version,'ctx',world.scope_versions['ctx'])
    calls=[]
    def get_fact(key):
        calls.append(key);row=world.records.get(key)
        if row is None:return None
        role=world.schema.get(row.role)
        if role is None or row.origin!='observation' or not row.scope=='ctx':return None
        return native.FactPin(row.key,row.subject,row.role,row.obj,row.scope,row.source,world.version,1,'observation',role.functional,world.scope_versions[row.scope])
    cue=native.cue_bytes((1.,-.25)+(0.,)*62);proof=sha256(b'N16 explicit fixture declared proof identifier only').hexdigest()
    direct=native.Request(get_snapshot(),cue,'schema-only','fact',.1,(get_fact('p0'),get_fact('p1')),proof)
    derived=native.Request(get_snapshot(),cue,'schema-only','derived',.1,(get_fact('p0'),get_fact('p1'),get_fact('q0')),proof,(get_fact('g0'),))
    body,m,states,a,b,qa,qb=setup_external(seed);packet=_probe(qa.address).wire();bounds=lambda **kw:dict(get_snapshot=get_snapshot,get_fact=get_fact,memory=m,qualified=qa,packet=packet)|kw
    calls.clear();d=audit_explicit(direct,**bounds());sequence=tuple(calls);assert sequence==('p0','p1')*2
    calls.clear();z=audit_explicit(derived,**bounds());path_sequence=tuple(calls);assert path_sequence==('p0','p1','q0','g0')*2
    assert not world.calls and d.status==z.status=='unbound_cross_authority'and not d.source_identity_joined and not z.execution_permitted
    fail={}
    fail['target_generation']=refused(lambda:refuse_target_generation(z))
    # Current Yellow snapshot/row conflicts or revision without any Orange
    # relation re-interpretation. Restore fixture direct values after each.
    old=world.version;world.version='fixture-v2';fail['yellow_generation']=refused(lambda:audit_explicit(direct,**bounds()));world.version=old
    old=world.scope_versions['ctx'];world.scope_versions['ctx']='scope-v2';fail['yellow_scope']=refused(lambda:audit_explicit(direct,**bounds()));world.scope_versions['ctx']=old
    old=world.records['p0'];world.records['p0']=replace(old,source='other-group');fail['yellow_source_change_same_generation']=refused(lambda:audit_explicit(direct,**bounds()));world.records['p0']=replace(old,role='q');fail['yellow_role_change_same_generation']=refused(lambda:audit_explicit(direct,**bounds()));world.records['p0']=old
    fail['different_orange_packet']=refused(lambda:audit_explicit(direct,**bounds(packet=_probe(qb.address).wire())))
    wrong=list(qa.address);wrong[4],wrong[6]=wrong[6],wrong[4];fail['orange_role_direction']=refused(lambda:audit_explicit(direct,**bounds(packet=_probe(tuple(wrong)).wire())))
    wrong=list(qa.address);wrong[2]+=1;fail['orange_wrong_time']=refused(lambda:audit_explicit(direct,**bounds(packet=_probe(tuple(wrong)).wire())))
    wrong=list(qa.address);wrong[0]='other';fail['orange_wrong_scope']=refused(lambda:audit_explicit(direct,**bounds(packet=_probe(tuple(wrong)).wire())))
    # Real external same-value proof revision invalidates old qualified packet;
    # new Orange direct observation remains independent of unchanged Yellow.
    record(body,'obs-'+a,a,states[a],revision=1);m2=m.refresh();q1=QualifiedPacket.issue(m2,qa.address)
    fail['orange_old_source_revision']=refused(lambda:audit_explicit(direct,**bounds()))
    fresh=audit_explicit(direct,**bounds(memory=m2,qualified=q1));assert fresh.yellow==d.yellow and fresh.orange.pins!=d.orange.pins and fresh.status=='unbound_cross_authority'
    assert not world.calls
    return dict(seed=seed,direct=asdict(d),derived=asdict(z),same_value_revision=asdict(fresh),direct_row_lookup_order=sequence,path_row_lookup_order=path_sequence,yellow_graph_lookup_count=len(world.calls),refusals=fail,fixture_proof_replayed=False)


def run(path):
    y,f=load_yellow(path);rows=[run_pair(y,f,seed)for seed in(28461,28463)]
    return dict(yellow_pin=YELLOW_PIN,rows=rows,graph_expansion_calls=0,native_ticks=0,execution_permitted=False,source_identity_joined=False)


if __name__=='__main__':print(json.dumps(run(os.environ['N16_YELLOW_SOURCE']),allow_nan=False))
