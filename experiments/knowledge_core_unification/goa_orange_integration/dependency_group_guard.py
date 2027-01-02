"""Read-only additional refusal for explicitly dependent source groups."""
from dataclasses import dataclass,field
from hashlib import sha256
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query,encode

@dataclass(frozen=True)
class DependencyGuardResult:
    namespace:str
    query_sha:str
    frame_sha:str|None
    source_status:str
    status:str
    actual_groups:tuple
    declared_clusters:tuple
    policy_sha:str
    binding_sha:str|None
    source_calls:int
    source_authenticated:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def guard_current_dependencies(body,*,namespace,packet,dependency_map,min_declared_clusters=2):
    if type(body)is not KnowledgeBody or type(namespace)is not str or type(packet)is not bytes or len(packet)>1<<20:raise ValueError('bounded current dependency query')
    if type(min_declared_clusters)is not int or not 1<=min_declared_clusters<=32 or type(dependency_map)is not tuple or len(dependency_map)>256:raise ValueError('bounded explicit dependency policy')
    if any(type(x)is not tuple or len(x)!=2 or any(type(v)is not str or not 1<=len(v)<=128 for v in x)for x in dependency_map)or len({x[0]for x in dependency_map})!=len(dependency_map):raise ValueError('one explicit cluster per source group')
    mapping=dict(dependency_map);q=Query.parse(packet);wire=q.wire();query_sha=sha256(wire).hexdigest()
    policy=sha256(encode(dict(version='goa.declared-dependency.v1',mapping=tuple(sorted(dependency_map)),minimum=min_declared_clusters))).hexdigest()
    if body._owner.namespace!=namespace:return DependencyGuardResult(namespace,query_sha,None,'unread','foreign_namespace',(),(),policy,None,0)
    frame=body.read(wire);f=sha256(frame.wire()).hexdigest();groups=tuple(sorted(set(frame.groups)))
    # Policy only strengthens refusal; never turns a nonobserved frame into
    # an authority, and declared dependency separation is not authenticated.
    clusters=tuple(sorted({mapping[g]for g in groups if g in mapping}))
    if frame.query_sha!=query_sha or frame.status!='observed':status='source_'+frame.status
    elif any(g not in mapping for g in groups):status='dependency_mapping_incomplete'
    elif len(clusters)<min_declared_clusters:status='dependent_support_refused'
    else:status='declared_support_boundary_only'
    bind=sha256(encode(dict(version='goa.dependency-guard-result.v1',namespace=namespace,query=query_sha,frame=f,policy=policy,groups=groups,clusters=clusters,status=status))).hexdigest()
    return DependencyGuardResult(namespace,query_sha,f,frame.status,status,groups,clusters,policy,bind,1)

def verify_dependency_guard(body,*,receipt,**request):
    if type(receipt)is not DependencyGuardResult:return None
    now=guard_current_dependencies(body,**request)
    return now if now==receipt else None
