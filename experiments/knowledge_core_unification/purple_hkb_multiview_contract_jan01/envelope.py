"""A bounded cross-colour exchange referencing one actual source cut.

Typed evidence kinds, distinct source reads / factor proposals / path
proposals / local law hypotheses, no conversion of score to probability,
candidate to fact, or observed event to speech/action authorization.
"""
import json
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode,decode,keys,require
from coordinator import Coordinator
from path_coordinator import PathCoordinator
from role_coordinator import RolePathCoordinator
from mixed import Mixed
from enrolled import Enrolled
from branched import Branched
MAX_WIRE=32<<20
VERSION='purple.hkb.cross-colour-envelope.v2'

def ref(path,kind,**v):
    return dict(kind=kind,evidence_path=path,source_authority=False,execution_permitted=False,**v)

def source_cut(x):
    st=x['source_state'];require(type(st)is list and len(st)==3 and type(st[0])is int,'exact carrier cut')
    return st

def normalized(body,expected_owner=None):
    """No externally asserted data is admitted by this function alone.
    Only issue/receive compare the whole proof against the actual authority.
    References avoid duplicating numeric source and proof arrays.
    """
    st=source_cut(body);require(body['source_authority'] is False and body['execution_permitted'] is False,'forbidden frame permission');blue=[];yellow=[];uncertain=[];owners=set()
    if expected_owner is not None:owners.add(expected_owner)
    for i,x in enumerate(body['source_reads']):
        b=x['binding'];f=x['body']['factual'];g=x['body']['geometry'];u=x['lanes']['uncertainty'];p=('source_reads',i)
        owners.add(b['owner']);require([b['source_epoch'],b['memory_generation'],b['source_directory']]==st,'read source cut differs')
        v=x['lanes']['blue'];require(g['status']!='recovered' or f['status']=='observed','unobserved recovered geometry')
        blue.append(ref(p+('lanes','blue'),'observed_geometry'if g['status']=='recovered'else'unavailable_geometry',origin='addressed_source',status=g['status'],ordinal_from_actual_source=(g['status']=='recovered')))
        yellow.append(ref(p+('lanes','yellow'),'addressed_source_reference',status=f['status'],answer=None,token_id=None,logit=None,physical_state=None))
        # A caller-supplied route confidence or categorical witness descriptor
        # is not an empirically calibrated posterior.
        uncertain.append(ref(p+('lanes','uncertainty'),'source_geometry_status',source_status=f['status'],geometry_status=g['status'],
            unknown_mask=u['unknown_mask'],conflict_mask=u['conflict_mask'],insufficient_mask=u['insufficient_mask'],probability=None))
    for i,x in enumerate(body['factor_resonances']):
        p=('factor_resonances',i);owners.add(x['owner']);require([x['epoch'],x['generation'],x['source_directory']]==st,'factor source cut differs')
        require(x['source_authority'] is False and x['execution_permitted'] is False and (x['status']=='candidate_only')==(x['candidate'] is not None),'factor candidate boundary')
        # A matched route's source geometry is a proposal proof, not a new
        # independently observed input or Blue sensor value.
        blue.append(ref(p+('source_read',),'candidate_associated_geometry_proof'if x['source_read']is not None else'unavailable_geometry',origin='factor_proposal',status=x['status'],ordinal_from_actual_source=False))
        yellow.append(ref(p,'factor_resonance',status=x['status'],candidate_reference=p+('candidate',)if x['candidate']is not None else None,answer=None,token_id=None,logit=None,physical_state=None))
        rank=x['exact_top_two']
        uncertain.append(ref(p,'factor_competition',status=x['status'],complete_product_count=x['total_products'],qualified_routes=x['qualified_routes'],
            score=rank.get('score')if rank else None,margin=rank.get('margin')if rank else None,probability=None))
    if body['domain_hypotheses']is not None:
        d=body['domain_hypotheses'];b=d['binding'];owners.add(b['owner']);require(d['source_authority']is False and d['execution_permitted']is False,'local law permission');require([b['source_epoch'],b['memory_generation'],b['source_directory']]==st,'law source cut differs')
        for i,x in enumerate(d['results']):
            p=('domain_hypotheses','results',i);r=x['result'];m=x['domain_model'];v=x['blue'];status=r['status']
            require(r['execution_permitted']is False and x['yellow']['source_authority']is False and v['source_authority']is False,'law boundary')
            require((status=='hypothesis')==(m is not None),'law capability attribution')
            require(status!='hypothesis' or (r['level']is None and v['ordinal']is None and v['confidence']is None),'hypothesis masquerades as observed ordinal/confidence')
            kind='hypothetical_geometry'if status=='hypothesis'else'observed_geometry'if status=='observed_fact'else'unavailable_geometry'
            blue.append(ref(p+('blue',),kind,origin='deep_law'if status=='hypothesis'else'current_target_read'if status=='observed_fact'else'unavailable',status=status,feature=r['feature'],ordinal_from_actual_source=status=='observed_fact'))
            yellow.append(ref(p+('yellow',),'deep_law_reference',status=status,answer=None,token_id=None,logit=None,physical_state=None))
            uncertain.append(ref(p,'law_calibration'if m else 'law_status',status=status,calibration_max=m['cal_max']if m else None,
                                 fit_count=m['fit_count']if m else None,calibration_count=m['cal_count']if m else None,
                                 residual_is_empirical_not_bound_on_future=True,probability=None))
    if body.get('optional_law_hypotheses')is not None:
        d=body['optional_law_hypotheses'];b=d['binding'];owners.add(b['owner']);require(d['source_authority']is False and d['execution_permitted']is False,'optional law permission');require([b['epoch'],b['generation'],b['source_directory']]==st,'optional law source cut differs')
        for i,x in enumerate(d['results']):
            p=('optional_law_hypotheses','results',i);r=x['result'];m=x['model'];v=x['blue'];status=r['status']
            require(r['feature']in (17,27,35) and r['execution_permitted']is False and x['yellow']['source_authority']is False and v['source_authority']is False,'optional feature boundary')
            require((status=='hypothesis')==(m is not None) and (status!='hypothesis' or (r['level']is None and v['ordinal']is None)),'optional hypothesis masquerades as observation')
            kind='hypothetical_geometry'if status=='hypothesis'else'observed_geometry'if status=='observed_fact'else'unavailable_geometry'
            blue.append(ref(p+('blue',),kind,origin='optional_feature_law'if status=='hypothesis'else'current_target_read'if status=='observed_fact'else'unavailable',status=status,feature=r['feature'],ordinal_from_actual_source=status=='observed_fact'))
            yellow.append(ref(p+('yellow',),'optional_feature_reference',status=status,feature=r['feature'],selected_context=x.get('selected_context'),answer=None,token_id=None,logit=None,physical_state=None))
            uncertain.append(ref(p,'optional_feature_calibration'if m else'optional_feature_status',status=status,feature=r['feature'],calibration_max=m['cal_max']if m else None,fit_count=m['fit_count']if m else None,calibration_count=m['cal_count']if m else None,residual_is_empirical_not_bound_on_future=True,probability=None))
    for i,x in enumerate(body.get('path_resonances',[])):
        p=('path_resonances',i);owners.add(x['owner']);require(x['state']==st and x['source_authority']is False and x['execution_permitted']is False,'path source cut or permission differs')
        r=x.get('result');status=r['status']if r else x['status'];count=r.get('count')if r else None
        # Distinct legal paths are never converted into one averaged geometry,
        # even if they reach exactly the same endpoint.
        endpoint=r.get('endpoint')if r and status=='candidate_only'else None
        require(status!='candidate_only' or (count==1 and endpoint is not None),'non-unique path cannot produce a unique candidate')
        blue.append(ref(p,'path_geometry_proof_reference',origin='path_proposal',status=status,ordinal_from_actual_source=False))
        yellow.append(ref(p,'path_resonance',status=status,candidate_endpoint=endpoint,answer=None,token_id=None,logit=None,physical_state=None))
        uncertain.append(ref(p,'path_competition',status=status,distinct_path_count=count,unresolved_count=len(x['unresolved'])if r else None,
            cycle_refusal_count=len(x['cycles'])if r else None,context_scope='object_and_directed_context_generic_over_semantic_roles',chart_time_is_occurrence_order=False,probability=None))
    for i,x in enumerate(body.get('role_path_resonances',[])):
        p=('role_path_resonances',i);require(x['state']==st and x['source_authority']is False and x['execution_permitted']is False,'role path source cut/permission')
        if 'owner'in x:owners.add(x['owner'])
        r=x.get('result');status=r['status']if r else x['status'];count=r.get('count')if r else None
        endpoint=r.get('endpoint')if r and status=='candidate_only'else None
        require(status!='candidate_only' or (count==1 and endpoint is not None),'nonunique role path cannot give unique candidate')
        blue.append(ref(p,'role_pair_path_geometry_proof_reference',origin='explicit_role_pair_path_proposal',status=status,ordinal_from_actual_source=False))
        yellow.append(ref(p,'role_pair_path_resonance',status=status,candidate_endpoint=endpoint,scope_evidence=p+('scope_roster',)if r else None,answer=None,token_id=None,logit=None,physical_state=None))
        uncertain.append(ref(p,'role_pair_path_competition',status=status,distinct_path_count=count,unresolved_count=len(x['unresolved'])if r else None,context_scope='object_direction_incoming_outgoing_semantic_pair',chart_time_is_occurrence_order=False,probability=None))
    require(len(owners)<=1,'cross-owner proof lanes')
    return dict(blue=blue,yellow=yellow,uncertainty=uncertain)

def namespace(owner):
    root=owner.root if type(owner)in (Mixed,Enrolled,Branched) else owner.core if type(owner)in(PathCoordinator,RolePathCoordinator) else owner
    return root.body.owner._owner.namespace

def issue(owner,reads,factors,laws,paths=(),optional=()):
    require(type(owner) in (Coordinator,PathCoordinator,RolePathCoordinator,Mixed,Enrolled,Branched) and type(paths)is tuple and type(optional)is tuple,'explicit owner adapter')
    st=owner.current_source()
    if type(owner)in(Mixed,Enrolled,Branched):raw=owner.exchange(reads,factors,laws,paths,optional)
    elif type(owner)in(PathCoordinator,RolePathCoordinator):require(paths and not optional,'typed path request');raw=owner.exchange(reads,factors,laws,paths)
    else:require(not paths and not optional,'non-path adapter');raw=owner.exchange(reads,factors,laws)
    require(len(raw)<=MAX_WIRE and owner.current_source()==st,'bounded current source proof')
    body=decode(raw,MAX_WIRE);require(source_cut(body)==list(st),'envelope source mismatch');name=namespace(owner);lanes=normalized(body,name)
    v=encode(dict(version=VERSION,binding_owner=name,binding_source_cut=st,evidence_sha256=sha256(raw).hexdigest(),body=body,lanes=lanes,source_authority=False,execution_permitted=False))
    require(len(v)<=MAX_WIRE and owner.current_source()==st,'bounded unchanged cut');return v

def receive(raw,owner,reads,factors,laws,paths=(),optional=()):
    # Caller supplies typed queries independently. No untrusted input is
    # interpreted as update/authorization or trusted parameter selection.
    try:
        require(type(owner)in (Coordinator,PathCoordinator,RolePathCoordinator,Mixed,Enrolled,Branched)and type(raw)is bytes and 0<len(raw)<=MAX_WIRE,'typed bounded receipt')
        x=decode(raw,MAX_WIRE);keys(x,'version binding_owner binding_source_cut evidence_sha256 body lanes source_authority execution_permitted')
        if x['binding_owner']!=namespace(owner):return dict(status='foreign_owner',canonical=None)
        if x['binding_source_cut']!=list(owner.current_source()):return dict(status='stale_or_wrong_cut',canonical=None)
        if x['version']!=VERSION or x['source_authority']is not False or x['execution_permitted']is not False:return dict(status='invalid',canonical=None)
        if sha256(encode(x['body'])).hexdigest()!=x['evidence_sha256'] or encode(x['lanes'])!=encode(normalized(x['body'],x['binding_owner'])):return dict(status='invalid',canonical=None)
        if raw!=issue(owner,reads,factors,laws,paths,optional):return dict(status='not_current_exact_evidence',canonical=None)
        return dict(status='verified_separate_evidence_only',canonical=raw)
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError,RecursionError):return dict(status='invalid_or_unavailable',canonical=None)
