"""Read-only GOA diagnostic for a deliberately external FIXTURE law issuer.

No issuer object/learn invocation/write methods are available to this
function. Trust anchor is an explicitly supplied controlled fixture
registry view, not an arbitrary external receipt. The actual original
Selection and Law object identity and immutable captured content must agree.
Current scope/fit/source completeness and original fit witness are checked
independently; current query HKB support is separately read if requested.

This is NOT production authority, a cryptographic issuance protocol, or
permission to execute/write any law. Public U16 has no such durable seam.
"""
from dataclasses import dataclass,asdict,replace
from hashlib import sha256
import json
from .proofs import MAX_WORK
from .hkb_direct import HKBReadBinding,_binding_current,DirectBudget,direct_hkb_read
from .law_fit_audit import FitPanel,FitManifest,FitBudget,audit_path_fit
from .u16_fixture_issuer import FixtureRegistry,FixtureLawReceipt,FixtureLawIssue,ORIGIN,COMMIT

@dataclass(frozen=True)
class FixtureLawVerification:
    status:str
    reason:str
    issue_id:str|None
    issuer_id:str|None
    fixture_origin_verified:bool
    active_original_issuance_verified:bool
    captured_ranking_origin_verified:bool
    current_fit_verified:bool
    finite_support_verified:bool
    actual_fit_witness_match:bool
    query_status:str|None
    query_values:tuple[str,...]
    query_hkb_supported:bool
    work:int
    audit_work:int
    query_visible_work:int
    production_authority:bool=False
    empirical_law_authority:bool=False
    independent_ranking_scores_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

class _Limit(Exception):pass
class _Refuse(Exception):pass

def verify_fixture_law(binding,world,trusted_registry,receipt,selection,law,*,total_work_units,
                       fit_budget=FitBudget(),query_scope=None,query_subject=None,
                       direct_budget=DirectBudget(max_laws=1,max_states_per_law=256,
                                                  max_lookups=4096,max_rows_exposed=65536,
                                                  max_rows_per_slot=1024,max_trace_refs=65536)):
    """Exact current fixture issuance + finite fit witness audit.

    Fresh current query support is optional and its actual upstream answer
    remains separate. Current unrelated scope revision is permitted; a fit
    revision or revoked original issuance is never silently re-pinned.
    """
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('invalid cap')
    work=aw=qw=0;origin=active=ranking=fit=support=witness=False;qstatus=None;qvalues=();qsupported=False
    def charge(n=1):
        nonlocal work
        if work+n>total_work_units:raise _Limit('fixture_law_work_limit')
        work+=n
    def digest(obj):
        raw=json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
        charge(1+(len(raw)+63)//64);return sha256(raw).hexdigest()
    def finish(status,reason):
        return FixtureLawVerification(status,reason,getattr(receipt,'issue_id',None),getattr(receipt,'issuer_id',None),origin,active,ranking,fit,support,witness,qstatus,qvalues if status=='fixture_current_verified' else (),qsupported if status=='fixture_current_verified' else False,work,aw,qw)
    try:
        if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(world) is not binding.map_type:return finish('refused','actual_pinned_HKB_required')
        if type(trusted_registry) is not FixtureRegistry or trusted_registry.origin!=ORIGIN or type(receipt) is not FixtureLawReceipt or receipt.origin!=ORIGIN or receipt.issuer_id!=trusted_registry.issuer_id:return finish('refused','trusted_external_fixture_registry_required')
        charge(4)
        issue=trusted_registry.lookup(receipt.issue_id)
        if type(issue) is not FixtureLawIssue or issue.receipt is not receipt:return finish('refused','not_active_original_external_receipt')
        origin=True
        if issue.selection is not selection or issue.law is not law or type(law) is not binding.law_type or getattr(selection,'law',None) is not law:return finish('refused','not_original_external_selection_or_law')
        token=issue.token
        if token.origin!=ORIGIN or token.commit!=COMMIT or token.token_id!=receipt.token_id or token.issuer_id!=receipt.issuer_id or issue.manifest not in token.manifests:return finish('refused','original_preissue_binding_mismatch')
        # Exact originally captured canonical fields, not just public
        # equality or a claimed receipt digest.
        charge(1+len(token.source_pins)+len(token.source_groups)+len(token.fit_versions))
        cfg=(token.issuer_id,token.origin,token.commit,token.ordinal,token.generation,token.seed,token.chart_width,token.chart_method,tuple(asdict(x) for x in token.manifests),token.fit_versions,token.source_groups,token.source_pins)
        if digest(cfg)!=token.token_id:return finish('refused','original_preissue_token_content_changed')
        if digest(asdict(law))!=receipt.law_digest or digest(asdict(selection))!=receipt.selection_digest:return finish('refused','original_external_content_changed')
        if digest(issue.evidence)!=receipt.evidence_digest:return finish('refused','original_fit_transcript_content_changed')
        if digest((token.token_id,receipt.law_digest,receipt.selection_digest,receipt.panel_digest,receipt.evidence_digest))!=receipt.issue_id:return finish('refused','original_issuance_digest_mismatch')
        if law.fit_versions!=token.fit_versions or law.sources!=token.source_groups or receipt.fit_versions!=token.fit_versions:return finish('refused','original_fit_or_source_binding_mismatch')
        active=ranking=True
        # Fit pin is content scoped, so unrelated whole-Map generation changes
        # may be legitimate. Changed fit scope never auto-repins.
        charge(len(token.fit_versions))
        if any(world.scope_versions.get(scope)!=pin for scope,pin in token.fit_versions):return finish('refused','original_fit_scope_stale')
        fit=True
        ext=issue.manifest
        manifest=FitManifest(FitPanel(ext.training.scope,ext.training.names,ext.training.fact_ids),FitPanel(ext.validation.scope,ext.validation.names,ext.validation.fact_ids),ext.candidates,ext.head,ext.guard,ext.min_rows)
        # Independently re-run finite current support/census, no original
        # learner replay and no global Map scan in this audit.
        audit=audit_path_fit(binding,world,law,manifest,selection=selection,budget=replace(fit_budget,max_work_units=min(total_work_units-work,fit_budget.max_work_units)))
        aw=audit.work;charge(aw)
        if not audit.finite_support_verified or not audit.ranking_shape_verified or not audit.scope_census_verified:return finish('refused','current_finite_fit:'+audit.reason)
        support=True
        # Compare actual independently replayed current witness transcript
        # with actual author inspect trace transcript captured at issuance.
        if (audit.panel_digest,audit.evidence_digest,audit.training_examples,audit.validation_examples,audit.trace_count)!=(receipt.panel_digest,receipt.evidence_digest,receipt.training_examples,receipt.validation_examples,receipt.trace_count):return finish('refused','actual_issued_fit_witness_mismatch')
        witness=True
        if (query_scope is None)!=(query_subject is None):return finish('refused','explicit_complete_query_required')
        if query_scope is not None:
            r=direct_hkb_read(binding,world,(law,),query_scope,query_subject,replace(direct_budget,max_visible_units=min(total_work_units-work,direct_budget.max_visible_units)),owner='fixture-law-diagnostic',generation=world.version,expected_scope_version=world.scope_versions.get(query_scope,''))
            qw=r.cost.visible_units;charge(qw)
            if r.answer is None:qstatus=r.status
            else:qstatus=r.answer.status;qvalues=r.answer.values;qsupported=qstatus=='supported'
        charge(1)
        if trusted_registry.lookup(receipt.issue_id) is not issue:active=False;return finish('refused','external_issuance_no_longer_active')
        return finish('fixture_current_verified','original_external_fixture_issuance_and_current_fit_witness_only')
    except _Limit as e:return finish('incomplete',str(e))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as e:return finish('refused',str(e))
