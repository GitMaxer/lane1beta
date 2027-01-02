"""Current cognitive result -> detached source-pinned geometry preflight.

Only a direct observed strict fact, or a uniquely independently supported
conditional proof with the *same* ordered body/guard witness as its strict
path proof, can enter. Independent head evidence remains corroboration, not
an extra graph hop or fabricated native lane. Navigation alternatives, bare
inference, support without an independent witness, compatibility/hypotheses,
and visible-only reads never confer source identity here.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
import json

from .cognitive_menu import CognitiveResult, RelationIntent, dispatch
from .path_read import PathRead
from .support_read import SupportRead
from .source_support import SourceSupportResult, IndependentWitness
from .proofs import ReasonResult, MAX_WORK
from .pipeline_pooled import pooled_stage
from .adaptive_routing import Mode
from .extraction import GraphView
from .goa_native import Request, SnapshotPin, FactPin, Readout, _sha, cue_bytes
from .goa_native_bridge import request_from_reason
from .stock_resource import intent_fingerprint

MAX_PREFLIGHT_WORK=2*MAX_WORK
SUPPORT_MODES=frozenset(("support_scalar","support_masked","support_blockers"))


def _hash(x):
    return sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,
                allow_nan=False,separators=(",",":")).encode()).hexdigest()


@dataclass(frozen=True,slots=True)
class CognitiveAdmission:
    request:Request
    view:GraphView
    reason:ReasonResult
    independent_head:FactPin|None
    support_law:str|None
    source_pin:str
    intent_pin:str
    status:str
    bank_revision:int
    replay_work:int
    direct_view_work:int
    verification_budget:int
    seal:str

    @property
    def work_units(self):return self.replay_work+self.direct_view_work

    @property
    def execution_permitted(self):return False


def _bounded_result(intent,result,budget):
    if type(intent) is not RelationIntent or type(result) is not CognitiveResult:
        raise ValueError("explicit RelationIntent/current cognitive result required; navigation is not identity")
    if (type(budget) is not int or not 1<=budget<=MAX_PREFLIGHT_WORK or
        type(result.effective_budget) is not int or not 0<=result.effective_budget<=budget or
        type(result.charged) is not int or not 0<=result.charged<=result.effective_budget or
        result.execution_permitted is not False):
        raise ValueError("explicit bounded independent replay budget required")
    if not ((intent.mode=="strict_path" and result.status=="fact") or
            (intent.mode in SUPPORT_MODES and result.status=="conditional_supported")):
        raise ValueError("only current strict facts or independently supported conditional paths")
    if (result.owner,result.generation,result.context,result.purpose)!=(
        intent.owner,intent.generation,intent.context,"relation" if intent.laws else "fact"):
        raise ValueError("foreign cognitive result/intent")


def _one_witness(reason):
    if (type(reason) is not ReasonResult or reason.complete is not True or
        reason.execution_permitted is not False or reason.unresolved or reason.conflicts or
        len(reason.witnesses)!=1):
        raise ValueError("one complete independently current witness required")
    return reason.witnesses[0]


def preflight_cognitive(world,intent:RelationIntent,result:CognitiveResult,*,
                        source_pin:str,cue64,uncertainty:float,verification_budget:int,
                        native_owner,native_bank,qualify_owner,qualify_law=None):
    """Independent bounded current replay before any geometry lookup.

    `qualify_owner(snapshot, source_pin, native_owner, native_bank, intent)`
    is a mandatory genuine local HKB/source/native-owner identity join; never
    infer it from a label or vector. Conditional support additionally needs
    `qualify_law(world, law, query, independent_witness)` from the actual HKB
    authority. Its own work is external to this reported logical replay cap.
    No current live source association is manufactured by this function.
    """
    from ziwago.memory.native_knowledge_core import NativeKnowledgeCore
    _bounded_result(intent,result,verification_budget);_sha(source_pin);cue_bytes(cue64)
    if (native_owner is None or type(native_bank) is not NativeKnowledgeCore or
            getattr(getattr(native_owner,"moe_cortex",None),"n_columns",None)!=native_bank.zones):
        raise ValueError("actual stock native bank/owner topology required")
    revision=native_bank.revision
    snap=SnapshotPin(intent.owner,world.version,intent.context,world.scope_versions.get(intent.context,""))
    if (world.version!=intent.generation or not snap.scope_version or qualify_owner is None or
        qualify_owner(snap,source_pin,native_owner,native_bank,intent) is not True):
        raise ValueError("missing/stale current graph/source/native-owner association")
    pin=intent_fingerprint(intent)
    fresh=dispatch(world,intent,budget=result.effective_budget)
    # Resource-limited callers may have different original vs effective cap;
    # only that outer reporting field is normalized. No result or work proxy.
    if fresh!=replace(result,base_budget=result.effective_budget):
        raise ValueError("current independent cognitive replay differs")
    work=fresh.charged;direct_work=0;head=None;law_id=None
    if intent.mode=="strict_path":
        path=fresh.result
        if (type(path) is not PathRead or path.stop!="direct_fact" or path.plan is not None or
            path.direct_stage is None or not path.direct_stage.verification.ok or
            path.direct_stage.result!=path.result or path.result.status!="fact"):
            raise ValueError("strict observed fact lacks verified direct slot")
        _one_witness(path.result)
        if path.direct_stage.reserve>verification_budget-work:
            raise ValueError("insufficient independent direct view replay budget")
        # read_path intentionally does not retain the direct GraphView. A new
        # bounded actual read recovers it; do not reconstruct it from proof rows.
        stage,view=pooled_stage(world,intent.owner,intent.context,intent.query,(),Mode.FAST,
                                path.direct_stage.reserve,False)
        direct_work=stage.measured
        if stage!=path.direct_stage or view is None or not stage.verification.ok:
            raise ValueError("exact current direct slot replay differs")
        reason=stage.result
    else:
        sr=fresh.result
        if (type(sr) is not SupportRead or sr.status!="conditional_supported" or
            type(sr.path) is not PathRead or not sr.path.independent_plan or sr.path.plan is None or
            not sr.path.plan.complete or sr.path.verified_view is None or
            not sr.path.verified_view.independently_closed or
            type(sr.support) is not SourceSupportResult or sr.support.status!="conditional_supported" or
            not sr.support.complete or sr.support.execution_permitted or len(sr.support.values)!=1):
            raise ValueError("strict independent conditional support required")
        path=sr.path;reason=path.result;view=path.plan.view;body=_one_witness(reason)
        value,=sr.support.values;support=value.witness
        base=sr.support.base
        base_reason=base.reason.final if base.reason is not None else None
        if (reason.status!="derived" or value.status!="supported" or type(support) is not IndependentWitness or
            support.object!=body.object or value.object!=body.object or support.law!=body.rule or
            support.path!=body.hops or (() if support.guard is None else (support.guard,))!=body.guards or
            _one_witness(base_reason)!=body):
            # Different source-independent subset may be mathematically valid,
            # but cannot masquerade as the already-verified ordered proof.
            raise ValueError("independent support witness differs from base ordered proof")
        laws=tuple(l for l in intent.laws if l.key==support.law)
        if len(laws)!=1 or qualify_law is None or qualify_law(world,laws[0],intent.query,support) is not True:
            raise ValueError("current independent HKB law qualification required")
        law,=laws;law_id=law.key
        used={r.source for hop in body.hops+body.guards for r in hop.receipts}
        if support.head.source in used or support.head.source in law.sources or used.intersection(law.sources):
            raise ValueError("nonindependent body/head/guard source groups")
        def locate(v):
            matches=tuple(e for e in v.edges if e.id==support.head.id)
            if len(matches)!=1:raise ValueError("independent head evidence absent")
            e,=matches
            if (e.source,e.version,e.scope_version,e.subject,e.predicate,e.object)!=(
                support.head.source,support.head.version,support.head.scope_version,
                intent.query.subject,intent.query.predicate,support.object):
                raise ValueError("independent head receipt mismatch")
            return FactPin.from_edge(e)
        head=locate(view)
        if head!=locate(base.view):raise ValueError("path/support head evidence disagreement")
        # Head is independently observed corroboration, not a lane or extra
        # hop. Native OwnerRead replays this gate at issue and consume.
    if type(view) is not GraphView or work+direct_work>verification_budget:
        raise ValueError("handoff independent replay budget/view failed")
    request=request_from_reason(view,reason,cue64=cue64,operator="cognitive_handoff",uncertainty=uncertainty)
    if (request.snapshot!=snap or world.version!=snap.generation or world.scope_versions.get(snap.context,"")!=snap.scope_version or
            native_bank.revision!=revision or qualify_owner(snap,source_pin,native_owner,native_bank,intent) is not True or
            native_bank.revision!=revision or world.version!=snap.generation or world.scope_versions.get(snap.context,"")!=snap.scope_version):
        raise ValueError("current graph/native source moved during preflight")
    seal=_hash(("goa.cognitive.handoff.v1",request.fingerprint,source_pin,pin,
                None if head is None else head.key,law_id,result.status,revision,work,direct_work,verification_budget))
    return CognitiveAdmission(request,view,reason,head,law_id,source_pin,pin,result.status,revision,work,direct_work,verification_budget,seal)


class CognitiveHandoffOwner:
    """Existing Readout owner protocol backed by fully replayed cognitive gate.

    A current fact or conditional support is still no geometry mapping. The
    owner-supplied resolver must find its exact current Page/role/source
    association (or return no lanes). All stock scheduling/physical receipt
    checks remain separate. No runtime edits or physical execution here.
    """
    def __init__(self,*,get_map,intent,result,source_pin,cue64,uncertainty,
                 verification_budget,native_owner,native_bank,qualify_owner,resolve_lanes,qualify_law=None):
        self._get_map=get_map;self._intent=intent;self._result=result
        cue_bytes(cue64)
        self._source=source_pin;self._cue=tuple(cue64);self._uncertainty=uncertainty
        self._budget=verification_budget;self._owner=native_owner;self._bank=native_bank
        self._join=qualify_owner;self._resolve=resolve_lanes;self._law=qualify_law
        self._admitted=self._preflight();self._seal=self._admitted.seal

    @property
    def admission(self):return self._admitted

    @property
    def request(self):return self._admitted.request

    def _preflight(self):
        return preflight_cognitive(self._get_map(),self._intent,self._result,
            source_pin=self._source,cue64=self._cue,uncertainty=self._uncertainty,
            verification_budget=self._budget,native_owner=self._owner,native_bank=self._bank,
            qualify_owner=self._join,qualify_law=self._law)

    def snapshot(self):
        world=self._get_map();i=self._intent
        return SnapshotPin(i.owner,world.version,i.context,world.scope_versions.get(i.context,""))

    def fact(self,identity):
        world=self._get_map();row=world.records.get(identity)
        if row is None or row.origin!="observation" or row.scope!=self._intent.context:return None
        role=world.schema.get(row.role)
        if role is None or world.entities.get(row.subject)!=role.domain or world.entities.get(row.obj)!=role.target:return None
        return FactPin(row.key,row.subject,row.role,row.obj,row.scope,row.source,
            world.version,1,"observation",role.functional,world.scope_versions.get(row.scope,""))

    def verify_proof(self,request):
        if type(request) is not Request or request.fingerprint!=self._admitted.request.fingerprint:return False
        current=self._preflight()
        return current.seal==self._seal and current.request.fingerprint==request.fingerprint

    def lanes(self,fact):
        if fact not in self.request.support or self._bank.revision!=self._admitted.bank_revision or self._join(self.snapshot(),self._source,self._owner,self._bank,self._intent) is not True:
            return ()
        return self._resolve(fact)

    def readout(self,**bounds):return Readout(self,**bounds)
