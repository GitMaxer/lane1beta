"""EXTERNAL FIXTURE OWNER ONLY: controlled actual U16 learner issuance.

This benchmark fixture demonstrates the missing integration seam, not an
upstream U16 production law registry. It preissues exact author learner
configuration and scope census before actual original learn(); captures the
original discover/inspect results without replacing the learner; commits
immutable local issuance entries only after the actual call returns.
The read-only GOA diagnostic receives a trusted FixtureRegistry view, never
this owner or an issuance method. Python identity is a controlled process-
local fixture capability, not a durable cryptographic external signature.
No HKB fact or law write, no persistent/global store.
"""
from dataclasses import dataclass,asdict
from hashlib import sha256,sha1
from pathlib import Path
from types import CodeType,FunctionType
from unittest.mock import patch
import inspect
import json
import sys

ORIGIN='FIXTURE'
COMMIT='8cfbb195f8884e46a73074b7478d3adc4c03ca13'
_REGISTRY_TOKEN=object()

def digest(obj):return sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def _same_code(a,b):
    if not isinstance(a,CodeType) or not isinstance(b,CodeType):return False
    attrs=('co_code','co_names','co_varnames','co_freevars','co_cellvars','co_argcount','co_posonlyargcount','co_kwonlyargcount','co_flags')
    if any(getattr(a,k)!=getattr(b,k) for k in attrs) or len(a.co_consts)!=len(b.co_consts):return False
    for x,y in zip(a.co_consts,b.co_consts):
        if isinstance(x,CodeType) or isinstance(y,CodeType):
            if not _same_code(x,y):return False
        elif type(x) is not type(y) or x!=y:return False
    return True

def _nested(code,*names):
    for name in names:
        code=next((x for x in code.co_consts if isinstance(x,CodeType) and x.co_name==name),None)
        if code is None:raise ValueError('external_source_function_missing')
    return code

@dataclass(frozen=True)
class ExternalPanel:
    scope:str
    names:tuple[str,...]
    fact_ids:tuple[str,...]

@dataclass(frozen=True)
class ExternalManifest:
    training:ExternalPanel
    validation:ExternalPanel
    candidates:tuple[str,...]
    head:str
    guard:tuple[str,str]
    min_rows:int=8

@dataclass(frozen=True)
class PreissuedLearnerToken:
    token_id:str
    issuer_id:str
    origin:str
    commit:str
    ordinal:int
    generation:str
    seed:int
    chart_width:int
    chart_method:str
    manifests:tuple[ExternalManifest,...]
    fit_versions:tuple[tuple[str,str],...]
    source_groups:tuple[str,...]
    source_pins:tuple[tuple[str,str],...]

@dataclass(frozen=True)
class FixtureLawReceipt:
    issue_id:str
    token_id:str
    issuer_id:str
    origin:str
    law_digest:str
    selection_digest:str
    panel_digest:str
    evidence_digest:str
    fit_versions:tuple[tuple[str,str],...]
    training_examples:int
    validation_examples:int
    trace_count:int

@dataclass(frozen=True)
class FixtureLawIssue:
    receipt:FixtureLawReceipt
    token:PreissuedLearnerToken
    manifest:ExternalManifest
    selection:object # actual original external Selection identity
    law:object # actual original external Law identity
    evidence:tuple # original actual supported trace row IDs, not copied facts

class FixtureRegistry:
    """External owner read-only fixture view. No issuance or write methods."""
    __slots__=('_owner',)
    def __init__(self,owner,token=None):
        if token is not _REGISTRY_TOKEN:raise TypeError('external fixture owner required')
        object.__setattr__(self,'_owner',owner)
    def __setattr__(self,k,v):raise AttributeError('immutable external registry view')
    @property
    def origin(self):return ORIGIN
    @property
    def issuer_id(self):return self._owner.issuer_id
    def lookup(self,issue_id):
        return None if issue_id in self._owner._revoked else self._owner._issues.get(issue_id)

class ExternalFixtureIssuer:
    """Controlled external owner, never imported into ordinary GOA runtime."""
    def __init__(self,core,geometry,bench,worlds,root,manifest,issuer_id='fixture-u16-author'):
        if type(issuer_id) is not str or not issuer_id:raise ValueError('explicit fixture issuer label required')
        root=Path(root).resolve();pins=json.loads(Path(manifest).read_text())
        if pins['commit']!=COMMIT:raise ValueError('wrong external fixture commit')
        self.root=root;self.pins={x['p']:x['sha'] for x in pins['files']};self.issuer_id=issuer_id
        for path,sha in self.pins.items():
            raw=(root/path).read_bytes()
            if sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=sha:raise ValueError('external fixture source pin mismatch')
        self.core,self.geo,self.bench,self.worlds=core,geometry,bench,worlds
        self._counter=0;self._pending={};self._issues={};self._revoked=set()
        self.registry=FixtureRegistry(self,_REGISTRY_TOKEN);self._verify_code()
    def _function(self,fn,path,*names):
        if not isinstance(fn,FunctionType) or Path(inspect.getsourcefile(fn)).resolve()!=self.root/path:raise ValueError('external executable path mismatch')
        raw=(self.root/path).read_bytes();sha=sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        if sha!=self.pins[path]:raise ValueError('external executable source changed')
        expected=_nested(compile(raw,str(self.root/path),'exec',dont_inherit=True,optimize=sys.flags.optimize),*names)
        if not _same_code(fn.__code__,expected):raise ValueError('external executable differs from pinned learner')
    def _verify_code(self):
        if self.bench.discover is not self.geo.discover or self.bench.Chart is not self.geo.Chart or self.geo.inspect is not self.core.inspect:raise ValueError('external learner binding changed')
        self._function(self.bench.learn,'experiments/benchmark.py','learn')
        self._function(self.geo.discover,'hkb/geometry.py','discover')
        self._function(self.geo.Chart.__init__,'hkb/geometry.py','Chart','__init__')
        self._function(self.geo.Chart.encode,'hkb/geometry.py','Chart','encode')
        self._function(self.geo.Chart.follow,'hkb/geometry.py','Chart','follow')
        self._function(self.geo.Transport.fit.__func__,'hkb/geometry.py','Transport','fit')
        self._function(self.geo.anchor,'hkb/geometry.py','anchor')
        self._function(self.core.inspect,'hkb/core.py','inspect')
    def _config(self,split,seed):
        if type(split) is not self.worlds.Split or type(split.visible) is not self.core.Map or type(seed) is not int:raise ValueError('actual external author Split required')
        w=split.visible;scopes=tuple(split.vocab)[:2]
        if len(scopes)!=2 or scopes[0]==scopes[1]:raise ValueError('author fit scopes')
        panels=tuple(ExternalPanel(s,tuple(sorted(split.vocab[s])),tuple(r.key for r in w.facts if r.scope==s)) for s in scopes)
        groups=tuple(sorted({w.records[k].source for p in panels for k in p.fact_ids}))
        fits=tuple((s,w.scope_versions[s]) for s in scopes)
        manifests=tuple(ExternalManifest(*panels,tuple(sorted(self.worlds.ROLES)),'h',('mode',value)) for value in self.worlds.FLAGS)
        pins=tuple((p,self.pins[p]) for p in ('hkb/core.py','hkb/geometry.py','experiments/benchmark.py','experiments/worlds.py'))
        return w,manifests,fits,groups,pins
    def preissue(self,split,seed):
        self._verify_code();w,ms,fits,groups,pins=self._config(split,seed)
        self._counter+=1;config=(self.issuer_id,ORIGIN,COMMIT,self._counter,w.version,seed,128,'dual',tuple(asdict(x) for x in ms),fits,groups,pins)
        token=PreissuedLearnerToken(digest(config),self.issuer_id,ORIGIN,COMMIT,self._counter,w.version,seed,128,'dual',ms,fits,groups,pins)
        self._pending[token.token_id]=token
        return token
    def execute(self,token,split):
        """Actual original author learn(), capture exact external Selection."""
        self._verify_code()
        if type(token) is not PreissuedLearnerToken or self._pending.get(token.token_id) is not token:raise ValueError('unissued_or_consumed_token')
        w,ms,fits,groups,pins=self._config(split,token.seed)
        if (w.version,ms,fits,groups,pins)!=(token.generation,token.manifests,token.fit_versions,token.source_groups,token.source_pins):raise ValueError('preissued_fit_epoch_or_config_changed')
        del self._pending[token.token_id] # single invocation, even if learner refuses
        original_discover=self.geo.discover;original_inspect=self.core.inspect
        captures=[];active=None
        def observed_inspect(world,law,scope,subject,*a,**kw):
            nonlocal active
            if active is None or world is not w or type(law) is not self.core.Law or law.sources or law.fit_versions or scope not in {active[0].training.scope,active[0].validation.scope} or a or kw:raise ValueError('unexpected_author_fit_inspect')
            traces=original_inspect(world,law,scope,subject,*a,**kw);active[1].append((scope,subject,law,traces));return traces
        def observed_discover(world,training,validation,*,head,guard,candidates,min_rows=8):
            nonlocal active
            j=len(captures)
            if j>=len(token.manifests) or active is not None:raise ValueError('unexpected_author_discover_count')
            m=token.manifests[j]
            if world is not w or (head,guard,tuple(sorted(set(candidates))),min_rows)!=(m.head,m.guard,m.candidates,m.min_rows):raise ValueError('actual_discover_config_mismatch')
            for chart,panel in ((training,m.training),(validation,m.validation)):
                if type(chart) is not self.geo.Chart or (chart.scope,chart.names,chart.version,chart.width,chart.seed)!=(panel.scope,panel.names,token.generation,token.chart_width,token.seed) or tuple(sorted(chart.ops))!=m.candidates:raise ValueError('actual_discover_chart_mismatch')
            active=(m,[])
            try:
                selection=original_discover(world,training,validation,head=head,guard=guard,candidates=candidates,min_rows=min_rows)
                captured=tuple(active[1])
            finally:active=None
            captures.append((m,selection,captured));return selection
        # The actual original author benchmark learner constructs the charts
        # and invokes discover. Wrappers only capture verified actual calls,
        # returning original exact author function outputs unchanged.
        with patch.object(self.bench,'discover',observed_discover),patch.object(self.geo,'inspect',observed_inspect):
            selected=self.bench.learn(split,token.seed)
        if len(captures)!=len(token.manifests) or len(selected)!=len(captures) or any(x is not c[1] for x,c in zip(selected,captures)):raise ValueError('actual_author_selection_identity_mismatch')
        entries=[]
        for m,sel,captured in captures:
            if type(sel) is not self.geo.Selection or sel.status!='selected' or type(sel.law) is not self.core.Law:raise ValueError('external_learner_not_selected')
            law=sel.law
            if (law.head,law.guard,law.sources,law.fit_versions)!=(m.head,m.guard,token.source_groups,token.fit_versions) or sel.ranking[0][1]!=law.path:raise ValueError('actual_learned_law_token_mismatch')
            counts={m.training.scope:0,m.validation.scope:0};evidence=[];trace_count=0
            panel_names={m.training.scope:set(m.training.names),m.validation.scope:set(m.validation.names)};seen=set()
            for scope,subject,unbound,traces in captured:
                if subject not in panel_names[scope] or (scope,subject) in seen or unbound!=self.core.Law(law.key,law.path,law.head,law.guard):raise ValueError('actual_fit_trace_question_mismatch')
                seen.add((scope,subject));counts[scope]+=1
                if not traces:raise ValueError('actual_fit_missing_trace')
                targets=set();runs=[]
                for trace in traces:
                    if type(trace) is not self.core.Trace or trace.snapshot!=token.generation or trace.law!=unbound or trace.scope!=scope or trace.subject!=subject or trace.status!='supported' or not trace.independent:raise ValueError('actual_fit_trace_not_supported')
                    if any(w.records.get(f.key)!=f for f in (*trace.premises,*trace.observed)):raise ValueError('actual_fit_trace_row_mismatch')
                    targets.add(trace.expected);body={f.source for f in trace.premises};independent=tuple(f.key for f in trace.observed if f.source not in body)
                    if not independent:raise ValueError('actual_fit_independence_witness_missing')
                    runs.append((tuple(f.key for f in trace.premises),independent));trace_count+=1
                if len(targets)!=1:raise ValueError('actual_fit_endpoint_conflict')
                evidence.append((scope,subject,next(iter(targets)),tuple(runs)))
            if (counts[m.training.scope],counts[m.validation.scope])!=(sel.support,sel.checked):raise ValueError('actual_fit_trace_count_mismatch')
            panel_digest=digest((asdict(m),w.scope_versions[m.training.scope],w.scope_versions[m.validation.scope]))
            sel_digest=digest(asdict(sel));law_digest=digest(asdict(law));evidence=tuple(evidence);evidence_digest=digest(evidence)
            issue_id=digest((token.token_id,law_digest,sel_digest,panel_digest,evidence_digest))
            receipt=FixtureLawReceipt(issue_id,token.token_id,self.issuer_id,ORIGIN,law_digest,sel_digest,panel_digest,evidence_digest,law.fit_versions,sel.support,sel.checked,trace_count)
            entries.append(FixtureLawIssue(receipt,token,m,sel,law,evidence))
        # Commit all selected external outputs only after actual captured call.
        if any(e.receipt.issue_id in self._issues for e in entries):raise ValueError('duplicate_fixture_issuance')
        for e in entries:self._issues[e.receipt.issue_id]=e
        return tuple(e.receipt for e in entries),tuple(selected)
    def revoke(self,receipt):
        entry=self._issues.get(receipt.issue_id)
        if entry is None or entry.receipt is not receipt:raise ValueError('not_original_external_receipt')
        self._revoked.add(receipt.issue_id)
