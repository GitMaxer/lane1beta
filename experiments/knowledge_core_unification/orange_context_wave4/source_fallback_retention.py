"""Prospective scoped native fallback retention; not an unmodified stock path.

Insert one explicit input-only operation after the pinned native fallback
filter computes c_ids and before its original sensory/SDR consumers. No
role-parser replacement, global threshold change, or target-dependent IDs.
"""
from __future__ import annotations
import ast,hashlib,inspect,textwrap,types
from pathlib import Path
from native_flat_scope import require

FLAT_SHA='65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30'

def retain_ordered_cue(full,filtered,cue):
    """Return original input positions only; reject ambiguous partial duplicates."""
    full=tuple(full);filtered=tuple(filtered);cue=tuple(cue)
    if not cue or len(full)>1024 or any(type(t)is not int or not 0<=t<50256 for t in full):return None
    starts=[i for i in range(len(full)-len(cue)+1)if full[i:i+len(cue)]==cue]
    if len(starts)!=1:return None
    selected=set(filtered);keep={i for i,t in enumerate(full)if t in selected}
    # The exact native fallback filter is a deterministic function of the
    # decoded token ID. It cannot remove only one occurrence of equal IDs.
    if tuple(full[i]for i in sorted(keep))!=filtered:return None
    i=starts[0];augmented=keep|set(range(i,i+len(cue)))
    return [full[i]for i in sorted(augmented)],sorted(augmented-keep)

class FallbackRetention:
    def __init__(self,source,core,records,qualification="fact"):self.source=source;self.core=core;self.records=records;self.qualification=qualification
    def __call__(self,cleaned,full,filtered):
        s=self.source;record=dict(input_ids=list(full),native_filtered=list(filtered),effective=list(filtered),added_positions=[],reason='no_current_exact_source')
        # Private pinned SourceScope contract, only used in this experiment.
        # Its current-source check binds the role class, raw revision, literal
        # spans, exact BPE and witnessed operation. Never derive a partner.
        if s._source_valid and s._current_source() and cleaned.encode('utf-8')==s.declaration.raw and tuple(full)==s.ids:
            if self.qualification=='source_only':
                # Peer separation: valid lexical/context source is independent
                # of a current factual slot. Never grant a trace in this hook.
                status,permit='NOT_REQUESTED',None
            else:status,permit=s.fact_registry.qualify(s.query_registry,s.cue,s.context,s.declaration.operation)
            record['fact_status']=status
            if permit is not None or self.qualification=='source_only':
                try:
                    if permit is not None:require(s.fact_registry.current(permit,s.query_registry,s.cue,s.context,s.declaration.operation),'stale opaque fallback permit')
                    result=retain_ordered_cue(full,filtered,s._spans[s.cue.role])
                    if result is not None:record.update(effective=result[0],added_positions=result[1],reason='retained_observed_cue'if result[1]else'exact_noop')
                    else:record['reason']='ambiguous_or_misaligned_cue'
                finally:
                    if permit is not None:s.fact_registry.release(permit)
        self.records.append(record)
        return record['effective'] if record['added_positions'] else filtered

def native_with_retention(bound,retention):
    """Compile an ephemeral, single-insertion derivative of exact stock code.

    This is test-only opt-in. The native source on disk and stock calls remain
    untouched. Explicit structural assertion pins the unique fallback seam.
    """
    f=bound.__func__;path=Path(inspect.getsourcefile(f));require(hashlib.sha256(path.read_bytes()).hexdigest()==FLAT_SHA,'native Flat source pin')
    tree=ast.parse(textwrap.dedent(inspect.getsource(f)));node=tree.body[0]
    require(isinstance(node,ast.FunctionDef)and node.name=='compute_clause_attractor_poles'and not node.decorator_list,'unexpected native method')
    insertions=[]
    for parent in ast.walk(node):
        for field in ('body','orelse'):
            body=getattr(parent,field,None)
            if not isinstance(body,list):continue
            for i,st in enumerate(body):
                if isinstance(st,ast.Assign)and len(st.targets)==1 and isinstance(st.targets[0],ast.Name)and st.targets[0].id=='c_ids':
                    require(i+1<len(body)and isinstance(body[i+1],ast.Assign)and 'p_fallback' in ast.unparse(body[i+1]) and 'compute_stimulus_vec64(c_ids)'in ast.unparse(body[i+1]),'native fallback structural mismatch')
                    insertions.append((body,i+1))
    require(len(insertions)==1,'native fallback insertion not unique')
    body,index=insertions[0];body.insert(index,ast.parse('c_ids = _orange_retention(cleaned_utt, u_ids, c_ids)').body[0]);ast.fix_missing_locations(tree)
    ns=dict(f.__globals__);ns['_orange_retention']=retention;exec(compile(tree,str(path),'exec'),ns)
    return types.MethodType(ns[f.__name__],bound.__self__)
