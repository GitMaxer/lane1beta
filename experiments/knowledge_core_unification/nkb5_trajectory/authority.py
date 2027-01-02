"""NKB5 integration with the existing Y575 factual owner; no new HKB.

Revision evidence is a strict, current source read, not a teacher assertion.
The original chart is deliberately NOT requalified after changing a fact.
"""
from contextlib import contextmanager
from functools import wraps
import numpy as np
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from ziwago.cognition.language.trajectory_credit import RevisionEvidence
from ziwago.memory import native_knowledge_port as port


def qualify_revision(memory,prior,current,layout):
    if type(prior) is not QualifiedPacket or type(current) is not QualifiedPacket:raise ValueError('actual qualified source packets required')
    current.validate(memory)
    if prior.owner!=current.owner or prior.address!=current.address or prior.epoch>=current.epoch or prior.field_mask!=current.field_mask:
        raise ValueError('foreign or nonconsecutive source evidence')
    a={(p[0],p[2]):p for p in prior.pins};b={(p[0],p[2]):p for p in current.pins}
    if a.keys()!=b.keys() or len({p[2] for p in b.values()})<2 or any(b[k][1]!=a[k][1]+1 or b[k][3]==a[k][3] or b[k][4]==a[k][4] for k in a):
        raise ValueError('independent source revisions not corroborated')
    delta=float(np.linalg.norm(prior.packet.h()-current.packet.h()));h,_=carrier(memory,current.address,layout)
    return RevisionEvidence(current.address,prior.packet.source_pin,current.packet.source_pin,h.fingerprint,'relation',len({p[2] for p in b.values()}),delta)


@contextmanager
def literal_source(core,lex,memory,qualified,layout):
    """Independent chart-free admission matching exactly one live source.

    Revalidates the original QualifiedPacket (no stale chart fallback). A
    physical source-only role session must match the addressed packet.
    """
    qualified.validate(memory);h,_=carrier(memory,qualified.address,layout);C=type(core);generate=C.pure_neural_generate_response
    @wraps(generate)
    def wrapped(self,*a,**kw):
        if self is core:
            prompt=a[0] if a else kw.get('user_utterance');plan=lex.plan(core.encode_text(prompt),expected_bytes=(' '+prompt.strip()).encode(),expected_tokenizer_sha=lex.tokenizer_sha)
            reserved=[s.key[5] for p in memory.pages for s in p.slots];hits=[l.text for l in plan.lexemes if l.text in reserved]
            s=port._SESSION.get()
            if hits!=[qualified.address[5]] or qualified!=QualifiedPacket.issue(memory,qualified.address) or s is None or s.owner is not core or s.source.fingerprint!=h.fingerprint:
                raise ValueError('foreign, ambiguous, stale or absent source role route')
            kw=dict(kw,query_preparation_mode='native')
        return generate(self,*a,**kw)
    with scoped(C,'pure_neural_generate_response',wrapped):yield
