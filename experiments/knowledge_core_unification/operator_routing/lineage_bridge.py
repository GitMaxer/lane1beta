"""Opt-in RFC19 source-only routing with independent declared lineage gate.
No answer lookup, no use of source metadata as numeric routing input, no trace
or execution authority. Reuses the actual current binding and one-shot lease
of SourceBoundRouting; provenance remains a detachable research diagnostic.
"""
from bridge import SourceBoundRouting
from lineage_refs import SourceRefLineageReader
from semantic_genome import digest

class LineageBoundRouting(SourceBoundRouting):
    def __init__(self,core,scope,input_roles,bank_blob,*,bank_digest,frame_id,
                 lineage_reader,require_resilient=False,source_digest=None,policy='fast_guard'):
        if (type(lineage_reader) is not SourceRefLineageReader or type(require_resilient) is not bool
                or lineage_reader._owner is not core or lineage_reader._ledger is not core.witnesses):
            raise ValueError('same exact core and source-only lineage lease required')
        lineage_reader._check()
        self._lineage_reader=lineage_reader
        self._require_resilient=require_resilient
        super().__init__(core,scope,input_roles,bank_blob,bank_digest=bank_digest,frame_id=frame_id,
                         source_digest=source_digest,policy=policy)

    def _binding_pin(self,bindings):
        # The base method checks actual current input-role/occurrence receipts,
        # including ambiguity. Lineage cannot create or change source identity.
        base=super()._binding_pin(bindings)
        checked=[]
        for binding in bindings:
            try:
                review=self._lineage_reader.check_refs(self.scope,binding.witnesses,
                    require_resilient=self._require_resilient)
            except (RuntimeError,TypeError,KeyError,ValueError) as exc:
                raise ValueError('source lineage lease unavailable') from exc
            if review.status not in ('fragile','resilient') or (self._require_resilient and review.status!='resilient'):
                raise ValueError('source lineage not qualified: '+review.status)
            # This digest binds provenance to the ticket only. Neither labels
            # nor this hash are passed to the CompositionalRouter arithmetic.
            checked.append((review.status,review.critical_origins))
        return digest(['source-lineage-v1',base,self._require_resilient,checked])
