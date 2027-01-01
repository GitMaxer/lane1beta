"""Reconstruct original native derived cache from exact compiled compact rows."""
import torch
from ziwago.cognition.language.tdr import TokenCandidateIndex
from native_flat_scope import require,t_sha
def materialize(window,encoder):
    window._check(encoder);packed=window.index;native=TokenCandidateIndex(encoder)
    native.token_ids=list(packed.token_ids);native.token_to_col={t:i for i,t in enumerate(native.token_ids)}
    native._sdr_bits=[list(map(int,packed._sdr_bits[i]))for i in range(len(native.token_ids))]
    native._inverted={}
    for col,bits in enumerate(native._sdr_bits):
        require(bits==sorted(set(bits)),'exact sorted native SDR row')
        for bit in bits:native._inverted.setdefault(bit,[]).append(col)
    # Verify materialized postings against compact index, not just row counts.
    require(all(list(map(int,packed._inverted[b]))==v for b,v in native._inverted.items()),'exact native cache postings')
    native._vsa=packed._vsa.detach().clone()
    require(t_sha(native._vsa)==t_sha(packed._vsa)and native.token_to_col==packed.token_to_col,'exact native cache projection and order')
    return native
