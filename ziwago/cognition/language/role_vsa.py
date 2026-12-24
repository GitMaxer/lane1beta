"""Invertible role-specific VSA transforms for the isolated role experiment.

Each role combines a different block permutation with a 256-bin cyclic shift.
The block permutations are transpositions sharing block zero, so their
compositions are provably non-commutative. The shifts are separated by at
least 64 bins on the 256-bin circle.
"""
from __future__ import annotations

import hashlib
import json
from typing import Mapping

import torch

N_BLOCKS = 8
BLOCK_WIDTH = 256
CODE_DIM = N_BLOCKS * BLOCK_WIDTH
ACTIVE_PER_BLOCK = 5

ROLE_BLOCK_PERMUTATIONS = {
    "AGENT": (1, 0, 2, 3, 4, 5, 6, 7),       # (0 1)
    "ACTION": (2, 1, 0, 3, 4, 5, 6, 7),      # (0 2)
    "RECIPIENT": (3, 1, 2, 0, 4, 5, 6, 7),  # (0 3)
    "OBJECT": (4, 1, 2, 3, 0, 5, 6, 7),     # (0 4)
}
ROLE_BIN_SHIFTS = {
    "AGENT": 0,
    "ACTION": 64,
    "RECIPIENT": 128,
    "OBJECT": 192,
}
# Distinct nonzero linear forms over the 11 address bits of an 8x256 code.
# Each induces a balanced {-1,+1} mask; distinct forms are pairwise orthogonal.
ROLE_SIGN_BIT_TRIPLES = {
    "AGENT": (0, 3, 7),
    "ACTION": (1, 4, 8),
    "RECIPIENT": (2, 5, 9),
    "OBJECT": (3, 6, 10),
}


def operator_manifest() -> dict[str, object]:
    """Return a stable manifest for the exact role transforms in this module.

    The aggregate digest pins permutations, cyclic shifts, sign-mask recipes,
    and the materialized masks.  It is used by knowledge packs so a pack made
    under a different role binding cannot silently enter a live organism.
    """
    roles = tuple(ROLE_BLOCK_PERMUTATIONS)
    masks = {}
    for role in roles:
        mask = _role_sign_mask(role, torch.device("cpu")).to(torch.int8).reshape(-1)
        masks[role] = hashlib.sha256(bytes(1 if int(v) > 0 else 0 for v in mask.tolist())).hexdigest()
    body = {
        "version": 1,
        "n_blocks": N_BLOCKS,
        "block_width": BLOCK_WIDTH,
        "code_dim": CODE_DIM,
        "active_per_block": ACTIVE_PER_BLOCK,
        "token_bipolarization": "2v_minus_1",
        "cleanup": "unlabeled_sparse_basis_correlation_then_block_k_wta",
        "permutations": {role: list(ROLE_BLOCK_PERMUTATIONS[role]) for role in roles},
        "bin_shifts": {role: int(ROLE_BIN_SHIFTS[role]) for role in roles},
        "sign_bit_triples": {role: list(ROLE_SIGN_BIT_TRIPLES[role]) for role in roles},
        "materialized_sign_mask_sha256": masks,
    }
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("ascii")
    body["operator_sha256"] = hashlib.sha256(encoded).hexdigest()
    return body


def operator_sha256() -> str:
    """SHA-256 of the live role permutation, shifts, and sign masks."""
    return str(operator_manifest()["operator_sha256"])


def _role(role: str) -> str:
    value = str(role).upper()
    if value not in ROLE_BLOCK_PERMUTATIONS:
        raise ValueError(f"unknown VSA role: {role!r}")
    return value


def _blocks(code: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if not isinstance(code, torch.Tensor):
        raise TypeError("role VSA code must be a torch.Tensor")
    flat = code.ndim == 1
    if flat:
        if code.numel() != CODE_DIM:
            raise ValueError(f"role VSA code must contain {CODE_DIM} bins")
        code = code.reshape(N_BLOCKS, BLOCK_WIDTH)
    elif tuple(code.shape) != (N_BLOCKS, BLOCK_WIDTH):
        raise ValueError(f"role VSA code must have shape [{N_BLOCKS}, {BLOCK_WIDTH}]")
    if not bool(torch.isfinite(code).all()):
        raise ValueError("role VSA code must be finite")
    return code, flat


def _role_sign_mask(role: str, device: torch.device) -> torch.Tensor:
    """Return a fixed balanced Rademacher mask in the bound 8x256 frame."""
    role = _role(role)
    index = torch.arange(CODE_DIM, dtype=torch.long, device=device)
    a, b, c = ROLE_SIGN_BIT_TRIPLES[role]
    parity = ((index >> a) ^ (index >> b) ^ (index >> c)) & 1
    return torch.where(parity == 0, 1.0, -1.0).reshape(N_BLOCKS, BLOCK_WIDTH)


def bind_role(code: torch.Tensor, role: str) -> torch.Tensor:
    """Apply the role permutation, cyclic shift, and fixed bipolar slot key."""
    role = _role(role)
    blocks, flat = _blocks(code)
    order = torch.tensor(ROLE_BLOCK_PERMUTATIONS[role], dtype=torch.long,
                         device=blocks.device)
    bound = torch.roll(blocks.index_select(0, order),
                       shifts=ROLE_BIN_SHIFTS[role], dims=1)
    bound = bound * _role_sign_mask(role, blocks.device).to(bound)
    return bound.reshape(CODE_DIM) if flat else bound


def unbind_role(code: torch.Tensor, role: str) -> torch.Tensor:
    """Exactly invert the permutation, shift, and bipolar slot key."""
    role = _role(role)
    blocks, flat = _blocks(code)
    unmasked = blocks * _role_sign_mask(role, blocks.device).to(blocks)
    order = ROLE_BLOCK_PERMUTATIONS[role]
    unshifted = torch.roll(unmasked, shifts=-ROLE_BIN_SHIFTS[role], dims=1)
    restored = torch.empty_like(unshifted)
    for destination, source in enumerate(order):
        restored[source] = unshifted[destination]
    return restored.reshape(CODE_DIM) if flat else restored


def bundle_roles(role_codes: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Bipolarize each sparse token code, bind it, and superpose the slots."""
    if set(role_codes) != set(ROLE_BLOCK_PERMUTATIONS):
        raise ValueError("role_codes must define AGENT, ACTION, RECIPIENT and OBJECT")
    first = next(iter(role_codes.values()))
    blocks, _ = _blocks(first)
    out = torch.zeros_like(blocks, dtype=torch.float32)
    for role, code in role_codes.items():
        item, _ = _blocks(code)
        if item.device != out.device:
            item = item.to(out.device)
        item = item.float()
        if not bool(((item == 0.0) | (item == 1.0)).all()):
            raise ValueError("token VSA codes must be sparse binary values before bipolarization")
        bipolar = 2.0 * item - 1.0
        out.add_(bind_role(bipolar, role).reshape(N_BLOCKS, BLOCK_WIDTH))
    return out


def k_wta_by_block(code: torch.Tensor, active_per_block: int = ACTIVE_PER_BLOCK) -> torch.Tensor:
    """Retain exactly the top-k nonzero signed bins in each block."""
    blocks, flat = _blocks(code)
    k = int(active_per_block)
    if not 1 <= k <= BLOCK_WIDTH:
        raise ValueError("active_per_block must be in [1, 256]")
    if bool((blocks.abs().gt(0).sum(dim=1) < k).any()):
        raise ValueError("each role-unbound block must have at least k nonzero bins")
    # Stable descending sort gives deterministic tie resolution by bin index.
    order = torch.argsort(blocks.abs(), dim=1, descending=True, stable=True)
    indices = order[:, :k]
    values = blocks.gather(1, indices)
    sparse = torch.zeros_like(blocks)
    sparse.scatter_(1, indices, values)
    return sparse.reshape(CODE_DIM) if flat else sparse


def _project_to_sparse_basis(unbound: torch.Tensor,
                             sparse_basis: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Choose the closest sparse VSA code by bipolar correlation.

    The basis is an unlabeled cleanup set: role identity is not used to select
    a candidate. The question-role key has already been applied by unbinding.
    """
    if not sparse_basis:
        raise ValueError("sparse VSA cleanup basis cannot be empty")
    flat = unbound.reshape(CODE_DIM).float()
    candidates = []
    scores = []
    for code in sparse_basis:
        blocks, _ = _blocks(code)
        candidate = blocks.to(device=flat.device, dtype=torch.float32)
        if not bool(((candidate == 0.0) | (candidate == 1.0)).all()):
            raise ValueError("sparse VSA cleanup basis must contain binary token codes")
        bipolar = 2.0 * candidate.reshape(CODE_DIM) - 1.0
        scores.append(torch.dot(flat, bipolar))
        candidates.append(candidate)
    winner = int(torch.stack(scores).argmax().item())
    return candidates[winner]


def role_trace(role_codes: Mapping[str, torch.Tensor], question_role: str) -> torch.Tensor:
    """Unbind by the question role key, correlate to sparse basis, then k-WTA."""
    if set(role_codes) != set(ROLE_BLOCK_PERMUTATIONS):
        raise ValueError("role_codes must define AGENT, ACTION, RECIPIENT and OBJECT")
    question_role = _role(question_role)
    superposition = bundle_roles(role_codes)
    restored = unbind_role(superposition, question_role)
    sparse = _project_to_sparse_basis(restored, tuple(role_codes.values()))
    return k_wta_by_block(sparse)


def noncommutative_pairs() -> tuple[tuple[str, str], ...]:
    """Return role pairs whose complete permutation+shift operators do not commute."""
    basis = torch.arange(CODE_DIM, dtype=torch.float32)
    roles = tuple(ROLE_BLOCK_PERMUTATIONS)
    pairs = []
    for i, left_role in enumerate(roles):
        for right_role in roles[i + 1:]:
            left_then_right = bind_role(bind_role(basis, left_role), right_role)
            right_then_left = bind_role(bind_role(basis, right_role), left_role)
            if not torch.equal(left_then_right, right_then_left):
                pairs.append((left_role, right_role))
    return tuple(pairs)


def validate_contract() -> dict[str, object]:
    shifts = tuple(ROLE_BIN_SHIFTS.values())
    distances = [min((a - b) % BLOCK_WIDTH, (b - a) % BLOCK_WIDTH)
                 for i, a in enumerate(shifts) for b in shifts[i + 1:]]
    basis = torch.arange(CODE_DIM, dtype=torch.float32)
    inverse_ok = all(torch.equal(unbind_role(bind_role(basis, role), role), basis)
                     for role in ROLE_BLOCK_PERMUTATIONS)
    sign_masks = [_role_sign_mask(role, torch.device("cpu")).reshape(-1)
                  for role in ROLE_BLOCK_PERMUTATIONS]
    sign_mask_values_ok = all(bool(mask.abs().eq(1).all()) for mask in sign_masks)
    sign_masks_orthogonal = all(
        int(torch.dot(sign_masks[i], sign_masks[j])) == 0
        for i in range(len(sign_masks)) for j in range(i + 1, len(sign_masks)))
    noncommuting = noncommutative_pairs()
    if (not inverse_ok or not sign_mask_values_ok or not sign_masks_orthogonal
            or min(distances) < 64 or len(noncommuting) != 6):
        raise RuntimeError("role VSA transform contract failed")
    return {"inverse_exact": inverse_ok, "minimum_shift_separation": min(distances),
            "bipolar_sign_mask": sign_mask_values_ok,
            "sign_masks_pairwise_orthogonal": sign_masks_orthogonal,
            "noncommuting_role_pairs": [list(pair) for pair in noncommuting]}


def token_code_to_projector_column(code: torch.Tensor, feature_dim: int,
                                  scale: float = 1.0) -> torch.Tensor:
    """Place a token's own role VSA code in the SLL binding feature block.

    The 8 zone blocks are pooled by their shared 256-bin coordinate and placed
    at SLL coordinates 128:384, the same binding space used by the aligned role
    trace. This initializes a decoder column only; it neither reads an answer
    nor replaces the cortical/Mesh forward path.
    """
    flat, _ = _blocks(code)
    feature_dim = int(feature_dim)
    if feature_dim < 384 or not torch.isfinite(torch.tensor(float(scale))) or scale <= 0:
        raise ValueError("feature_dim and scale must be positive and finite")
    binding = flat.float().sum(dim=0)
    norm = binding.norm()
    if not bool(torch.isfinite(norm)) or float(norm) <= 1e-12:
        raise ValueError("token VSA code cannot initialize an empty projector column")
    column = torch.zeros(feature_dim, device=binding.device, dtype=torch.float32)
    column[128:384] = binding * (float(scale) / norm)
    return column
