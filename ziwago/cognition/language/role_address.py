"""Wave51: prompt-only ordered bipolar request binding.

A lexical address, not a learned parser or an answer selector. Separate
explicit scene/request boundary; no inferred roles, labels, or target IDs.
"""
import math

MAX_REQUEST_TOKENS = 128
EXTRA_QUERY_PRESENTATIONS = 6


def split_scene_request(prompt):
    """Use only the last explicit newline; otherwise retain native routing."""
    scene, boundary, request = prompt.strip().rpartition("\n")
    scene, request = scene.strip(), request.strip()
    return (scene, request) if boundary and scene and request else None


def bind_request(vectors):
    """Position-bound bipolar VSA product of native token vectors.

    Position-dependent cyclic shift prevents ordinary bag-of-words
    commutativity. Zero components map to +1. Unit L2 norm, no random state.
    No claim of collision freedom or semantic paraphrase invariance.
    """
    if not 1 <= len(vectors) <= MAX_REQUEST_TOKENS:
        raise ValueError("Invalid request address length")
    width = len(vectors[0])
    if width < 2:
        raise ValueError("Invalid request address width")
    code = [1.] * width
    for pos, vector in enumerate(vectors):
        if len(vector) != width or not all(math.isfinite(x) for x in vector):
            raise ValueError("Invalid native request vector")
        if not any(x != 0. for x in vector):
            raise ValueError("Empty native request vector")
        shift = (pos * 7) % width
        for j in range(width):
            code[(j + shift) % width] *= 1. if vector[j] >= 0. else -1.
    scale = math.sqrt(width)
    return [x / scale for x in code]
