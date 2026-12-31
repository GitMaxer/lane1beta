"""Preserve valid learned per-column EMA across append, independently of W."""
import torch

def appended_rms(loop, old_ids):
    state = getattr(loop, '_projector_rms_state', None)
    if state is None:
        return None
    ids=tuple(loop.token_ids); old=tuple(old_ids)
    if ids[:len(old)] != old or len(ids) != loop.w_projector.size(1):
        raise ValueError('Not an append-only vocabulary transition')
    if (state.shape != (len(old),) or state.dtype != torch.float32
            or not torch.isfinite(state).all() or bool((state < 0).any())
            or state.device != loop.w_projector.device):
        raise ValueError('Invalid prior RMS owner')
    return torch.cat((state, state.new_zeros(len(ids)-len(old))))
