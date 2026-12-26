"""Optional factorized CA3 candidate. The live hippocampus does not use it."""

import torch


class ModernHopfieldCA3:
    def __init__(self, n_ca3: int, capacity: int, *, device=None):
        if n_ca3 <= 0 or capacity <= 0:
            raise ValueError("n_ca3 and capacity must be positive")
        self.n, self.cap = int(n_ca3), int(capacity)
        self.P_auto = torch.zeros(self.cap, self.n, device=device)
        self.P_assoc_cue = torch.zeros_like(self.P_auto)
        self.P_assoc_tgt = torch.zeros_like(self.P_auto)
        self.P_seq_pre = torch.zeros_like(self.P_auto)
        self.P_seq_post = torch.zeros_like(self.P_auto)
        self._assoc_valid = torch.zeros(self.cap, dtype=torch.bool, device=device)
        self._seq_valid = torch.zeros(self.cap, dtype=torch.bool, device=device)
        self.ptr = self.n_stored = 0

    def _pattern(self, pattern):
        p = pattern.mean(0) if pattern.ndim == 2 else pattern
        if p.ndim != 1 or p.numel() != self.n or not bool(torch.isfinite(p).all()):
            raise ValueError("CA3 pattern must be finite and match the population width")
        return torch.where(p >= p.mean(), torch.ones_like(p), -torch.ones_like(p)).to(self.P_auto)

    @torch.no_grad()
    def store_auto(self, ca3):
        slot = self.ptr
        self.P_auto[slot].copy_(self._pattern(ca3))
        self._assoc_valid[slot] = False
        self._seq_valid[slot] = False
        self.ptr = (slot + 1) % self.cap
        self.n_stored = min(self.n_stored + 1, self.cap)

    @torch.no_grad()
    def store_pair(self, cue, target):
        if not self.n_stored:
            raise ValueError("store an auto pattern before its association")
        slot = (self.ptr - 1) % self.cap
        cue_pattern, target_pattern = self._pattern(cue), self._pattern(target)
        self.P_assoc_cue[slot].copy_(cue_pattern)
        self.P_assoc_tgt[slot].copy_(target_pattern)
        self._assoc_valid[slot] = True

    @torch.no_grad()
    def store_sequence(self, cue, target):
        if not self.n_stored:
            raise ValueError("store an auto pattern before its sequence")
        slot = (self.ptr - 1) % self.cap
        cue_pattern, target_pattern = self._pattern(cue), self._pattern(target)
        self.P_seq_pre[slot].copy_(cue_pattern)
        self.P_seq_post[slot].copy_(target_pattern)
        self._seq_valid[slot] = True

    @torch.no_grad()
    def retrieve(self, cue, cue_gain=0.10, beta=8.0, n_steps=4):
        if cue.shape[-1] != self.n:
            raise ValueError("CA3 cue must match the population width")
        cue = cue.to(self.P_auto)
        if not self.n_stored:
            return torch.zeros_like(cue)
        a = cue.clone()

        def recall(x, keys, values, valid):
            if not bool(valid.any()):
                return torch.zeros_like(x)
            keys, values = keys[valid], values[valid]
            return torch.softmax(float(beta) * (x @ keys.t()), dim=-1) @ values

        assoc = recall(cue, self.P_assoc_cue, self.P_assoc_tgt, self._assoc_valid)
        for _ in range(max(0, int(n_steps))):
            rec = recall(a, self.P_auto[:self.n_stored], self.P_auto[:self.n_stored],
                         torch.ones(self.n_stored, dtype=torch.bool, device=a.device))
            seq = recall(a, self.P_seq_pre, self.P_seq_post, self._seq_valid)
            a = torch.tanh(2.0 * rec + 0.35 * seq + 2.0 * assoc + float(cue_gain) * cue)
        return (a > 0).to(a.dtype)


def ca3_beta_from_modulators(ado: float, ach: float) -> float:
    ado = max(0.0, min(1.0, float(ado)))
    ach = max(0.0, min(1.0, float(ach)))
    return 2.0 + 12.0 * ado + 4.0 * (1.0 - ach)
