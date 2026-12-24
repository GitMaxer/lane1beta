"""Short-lived, shared input to the readout's local plasticity regulators."""
import torch


def _finite_bank(weights):
    # aminmax propagates NaN and preserves either infinity. No bank-sized
    # boolean/abs temporaries when the vocabulary grows.
    if not weights.numel() or not weights.is_floating_point():
        return bool(torch.isfinite(weights).all())
    low, high = torch.aminmax(weights.detach())
    return bool(torch.isfinite(low) & torch.isfinite(high))


class LocalObservation:
    """Validate one pre-update state. Never cache across tokens or weight writes."""
    def __init__(self, weights, drive, error, rows, target):
        if (weights.ndim != 2 or error.ndim != 1 or drive.ndim != 1
                or not _finite_bank(weights) or not bool(torch.isfinite(error).all())
                or not bool(torch.isfinite(drive).all())):
            raise ValueError("w must be finite and 2D; error/drive must be finite 1D tensors.")
        if not isinstance(rows, torch.Tensor):
            rows = list(rows)
        self.rows = torch.as_tensor(rows, dtype=torch.long, device=weights.device)
        self.weights, self.drive, self.error = weights, drive, error
        self.target = int(target)
        self._columns = {}
        if self.rows.ndim != 1 or drive.numel() != self.rows.numel():
            raise ValueError("rows and d_rows must have the same length.")
        if not self.rows.numel():
            return
        if error.numel() > weights.shape[1] or not 0 <= self.target < error.numel():
            raise ValueError("error must cover the leading columns of w and target_col must be inside it.")
        if bool(((self.rows < 0) | (self.rows >= weights.shape[0])).any()):
            raise ValueError("rows must index existing rows of w.")
        if error.device != weights.device or drive.device != weights.device:
            raise ValueError("w, error and d_rows must be on the same device.")

    def columns(self, count):
        k = min(max(1, int(count)), self.error.numel())
        if k not in self._columns:
            cols = torch.topk(self.error.abs(), k=k).indices
            if self.target not in cols.tolist():
                cols = torch.cat((cols, cols.new_tensor([self.target])))
            self._columns[k] = cols
        return self._columns[k]
