"""One read-scope CA3 selected-object witness. Telemetry only; no target data."""
from dataclasses import dataclass
import math
import torch

@dataclass(frozen=True, eq=False)
class Selected:
    value: torch.Tensor
    bank: torch.Tensor
    bank_version: int
    row: int
    snapshot: torch.Tensor

class Witness:
    def __init__(self, readout):
        self.ro=readout
        self.records=[]
        self.closed=False
    def cleanup(self, original, *args, **kwargs):
        """Record only the native cleanup returned object and live selected row."""
        result=original(*args, **kwargs)
        value,info=result
        if info and info[0][1] is value:
            self._capture(value,int(self.ro.last_top_pole_idx))
        return result
    def _capture(self, value, row):
        if self.closed: raise RuntimeError('closed selection scope')
        bank=self.ro.w_ca3_attractors
        if type(row) is not int or row<0 or row>=len(bank): return False
        if value.shape!=bank[row].shape or value.dtype!=bank.dtype or value.device!=bank.device: return False
        if not bool(torch.isfinite(value).all()) or not torch.equal(value,bank[row]): return False
        self.records.append(Selected(value,bank,bank._version,row,value.detach().clone()))
        return True
    def selected_row(self, value):
        if self.closed: return None
        bank=self.ro.w_ca3_attractors
        records=[item for item in self.records if item.value is value and item.bank is bank and item.bank_version==bank._version and item.row<len(bank) and torch.equal(item.snapshot,value) and torch.equal(item.snapshot,bank[item.row])]
        if len({item.row for item in records})!=1: return None
        return records[-1].row
    def telemetry(self, core, pole_vecs, resonances, original):
        if core.dendritic_plateau_readout is not self.ro: raise RuntimeError('foreign owner')
        original(pole_vecs,resonances)
        sal=self.ro.w_ca3_salience
        for i,v in enumerate(pole_vecs):
            row=self.selected_row(v)
            if row is None: continue
            core.last_selected_ca3_pole_indices[i]=row
            s=float(sal[row].item()) if row<len(sal) else 1.0
            if not math.isfinite(s): raise RuntimeError('nonfinite native salience')
            core.last_selected_ca3_pole_saliences[i]=round(s,4)
    def close(self):
        self.records.clear();self.closed=True
