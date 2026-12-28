"""Research-only explicitly authenticated replacement of actual key/value records."""
from __future__ import annotations
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .multimodal_assoc import AssociativeBank
class VersionedBank:
    def __init__(self):self.records={};self.used=set()
    def sha256(self):
        return data_sha256(dict(records=self.records,used=tuple(sorted(self.used))))
    def write(self,identity,key,value,*,source_receipt,expected_original=None):
        if type(identity) is not int or identity<0 or type(source_receipt) is not str or len(source_receipt)!=64 or any(c not in "0123456789abcdef" for c in source_receipt) or source_receipt in self.used:raise ValueError("unbound or repeated association receipt")
        if key.ndim!=1 or value.ndim!=1 or not torch.isfinite(key).all() or not torch.isfinite(value).all() or not key.norm() or not value.norm():raise ValueError("invalid observed key/value")
        if identity in self.records:
            old=self.records[identity]
            if expected_original!=data_sha256(old) or not torch.equal(old["key"],key):raise ValueError("unbound original key/version")
        elif expected_original is not None:raise ValueError("missing original version")
        record=dict(key=key.detach().clone(),value=value.detach().clone(),source_receipt=source_receipt)
        self.records[identity]=record;self.used.add(source_receipt);return data_sha256(record)
    def fit(self):
        if sorted(self.records)!=list(range(len(self.records))):raise ValueError("noncontiguous test inventory")
        return AssociativeBank(torch.stack([self.records[i]["key"] for i in sorted(self.records)]),torch.stack([self.records[i]["value"] for i in sorted(self.records)]))
