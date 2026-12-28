"""Research-only matched EOS-balanced independent observation mixture."""
from __future__ import annotations
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .native_continual import TrainingCapture

def mix_teacher_eos(teacher,recovery,receipt,target,eos,which):
    if (teacher.case_id!=recovery.case_id or teacher.family_id!=recovery.family_id or teacher.vocabulary!=recovery.vocabulary or teacher.coordinates_sha256!=recovery.coordinates_sha256 or teacher.prefill_sha256==recovery.prefill_sha256 or which not in ("first","off")):raise ValueError("independent same-case observations required")
    es=(teacher.targets==eos).nonzero().flatten().tolist()
    if len(es)!=1 or len(receipt["kept"])!=len(recovery.features):return None
    candidates=[i for i,p in enumerate(receipt["kept"]) if int(recovery.targets[i])==target and (p==0 if which=="first" else p in receipt["off_prefix"])]
    if not candidates:return None
    i=candidates[0];j=es[0]
    x=torch.stack((recovery.features[i],teacher.features[j]));y=torch.tensor([target,eos],dtype=torch.long)
    fingerprint=data_sha256(dict(teacher=teacher.prefill_sha256,recovery=recovery.prefill_sha256,selection=which,indices=(i,j)))
    return TrainingCapture(teacher.case_id,teacher.family_id,teacher.split,fingerprint,teacher.vocabulary,teacher.coordinates_sha256,x,y,2,teacher.physical_ticks+recovery.physical_ticks,0)
