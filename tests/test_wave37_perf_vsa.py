"""CPU base-source VSA exact comparisons; no native G3/checkpoint."""
import json
from typing import List
from unittest.mock import patch
import pytest
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256

def reference_bind(self, bins_list: List[torch.Tensor]) -> torch.Tensor:
    """Выполняет композиционное VSA-связывание (`Sparse Block-Codes` + циклический сдвиг)
    последовательности базовых морфемных кодов `[8, 5]` на лету:
      - Модули 0..2 удерживают головной и хвостовой базовые корни с позиционным циклическим сдвигом;
      - Модули 3..4 выполняют поблочное модульное связывание `(bin_a + bin_b + pos_shift) mod 256`;
      - Модули 5..7 подают связанный VSA-ключ в `HashedCorticalSDREncoder` (2048 нейронов, 40 активных)."""
    if len(bins_list) == 1:
        return bins_list[0].long()

    first_b = bins_list[0].long()
    last_b = bins_list[-1].long()
    device = first_b.device
    out_bins = torch.zeros(self.n_modules, self.active_per_module,
                           dtype=torch.long, device=device)

    # Модули 0..1: первый корень морфемы (префикс/основа)
    out_bins[0] = first_b[0]
    out_bins[1] = first_b[1]
    # Модуль 2: последний корень морфемы (суффикс/второй корень) с циклическим сдвигом +17
    out_bins[2] = (last_b[2] + 17) % self.bins_per_module

    # Модули 3..4: VSA модульное связывание всех компонентов дерева BPE по круговому сдвигу
    acc3 = first_b[3].clone()
    acc4 = first_b[4].clone()
    for pos, b_item in enumerate(bins_list[1:], start=1):
        b_long = b_item.long()
        acc3 = (acc3 + torch.roll(b_long[3], shifts=pos % self.active_per_module, dims=0) + pos * 13) % self.bins_per_module
        acc4 = (acc4 + torch.roll(b_long[4], shifts=(pos * 2) % self.active_per_module, dims=0) + pos * 29) % self.bins_per_module

    # Гарантируем ровно 5 уникальных активных бинов в каждом модуле
    for m_idx, acc in ((3, acc3), (4, acc4)):
        uniq: List[int] = []
        for v in acc.tolist():
            cand = int(v) % self.bins_per_module
            while cand in uniq:
                cand = (cand + 37) % self.bins_per_module
            uniq.append(cand)
        out_bins[m_idx] = torch.tensor(
            uniq[: self.active_per_module], dtype=torch.long, device=device)

    # Вычисляем композитный VSA-ключ и подаём его на вход HashedCorticalSDREncoder для модулей 5..7
    vsa_hash_key = 0
    for pos, b_item in enumerate(bins_list):
        vsa_hash_key = (vsa_hash_key * 1315423911 + int(b_item.long().sum().item()) + (pos + 1) * 2654435761) & 0x7FFFFFFF
    hashed_sdr = self.hashed_sdr.encode_tokens(
        torch.tensor([vsa_hash_key % self.vocab_size], device=device), learn=False)[0]
    for m in range(5, self.n_modules):
        m_slice = hashed_sdr[m * self.bins_per_module : (m + 1) * self.bins_per_module]
        out_bins[m] = m_slice.topk(self.active_per_module).indices.long()

    return out_bins



def fixture(tmp_path, bins=256):
    vocab={"a":0,"b":1,"c":2,"ab":3,"abc":4,"abab":5}
    vp=tmp_path/'vocab.json';mp=tmp_path/'merges.txt'
    vp.write_text(json.dumps(vocab));mp.write_text('#version: 0.2\na b\nab c\nab ab\n')
    return CompositionalVSABPEEncoder(str(vp),str(mp),n_base=3,n_sdr=bins*8,
        n_modules=8,active_per_module=5,d_out=64,seed=19)


@pytest.mark.parametrize('length',[1,2,3,5,8,16,32,64,512,513])
@pytest.mark.parametrize('canonical',[True,False])
def test_exact_vsa_bind(tmp_path,length,canonical):
    enc=fixture(tmp_path);gen=torch.Generator().manual_seed(7+length)
    batch=torch.randint(0,256,(length,8,5),generator=gen,dtype=torch.uint8)
    leaves=list(batch) if canonical else [x.long() for x in batch]
    before=data_sha256(export_runtime_tree(enc));versions=[x._version for x in leaves]
    assert torch.equal(reference_bind(enc,leaves),enc._vsa_bind_bins(leaves))
    assert data_sha256(export_runtime_tree(enc))==before
    assert [x._version for x in leaves]==versions


def test_exact_native_bpe_and_cortical_table(tmp_path):
    enc=fixture(tmp_path);ids=[0,1,2,3,4,5,7,9]
    before=data_sha256(export_runtime_tree(enc))
    with patch.object(CompositionalVSABPEEncoder,'_vsa_bind_bins',reference_bind):
        bins=[enc._token_bins(i) for i in ids];sdr=[enc.encode_token_id(i) for i in ids]
        vec=[enc.project_token_to_cortex(i) for i in ids];table=enc.compile_cortical_table(ids)
    for i,b,s,v in zip(ids,bins,sdr,vec):
        assert torch.equal(b,enc._token_bins(i));assert torch.equal(s,enc.encode_token_id(i))
        assert torch.equal(v.view(torch.uint8),enc.project_token_to_cortex(i).view(torch.uint8))
    assert torch.equal(table.view(torch.uint8),enc.compile_cortical_table(ids).view(torch.uint8))
    assert data_sha256(export_runtime_tree(enc))==before


def test_custom_collision_orbit_fails_closed_in_actual_encode(tmp_path):
    enc=fixture(tmp_path,bins=37)
    # Two distinct five-bin rows produce the same accumulated address five
    # times. +37 mod 37 leaves the collision candidate unchanged forever.
    a=torch.arange(5,dtype=torch.uint8);b=torch.empty_like(a)
    for j in range(5): b[(j-1)%5]=(5-int(a[j])-13)%37
    assert a.unique().numel()==b.unique().numel()==5
    enc.base_active_bins[0,3]=a;enc.base_active_bins[1,3]=b
    assert enc.decompose_to_base_tokens(3)==[0,1]
    before=data_sha256(export_runtime_tree(enc))
    with pytest.raises(ValueError,match='collision probe exhausted'):
        enc.encode_token_id(3)
    assert data_sha256(export_runtime_tree(enc))==before


def test_custom_orbit_existing_valid_bind_unchanged(tmp_path):
    enc=fixture(tmp_path,bins=37)
    a=torch.arange(5,dtype=torch.long).repeat(8,1)
    # Rows 3 and 4 can produce no duplicates; this case must not be rejected
    # merely because the modulus shares a factor with the probing stride.
    b=torch.arange(5,dtype=torch.long).repeat(8,1)
    assert torch.equal(reference_bind(enc,[a,b]),enc._vsa_bind_bins([a,b]))


def test_uint8_base_address_geometry_rejects_truncation(tmp_path):
    with pytest.raises(ValueError,match='1–256 bins'):
        fixture(tmp_path,bins=257)


def test_oov_module6_orbit_fails_closed(tmp_path):
    enc=fixture(tmp_path,bins=37);enc.vocab.pop('ab');enc.vocab.pop('abc');enc.vocab.pop('abab')
    # Force module-6 support pair whose established top-k order contains
    # colliding sums. Avoid unrelated earlier VSA module3/4 validation by
    # testing the downstream OOV probe independently.
    gen=torch.Generator().manual_seed(7)
    found=None
    for _ in range(100):
        rows=torch.zeros(2,37)
        for i in range(2): rows[i,torch.randperm(37,generator=gen)[:5]]=1
        idx=rows.topk(5,dim=-1).indices
        if ((idx[0]+idx[1]+11)%37).unique().numel()<5:
            found=rows;break
    assert found is not None
    a=torch.zeros(2,296);a[:,6*37:7*37]=found
    with patch.object(enc,'encode_token_id',lambda token:a[token]), \
         patch.object(enc,'_vsa_bind_bins',lambda leaves:torch.zeros(8,5,dtype=torch.long)):
        with pytest.raises(ValueError,match='collision probe exhausted'):
            enc.decompose_oov_word('ab')
