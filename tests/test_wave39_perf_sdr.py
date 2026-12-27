"""CPU SDR dispatch and compiler experiment with historic independent reference."""
import copy
import pytest
import torch
from unittest.mock import patch
from ziwago.core.sdr import HashedCorticalSDREncoder
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from test_wave37_perf_vsa import fixture

def reference_hash_encode(self, token_ids: torch.Tensor, learn: bool = False, lr: float = 0.01) -> torch.Tensor:
    """Быстрое O(M * W) разреженное кодирование батча ID токенов [B] → SDR [B, N_sdr]."""
    if token_ids.dim() == 0:
        token_ids = token_ids.unsqueeze(0)
    if token_ids.device != self.micro_weights.device:
        # Token IDs are metadata inputs, not learned state. Keep them on
        # the encoder's owner device so callers such as the BPE VSA binder
        # can pass their natural CPU IDs after Flat.to(cuda). The encoded
        # SDR remains on the encoder device and is consumed there.
        token_ids = token_ids.to(device=self.micro_weights.device)
    t_long = token_ids.long().view(-1, 1) + 1  # [B, 1], смещение от 0
    bsz = t_long.shape[0]

    # 1. Двойное универсальное хэширование с битовым перемешиванием (xorshift mix):
    #    гарантирует независимые траектории (h1 + w * h2_odd) mod 256 в каждой из M=8 гиперколонок
    h1_raw = t_long * self.hash_primes.unsqueeze(0) + self.hash_offsets.unsqueeze(0)
    h1 = (h1_raw ^ (h1_raw >> 13) ^ (h1_raw >> 7)).abs()
    h2_raw = t_long * self.hash_primes2.unsqueeze(0) + (self.hash_offsets.unsqueeze(0) * 31)
    h2 = ((h2_raw ^ (h2_raw >> 11) ^ (h2_raw >> 5)).abs() * 2 + 1)  # всегда нечётный шаг (взаимно прост с 256)

    start_bins = h1 % self.bins_per_module  # [B, M]
    step_bins = h2 % self.bins_per_module   # [B, M]

    # 2. Непересекающееся псевдослучайное подмножество W = 16 миниколонок: [B, M, W]
    w_idx = self.window_arange.view(1, 1, -1)
    win_bins = (start_bins.unsqueeze(-1) + w_idx * step_bins.unsqueeze(-1)) % self.bins_per_module

    # 3. Детерминированная фазовая модуляция внутри подмножества W (без O(V) таблицы):
    phase_key = (((h1 >> 8) ^ (h2 >> 4)) % self.d_micro).unsqueeze(-1)  # [B, M, 1]
    mod_idx = torch.arange(
        self.n_modules, dtype=torch.long, device=self.micro_weights.device
    ).view(1, self.n_modules, 1)
    local_scores = self.micro_weights[mod_idx, win_bins, (phase_key + w_idx * 5) % self.d_micro]

    # 4. Локальный k-WTA внутри каждого окна размера W = 16: [B, M, k]
    top_vals, top_local_idx = local_scores.topk(self.active_per_module, dim=-1)
    winner_bins = torch.gather(win_bins, dim=-1, index=top_local_idx)  # [B, M, k]
    winner_channels = (phase_key + top_local_idx * 5) % self.d_micro
    global_indices = (winner_bins + self.module_base.unsqueeze(-1)).reshape(bsz, -1)  # [B, M*k]

    sdr = torch.zeros(bsz, self.n_sdr, dtype=torch.float32, device=token_ids.device)
    sdr.scatter_(1, global_indices.to(token_ids.device), 1.0)

    if learn:
        # Локальное Хеббовское укрепление выигравших синаптических ядер
        with torch.no_grad():
            # Обновляем ровно те фазовые каналы, которые участвовали в local_scores.
            # accumulate=True сохраняет сумму, если разные токены выбрали один индекс.
            self.micro_weights.index_put_(
                (mod_idx.expand_as(winner_bins), winner_bins, winner_channels),
                lr * (1.0 - top_vals),
                accumulate=True,
            )
        self.learn_updates += 1
    return sdr



def same(a,b):
    assert a.dtype==b.dtype and a.shape==b.shape
    assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


@pytest.mark.parametrize('learn',[False,True])
@pytest.mark.parametrize('batch',[1,4,64,256])
def test_exact_hash_encode(learn,batch):
    a=HashedCorticalSDREncoder(seed=21);b=copy.deepcopy(a)
    x=torch.randint(0,50257,(batch,),generator=torch.Generator().manual_seed(7))
    for _ in range(3):
        av=a.micro_weights._version;bv=b.micro_weights._version
        same(reference_hash_encode(b,x,learn=learn),a.encode_tokens(x,learn=learn))
        assert data_sha256(export_runtime_tree(a))==data_sha256(export_runtime_tree(b))
        assert a.micro_weights._version-av==b.micro_weights._version-bv


@pytest.mark.parametrize('case',['normal','high_dynamic','signed_zero','nonfinite','duplicate_address','strided'])
def test_cpu_batch_compiler_exact(tmp_path,case):
    e=fixture(tmp_path);g=torch.Generator().manual_seed(7)
    if case=='high_dynamic':e.w_proj.copy_(torch.randn(e.w_proj.shape,generator=g)*torch.pow(2.,torch.randint(-25,25,e.w_proj.shape,generator=g)))
    elif case=='signed_zero':e.w_proj[::3,::2]=-0.
    elif case=='nonfinite':e.w_proj.view(torch.int32)[0,0]=0x7FC00001
    elif case=='duplicate_address':e.base_active_bins[0,0,1]=e.base_active_bins[0,0,0]
    elif case=='strided':e.w_proj=e.w_proj.T.contiguous().T
    ids=[0,1,2,3,4,5,7,9]*17
    before=data_sha256(export_runtime_tree(e))
    same(e.compile_cortical_table(ids),e.compile_cortical_table(iter(ids),batched_projection=True))
    same(e.compile_cortical_table([]),e.compile_cortical_table([],batched_projection=True))
    assert data_sha256(export_runtime_tree(e))==before


def test_compiler_default_does_not_batch(tmp_path):
    e=fixture(tmp_path);ids=[0,1,2,3]*17;stack=torch.stack;captured=[]
    def monitor(tensors,*args,**kwargs):
        if len(tensors)>0 and tensors[0].dtype==torch.long:captured.append(len(tensors))
        return stack(tensors,*args,**kwargs)
    with patch.object(torch,'stack',monitor):
        a=e.compile_cortical_table(ids);assert not captured
        b=e.compile_cortical_table(ids,batched_projection=True);assert captured==[64,4]
    same(a,b)


def test_custom_bpe_cycle_and_non_topological_dag(tmp_path):
    e=fixture(tmp_path)
    # 3->4 is non-descending, but this custom acyclic graph is valid; repeated
    # subtrees must preserve multiplicity and original left-right ordering.
    e.bpe_children={3:(4,4),4:(1,0)}
    assert e.decompose_to_base_tokens(3)==[1,0,1,0]
    before=data_sha256(export_runtime_tree(e));assert e.encode_token_id(3).numel()==e.n_sdr
    assert data_sha256(export_runtime_tree(e))==before
    for tree in ({3:(3,0)},{3:(4,0),4:(3,1)}):
        e.bpe_children=tree;before=data_sha256(export_runtime_tree(e))
        with pytest.raises(ValueError,match='Cyclic BPE decomposition'):
            e.encode_token_id(3)
        assert data_sha256(export_runtime_tree(e))==before
