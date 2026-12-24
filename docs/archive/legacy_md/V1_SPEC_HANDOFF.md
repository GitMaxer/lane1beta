# V1_SPEC_HANDOFF — бриф для Frontier-модели (векторный эталон v1.0)

Дата подготовки: 2026-11-17. Роль этого файла: дать всё для реализации
`ziwago/v1_spec/` без навигации по проекту. **Изоляция:** пакет НЕ импортирует
`ziwago.organism.flat/integrated`, `ziwago_assistant`, не читает/пишет чекпоинты.
Проверено: `import ziwago.v1_spec.{state,memory,decoder}` → organism_leak=`[]`.
Математику v1.0 пишет Frontier-модель; здесь только среда, данные, baseline.

## 1. Дерево созданного пакета
```
ziwago/v1_spec/
├── __init__.py            # докстринг-заглушка, без логики
├── state.py               # r_t грамматика / h_t порядок / a_t истощение / l_t контекст
├── memory.py              # M=256 слотов, M_a=32 аттрактора, K_mem=32
├── decoder.py             # сдвиг-инвариантный рекуррентный декодер, L_max=32
└── assets/
    └── config_v1.0.yaml   # все константы + пути UD EWT + версия Stanza + SHA-256
docs/V1_SPEC_HANDOFF.md    # этот файл
```
Константы (config_v1.0.yaml, проверено yaml.safe_load): d=128, d_h=32, d_l=32,
R=9, M=256, M_a=32, K_mem=32, gamma=10, lambda=0.8, theta_a=0.5, L_max=32,
k_roll_max=31, seeds=[42,43,44], p_noise=[0.0,0.05,0.10,0.20,0.30],
bootstrap_n=10000, bootstrap_seed=2025.

## 2. Интерпретатор и pytest
- Python: `C:\Python314\python.exe` (3.14.6). pytest 9.1.1, pyyaml 6.0.3.
- Лёгкие unit-тесты v1_spec (без лимитера):
  `C:\Python314\python.exe -m pytest tests/ -q -k v1_spec`
- Тесты добавляет Frontier-модель в `tests/` (каталог существует).

## 3. Зависимости: Stanza + UD EWT 2.15 (проверено, не предположено)
- **Stanza 1.8.2** установлен (добавлены только stanza+emoji-2.16.0; torch/numpy/
  protobuf НЕ менялись). Пакет: `C:\Users\yarma\AppData\Roaming\Python\Python314\site-packages\stanza`.
  torch 2.14.1+cu130, numpy 2.5.1, protobuf 7.35.1 — без изменений.
- **Модель en** (1.1 ГБ, на D:): `D:/Ziwago18-storage/data/stanza_resources/en/`
  - lemma (лемматизатор): `lemma/combined_nocharlm.pt`
    sha256=`9f586cdaa722a5b58453b6ba8c3a102a1973dea8722b2aac11b808d170c9b610`
  - pos: `pos/combined_charlm.pt` sha256=`af44da5e7e0e22a6d99d3b6e8932d3b3d630dd63d370b9819f6d598edae1ef61`
  - tokenize: `tokenize/combined.pt` sha256=`71bbc746b53227e43644f665261e6f06204f20f75d02d457a6a9dc39b671da8f`
  - charlm pretrain (нужен pos): `forward_charlm/1billion.pt`, `backward_charlm/1billion.pt`.
  - Лемматизатор проверен вживую: tardigrades→tardigrade, producing→produce,
    proteins→protein (UPOS корректны), exit 0, пик RAM 2.97 ГБ.
- **UD EWT 2.15** источник: `https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/r2.15/`
  каталог `D:/Ziwago18-storage/data/ud_ewt_2.15/`:
  | split | файл | bytes | sentences | sha256 |
  |---|---|---|---|---|
  | train | en_ewt-ud-train.conllu | 14190227 | 12544 | `a049fc40822e21593ff89ccd0a4b081443f09fae71b61f813c624aa598f6c566` |
  | dev | en_ewt-ud-dev.conllu | 1804172 | 2001 | `14a82ce2c4c4648c3e7c4efc76872c85c5f4c39643fcb7f9c91a45a58157a270` |
  | test | en_ewt-ud-test.conllu | 1803651 | 2077 | `0612e45914359e4b36d187ef2bfeaf66fc8933210925be985c5fbf6a9e311036` |
  Формат CoNLL-U валиден (10 колонок, lemma заполнена, enhanced `Cxn=` = r2.15).

## 4. Совместимость torch 2.14 ↔ stanza 1.8.2 (КРИТИЧНО)
stanza 1.8.2 грузит модели через `torch.load` БЕЗ `weights_only=False`; torch≥2.6
по умолчанию `weights_only=True` → `UnpicklingError` на numpy-pretrain
(`numpy.core.multiarray._reconstruct`). Проверенный шим — ЛОКАЛЬНО вокруг
`stanza.Pipeline` (модели Stanford доверенные), НЕ глобально (не трогать загрузку
чекпоинтов организма):
```python
import functools, torch, stanza
_orig = torch.load
@functools.wraps(_orig)
def _trusted(*a, **k):
    k.setdefault("weights_only", False); return _orig(*a, **k)
torch.load = _trusted
try:
    nlp = stanza.Pipeline("en", model_dir=r"D:/Ziwago18-storage/data/stanza_resources",
                          processors="tokenize,pos,lemma", download_method=None)
finally:
    torch.load = _orig
```
Альтернатива: `torch.serialization.add_safe_globals([numpy.core.multiarray._reconstruct, ...])`.

## 5. Legacy `pos_idx`-ключ — baseline для A/B (git HEAD, до h_t+Q_rem)
Источник: `ziwago/cognition/language/readout.py:66-76` и
`parts/readout_math.py:279-298` (git HEAD). Размерности legacy ОТЛИЧАЮТСЯ от v1.0
(d_vec=64, d_dend=8192, max_pos=64). `roll(x,k)`=`torch.roll(x,shifts=k,dims=0)`.
```python
# инициализация позиционного ключа (readout.py:66-76)
__init__(d_vec=64, d_dend=8192, max_pos=64, seed=1405)
g = torch.Generator().manual_seed(1405)
pos_phase_vecs = F.normalize(torch.randn(max_pos, d_vec, generator=g), p=2, dim=-1)   # [64,64]
w_basal_branch = F.normalize(torch.randn(d_vec*4, d_dend, generator=g), p=2, dim=0)*2.5  # [256,8192]

# compute_dendritic_plateau_state(readout, v_prev2, v_prev1, v_cur, pos_idx:int, q_vec)
p_vec   = readout.pos_phase_vecs[min(pos_idx, readout.max_pos - 1)]   # АБСОЛЮТНАЯ позиция
b_holo1 = roll(v_prev1,2) * roll(v_cur,1) * p_vec * q_vec
b_holo2 = roll(v_prev2,3) * roll(v_cur,1) * roll(q_vec,4)
b_holo3 = v_cur * p_vec * roll(q_vec,2)
b_holo4 = roll(v_prev1,1) * p_vec * q_vec
holo_in = F.normalize(cat([b_holo1,b_holo2,b_holo3,b_holo4]), p=2, dim=0)   # 256
raw     = F.relu(holo_in @ readout.w_basal_branch)                          # 8192
topv,topi = torch.topk(raw, k=min(32, readout.d_dend))
sparse  = torch.zeros_like(raw); sparse.scatter_(0, topi, topv*topv)
return F.normalize(sparse, p=2, dim=0)                                      # d_nmda
```
Суть A/B: legacy привязан к АБСОЛЮТНОЙ позиции (clamp 63) → одно слово на разных
позициях = разная фаза → НЕ сдвиг-инвариантен. v1.0 (h_t порядок + a_t истощение)
сдвиг-инвариантен. Сравнивать на ОДНИХ примерах UD EWT, каждый со своими dims.

## 6. Тяжёлые тесты — только через tools/limited_run.py
Текущий лимит (замер 2026-11-17): total 15.9 GiB, свободно ~6.3 GiB →
cap = min(55%×total, 85%×free) ≈ **5.35 GiB** (динамический). CPU cap 50% (8/16).
```
PYTHONIOENCODING=utf-8 PYTHONUTF8=1 python tools/limited_run.py \
  --ram-pct 55 --ram-free-pct 85 --cpu-pct 50 \
  --log D:/Ziwago18-storage/<run>.log -- python -m pytest tests/<v1_spec>.py -q
```
Правила: RAM/VRAM/CPU ≤85%; обучение и pytest НЕ одновременно; runtime убивает
процессы ~40 мин; тяжёлые данные на D:. Отрицательный результат показывать прямо.

## 7. Гарантия нетронутости (подтверждено измерением)
- Старый код НЕ менялся в этой сессии подготовки: mtime flat.py=04:40:34,
  integrated.py=04:40:14, ziwago_assistant.py=04:40:21 (правки прошлого шага,
  до создания v1_spec в 05:10). Новых записей в них не было.
- Мастер intact: `D:/Ziwago18-storage/Archive/cleanslate_20261112/master/ziwago_v18_1_genesis_omniscient_master.pt`
  sha256=`cb97c8691869af0655b144bf56e904bfb6cae78d8f8eb2213b282441d76592e0`
  (СОВПАДАЕТ с эталоном AGENTS.md), mtime 2026-11-06, 1322796291 bytes.
- git status: ни одного изменённого `.pt`; новых `.pt` сегодня не создано.
- Добавлены ТОЛЬКО: `ziwago/v1_spec/*`, `docs/V1_SPEC_HANDOFF.md`, данные на D:.