# SPEECH-006 source excerpts

These are static candidate locations only. They were not validated as the dynamic first divergence.

## `flat.py` — training wrapper and reward/query order

```python
3485:     def train_wave_with_neuromodulator_reward(self, pairs: List[TokenizedDialogPair],
3486:                                              wave_idx: int = 1,
3487:                                              training_modules=None) -> Dict[str, object]:
3488:         life = getattr(self, "life", None)
3489:         if life is None:
3490:             return self._train_wave_with_neuromodulator_reward(
3491:                 pairs, wave_idx, training_modules=training_modules)
3492:         previous = life.training_active
3493:         life.training_active = True
3494:         try:
3495:             result = self._train_wave_with_neuromodulator_reward(
3496:                 pairs, wave_idx, training_modules=training_modules)
3497:             result["organism"] = life.telemetry(self)
3498:             result["chemistry_actuation"] = dict(self.last_chemistry_actuation)
3499:             return result
3500:         finally:
3501:             life.training_active = previous
3502: 
```

```python
3714:                 living = self.measure_living_state()
3715:                 chem_state = self.chemistry.update(**living, rpe=rpe, dt_ms=1.0)
3716:                 self.chemistry.s.lactate = max(0.85, self.chemistry.s.lactate)
3717:                 raw_f_mod = float(self.chemistry.f_mod(energy_ok=1.0))
3718:                 f_mod = max(0.25, min(2.2, raw_f_mod * 2.2))
3719:             else:
3720:                 rpe = life.training_reward(self, pair.quality_reward_hint)
3721:                 chem_state = self.chemistry.s
3722:                 applied_bundle = life.modulator_bundle(self)
3723:                 raw_f_mod = float(self.chemistry.f_mod(energy_ok=1.0))
3724:                 f_mod = min(2.2, float(applied_bundle["f_mod"]) * 2.2)
3725: 
3726:             da_levels.append(chem_state.da)
3727:             ach_levels.append(chem_state.ach)
3728:             f_mods.append(f_mod)
3729:             raw_f_mods.append(raw_f_mod)
3730:             self.cumulative_da_reward += rpe
3731: 
3732:             # Provenance is observed training data, never reverse-invented from weights.
3733:             if learn_hippocampus:
3734:                 pair_record_indices[-1] = self._record_observed_training_pair({
3735:                     "prompt": self.decode_tokens(s_ids).strip(),
3736:                     "response": self.decode_tokens(r_ids).strip(),
3737:                     "source": pair.source_dataset, "split": "train", "status": "observed",
3738:                     "pair_id": pair_status["pair_id"],
3739:                     "training_status": "observed",
3740:                     "observed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
3741:                 })
3742:             prompt = self.decode_tokens(s_ids).strip()
3743:             q_vec, _, _ = self._prepare_language_query(
3744:                 prompt, q_vec, use_ngrams=self.use_ngrams, fast=True,
3745:                 hippocampal_learning_override=learn_hippocampus)
3746:             # Store the same query pole that inference passes to episodic
3747:             # retrieval after _prepare_language_query has resolved clauses.
```

## `flat.py` — evaluation context

```python
1604:     def evaluation_context(self):
1605:         """Read-only evaluation, including nested contexts and exceptional exits.
1606: 
1607:         Suppress local plasticity and evidence/role writes *during* evaluation;
1608:         restore all dynamic compartments, telemetry, caches and RNG afterwards.
1609:         """
1610:         # ЛЁГКИЙ снимок: большие матрицы не клонируются (в оценке
1611:         # пластичность выключена), их неизменность проверяется по
1612:         # счётчикам версий. Полный клон дерева стоил ~9 ГБ RAM.
1613:         versions: Dict[int, Tuple[torch.Tensor, int]] = {}
1614:         snapshot = self.export_runtime_state(reuse_tensors=True, versions=versions)
1615:         backup_dir = None
1616:         backup_path = None
1617:         large_tensor_backups: Dict[int, Dict[str, object]] = {}
1618:         if versions:
1619:             backup_dir = tempfile.TemporaryDirectory(prefix="ziwago_eval_rollback_")
1620:             backup_path = Path(backup_dir.name) / "large_runtime_tensors.bin"
1621:             try:
1622:                 large_tensor_backups = _write_runtime_tensor_backups(versions, backup_path)
1623:             except BaseException:
1624:                 backup_dir.cleanup()
1625:                 raise
1626:         version_paths: Dict[int, str] = {}
1627:         pending_tensor_ids = set(versions)
1628:         visited_snapshot_nodes = set()
1629: 
1630:         def locate_versioned_tensors(value, path="$runtime"):
1631:             if not pending_tensor_ids:
1632:                 return
1633:             if isinstance(value, torch.Tensor):
1634:                 tensor_id = id(value)
1635:                 if tensor_id in pending_tensor_ids:
1636:                     version_paths[tensor_id] = path
1637:                     pending_tensor_ids.remove(tensor_id)
1638:                 return
1639:             if isinstance(value, dict):
1640:                 node_id = id(value)
1641:                 if node_id in visited_snapshot_nodes:
1642:                     return
1643:                 visited_snapshot_nodes.add(node_id)
1644:                 for key, child in value.items():
1645:                     locate_versioned_tensors(child, f"{path}.{key}")
```

## `integrated.py` — training reward

```python
1714:     def training_reward(self, core, quality: float):
1715:         rpe = float(quality) - self.reward_baseline
1716:         self.reward_baseline += 0.05 * rpe
1717:         core.chemistry.reward(rpe)
1718:         self.reward_events += 1
1719:         return rpe
1720: 
```
