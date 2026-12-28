# CAM XLIII — независимая аттестация сохранённого native sensory owner

**Статус:** explicit read-only admission до certified sensory query. Default-off behavior не изменён. Не G3.

## Механизм

XXXIII–XXXV подтвердили actual native pre-grid sensory anchors и сертифицированный decision search. Теперь проверка сохранённых знаний после настоящего native checkpoint restore: independent manifest фиксирует exact runtime source SHA, learned owner SHA (CA3 auto/assoc/seq weights, episode rows, native DHT episode/slot codes, raw anchor ledger, native write count/width), отдельно ledger SHA, sorted source address/row/input/receipt hashes. Проверяется полная однозначная связь каждого реального resident episode с actual DHT address и текущей raw sensory записью. Никаких inferred facts или импорта неизвестной памяти.

`sensory_read_trial` получает необязательную пару manifest+expected_manifest_sha256. Если предоставлена только одна часть, source/owner отличается, адрес устарел или содержимое испорчено, scope отклоняется **до физического read tick**. Если пара отсутствует, прежний research scope не изменён. На успехе строится прежний transient certified index из актуальных owner vectors; сам index не сериализован. SHA — identity/integrity при независимо доверенном pin, не аутентификация сама по себе и не гарантия фактической истинности данных. Scope ограничен малым native owner, CPU; никакой перенос G3.

## Реальный нативный эксперимент

9 независимо инициализированных tiny embedded organisms seed17/31/53 × native loads16/32/64, EC width64. Регистрируем штатные native vocabulary columns для формальной checkpoint validation, **без языкового обучения**. Реальная `core.life.hippo.tick` DualHippocampus с native episodic writer, actual DHT store и explicit sensory-write attestation:
- 336 фактических dual/CA3 learning ticks и 336 native distinct rows/address receipts; full Life chemistry clock не продвинут (это embedded hippocampal ticks, не full Life).
- Реальный native `save_self_contained_checkpoint` / `load_self_contained_checkpoint`, 9 файлов 6,176,857–6,439,257 B. 408 read queries до и 408 после restore = 816 действительных dual/CA3 ticks.
- Все **408/408** decisions и raw output hashes совпали после restore. Frozen threshold .75 / margin .2, noisy queries .35, 336/336 known правильных, 0/72 unknown source admission, 0 known ошибок/abstentions. Это synthetic random sensory codes, не semantic speech.
- 336 точных cosine evaluations вместо 18,816 exhaustive (−98.2143%) на руку + 18,816 bound evaluations; не claim ускорения всего организма. Independent audit заново вычисляет все full-cosine ranks по исходным deterministic native stimuli, совпадение 408/408.
- **45/45** отрицательных admission trials (9 fixture × wrong manifest hash, wrong source pin, wrong owner pin, изменённый raw anchor, stale DHT address) отклонены до actual read; state digest/ticks unchanged, без попыток реконструкции.

Source SHA 85e76029a39c897c89bc61595c8d08ad2555a2b2552f8ce9b7280fc31014247d. Raw [gzip JSON](cam_phase43_native_sensory_manifest_2026-12-28.json.gz) SHA 9dc0c70f751817b426eb4e5f9ad8203c76561094fc6a61c18735c6aa99e709e9, independent [audit](cam_phase43_native_sensory_manifest_audit_2026-12-28.json) SHA 38a92d06c27f99a751fb1285abf20c8e13b95754f00930ddfe0bce326db5f6f9. Reproducible unit negative controls and native probe, no change main/master.

## Первичные источники

- [IPFS content identifiers](https://docs.ipfs.tech/concepts/content-addressing/) and [Merkle DAG](https://docs.ipfs.tech/concepts/merkle-dag/): independently pinned content identity, not importing network or claiming cryptographic authorship.
- [2026 developmental emergence of sparse CA3 connectivity](https://www.nature.com/articles/s41467-026-71914-x): content-addressed pattern completion.
- [2026 CA3 connectomics](https://www.nature.com/articles/s41593-026-02388-9): DG/CA3 separation/completion pathways.
- [2026 Structured Episodic Event Memory](https://aclanthology.org/2026.acl-long.277/) and [MAGMA](https://aclanthology.org/2026.acl-long.1709/): typed provenance/evidence; здесь real native memory receipt, не внешний LLM.

G3_tested=false; release_permitted=false.

Regression: CPU contracts + CAM 3311 passed, 8 skipped, 15 subtests; NightLab + generation seam 1007 passed. No G3.
