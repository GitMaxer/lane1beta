# G11 — две квалифицированные когорты: знание связи vs повторяющиеся формулировки

Перегруппировка уже опубликованных независимых актуальных аудитов seed4051 (`b06756a...`) и seed4057 (`02bf1a2...`), без нового owner, fit или тестирования. Каждая known identity-badge × requested literal role имеет четыре наблюдения: train, unseen partners, unseen grammar, both. Не считаем эти четыре реализации независимыми фактами. В исходной задаче один badge соответствует личности вне зависимости от роли.

| Метод | Полностью правильная связь 4/4 (включая natural EOS) | Прочие 0/1/2/3 правильных формулировок |
|---|---:|---|
| Stock | 2/16 | 8/0/5/1 |
| Key-only | 7/16 | 9/0/0/0 |
| Same-angle common sham | 9/16 | 7/0/0/0 |
| Source cue | 12/16 | 4/0/0/0 |

У всех 4/4 связей именно genuine newly acquired 4/4 (pristine eventful incorrect → actual new correct content+EOS), не только post exact. Source vs matched sham: source-only 5, sham-only 2 (одна identity seed4051 в обеих ролях), both7, neither2. Это усиливает интерпретацию 36/48 vs27/48 held formulations как gain устойчивых связей, **не как 48 независимых знаний**. Не универсальный эффект: некоторые факты приобретаются sham, но не source.

Назначенная grammar помогает выбрать participant; существующие тесты не доказывают, что у одной и той же личности имеются две разные скрытые роли-свойства. Для этого полезен отдельный свежий role-specific hidden-fact эксперимент с одинаковыми BPE-частотами и зеркальным назначением меток, одной pristine snapshot, одинаковыми source cue/common sham, независимыми парами/грамматикой и предыдущим знанием только если оно отдельно квалифицировано. Этот next test нельзя подменять библиотекой ролей или произвольным внешним responder. V20 остаётся distinct экспериментом стабильного identity anchor + adaptive role axis, не новым hidden-role fact corpus.

Воспроизводимость: `group_g11_links.py --audit4051 <published audit-4051.json> --audit4057 <published audit-4057.json> --out <new json>`. Скрипт проверяет точные SHA256 опубликованных аудитов и все source strata. Исходные evidence не изменены.
