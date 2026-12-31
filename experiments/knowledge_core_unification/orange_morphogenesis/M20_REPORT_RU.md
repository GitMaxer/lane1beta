# M20 — обнаружение геометрии через наблюдаемые вмешательства
Base: Wave16 `635879821aae99caf09a74582ff2cbde66fcccaf`; Orange merge `e308b79`.
Wave16 сохранён byte-exact для всех shared paths, 1027 Orange-only paths сохранены. 22 Orange + 5 Wave16 shared tests PASS после корректного package-qualified вызова. Main не изменён.

**Гипотеза.** Из одного BPE нельзя восстановить причинное значение нового понятия без наблюдений. Пусть наблюдаются независимые пары (x^{-}, x^{+}), с фактически произнесённой фразой (k), без семантического ID, координат истинной оси и типа перехода. (Delta=x^{+}-x^{-}). Группируем нормированные (Delta) по complete-link antipodal cosine; знаковая ориентация и величина привязываются к фразе только при независимой CAL. Предсказание композиции (sum_j s_j m_j u_{c_j}), без исполнения действия. Узнаваемые фразы — реальные BPE ID, а не наученная 64D маршрутизация. Никаких новых утверждений о произвольном языке, физиологии или полном организме.

Источники мотивации: [G2L2, NeurIPS 2021](https://papers.neurips.cc/paper_files/paper/2021/hash/4158f6d19559955bae372bb00f6204e4-Abstract.html), [gSCAN, NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/hash/e5a90182cc81e12ab5e72d66e0b46fe3-Abstract.html), [LARS-VSA](https://arxiv.org/abs/2405.14436). Это не их воспроизведение.

## Результаты
18 панелей: 3 свежих seed × 256/512D × noise (.03/.12/.30); искусственная среда с шестью неизвестными ортогональными направлениями, 24 фразы (4 на ось), отдельные оси, произвольные начальные состояния, неизвестный/нулевой/конфликтный ключ и mixed-source nuisance. Не передаём генераторные labels в fit. GPT2 tokenizer и native VSA owner pins проверены (VSA-выходы в этот этап не подаются). 108 FIT + 78 CAL source groups на панель; 216 held single/unseen compositions, 31 OOD; сравнение с dense per-phrase mean при **одинаковом admission gate**.

| Норма шумового вектора (ожидание) | Held ошибка ≤0.15 | Refusal | OOD false | Медиана panel median error, shared axis / flat |
|---|---:|---:|---:|---:|
| .03 |1296/1296|0|0/186|.01080 / .02565|
| .12 |1296/1296|0|0/186|.04465 / .10262|
| .30 |0/1296|1288|0/186|.18735 / .14730 (только две panels с предсказанием) |

На малом/среднем шуме 7 направлений (6 истинных + 1 mixed без квалифицированных фраз), 24/24 квалифицированных фраз. 256D: 6144 dense→1864 axis+numeric tuple values; 512D:12288→3656, ~3.3× только numeric representation, не включая source receipt ledger/BPE/directory, не RAM. Одинаковая информация в flat baseline; ошибка уменьшилась вследствие pooling наблюдений нескольких aliases, не из-за размерности самой по себе.
После коррекции той же фразы свежими наблюдениями, прежний digest отказывается; у 276 прочих квалифицированных ключей измерен дрейф до .02042 (полная повторная fit, не exact protected retention). На высоком шуме нет квалифицированного результата. M21 должен отделить выбор candidate cluster от CAL и устранить глобальное переобучение при локальной коррекции. Source groups declared by simulator, не реальная аутентификация и не HKB-owner integration.
Тесты M20 3/3 PASS. Команда: `python -m experiments.knowledge_core_unification.orange_morphogenesis.benchmark_intervention_geometry --assets <root> --out <json>`. Полный результат `M20_INTERVENTION_RESULTS.json`.
