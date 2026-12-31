# M459 — последовательная физическая композиция отдельно выученных навыков (diagnostic)

M458: 456101 phase_split получил 8/12 изолированных single lessons; 8/18 untrained joints имеют оба отдельно проверенных constituent prompts, но stock joint generator 0/18 (0/8 qualified). M459 повторяет тот же lesson schedule и объективно ту же acquisition 8/12. Для этих 8 eligible пар readback управляется видимым порядком двух source clauses, а не меткой ответа. Каждый сегмент — самостоятельный настоящий native greedy rollout, на полном словаре, без подсказки, без EOS override. Переход к следующему сегменту только после фактического nonempty EOS и при оставшемся глобальном decision budget=4. Это **два native сегмента**, не одна свободная joint реплика и не квалификация HMT-7 adaptive route.

Первоначальный запуск отказал при попытке capture_native_checkpoint внутри evaluation: защита quiescent original сработала правильно, ordered arm ни один не выполнен. Исправлен внешний evaluator: один непрерывный owner context для continuous, два независимых evaluation rollback для reset; точные native fingerprints только на границах вне evaluation. Исходная ошибка/код сохранены.

| arm (8 пар) | правильные обе части | actual ticks | actual decisions |
|---|---:|---:|---:|
| continuous A→B | 6/8 | 160 | 32 |
| reset before each clause | 8/8 | 160 | 32 |
| intact wrong-source role | 1/8 | 160 | 32 |

Все 24 ветви выпустили два nonempty сегмента с настоящим EOS. Continuous clocks 720→730→740; reset отдельно 720→730 дважды. Во всех ветвях после эксперимента точный откат одного и того же owner. Нельзя объявить преимущество непрерывной динамики: 2/8 корректных ролей изолированно проиграны при переходе от первой к второй. На паре marble→stone второе слово стало silver, на обратной stone→marble стало velvet. При одной неправильной source control паре правильный текст случайно восстановился (влияние предшествующего состояния). Внешний план может перевызвать физиологически освоенный навык, но интерференция живого перехода остаётся. Никакого целевого токена/принудительной длины/EOS. Доказательство не переносится на полную свободную joint речь.

Следующий шаг: новая видимая source-пара, никогда не обученная совместно, route строится из TRAIN-only независимой factor law и двух действительных приобретённых source episode witnesses в разных контекстах; затем тот же измеряемый continuous/reset/wrong readback.
