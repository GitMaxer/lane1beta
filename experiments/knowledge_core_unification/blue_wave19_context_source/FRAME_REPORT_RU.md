# Wave19C — adaptive typed frame и резервируемая геометрия

Два seed11303/11311. FIT-only source rank: identity2, marker2, context2, relation2, identity×marker3, context×relation4, context delta2 = 17 наблюдаемых направлений. Никаких teacher token IDs. Внутренний 64D carrier, семь радиальных направлений, 24 измерения. 54/54 source tuples получили bounded spherical encoding; 36/36 identity и marker blocks сохраняются при смене контекста, обратное восстановление **сохранённых FIT coordinates** до 6.66e-16. Whole-source dense rotation Gram parity <1e-15, поэтому сама ортогональность не является преимуществом над плотной геометрией.

## Рост и отрицательный контроль

Identity×marker имел rank 3 на FIT, но обнаружен новый ортогональный остаток 0.7071068 на 18 независимо source-witnessed новых координатах (9 на seed). Обычная попытка расширить существующую сферу отказалась 18/18 из-за её уже заданного радиуса, хотя 36/36 старых векторов остались точными. Не скрываем эту потерю ёмкости.

Новый вариант резервирует с самого начала 20% энергии в отдельной ортогональной радиальной координате. При подтверждении независимых source observations добавляется направление в spare capacity; старые базисы, средние и радиусы не переписываются. 25→26 активных измерений. 36/36 старых 64D source vectors byte-exact, 18/18 новых полностью восстановили **все** типизированные признаки (max 8.88e-16), identity across context max 2.22e-16; dense renormalization median identity drift 0.0993. Это сравнение сохранности геометрии, не улучшение языка. Переезд старого frame без заранее выделенного резерва не является byte-preserving.

Источник — фактические независимые HKB события в том же неизменном каноническом owner. Это рост source frame по наблюдаемым данным, не новая ревизия HKB owner и не нативное обучение. Process-local issuance проверяет подделку/изменение geometry (unit test). Native reserve growth prereg: обычное обучение 18 source tuples, затем frozen native owner; expand, projected-only и whole-source-frame Gram sham; старые 36 native cases должны дать точные receipts. На двух seed preflight 18→27, 18/18 old exact и sham exact, Gram error <7e-16. Native reserve run ещё не выполнен.

## Wave19A preliminary native observation

До остановки активного вычислительного окна на seed11303 наблюдались 1080 train ticks, 18 физически подтверждённых CA3 bank rows, 48 consistent и 6 conflicting cases. Native baseline 48/54 content+natural EOS; 18/18 TRAIN, 18/18 newform, 12/18 newpair. Frozen source-compatible correction 54/54, 48 исходных receipts не изменились; шесть исправленных cases. Отсутствует полный финальный raw ledger после прерывания окружения; оставшиеся nearest, wrong-context, derangement, stock и независимый 11311 **не верифицированы**. Числа описывают предварительно наблюдавшийся результат, не квалификацию, не добавляются к завершённому аудированному счётчику.

Особенно важен следующий сильный контроль: source posterior after centering/unit normalization в этой детерминированной fixture практически сводится к трём class directions. Нативное выражение из выведенного source-класса с EOS не доказывает превосходство гипермерной геометрии или самостоятельное освоение роли. Сначала воспроизвести на matched three-direction hard-class control от той же source FIT, без teacher IDs; затем проверить reserve geometry под действительной ревизией M и независимым seed.
