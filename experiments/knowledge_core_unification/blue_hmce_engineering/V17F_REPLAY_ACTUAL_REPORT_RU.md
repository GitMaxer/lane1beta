# V17f — полный инфраструктурный replay: actual A192→B96, ordinary continual learning NO-GO

Фактический терминал ACTUAL_ORDINARY_A192_B96_COMPLETE, exit0, 2353.2897s при исходном guard2400s. Exact current owner A snapshot, native full post A/B, raw A restore + original pristine exact restore. Никакой активной phase/slack/candidate W. Same exposed seed3719, frozen runner6/6 /59 inputs unchanged, один инфраструктурный повтор, первоначальный truncated raw отдельно сохранён. Это НЕ независимая seed efficacy.

**Воспроизводимость.** A96 и A192 по 24/24 exact historical source/free score bytes/actual decisions/physical input+Mesh+spikes/selected cue/W. Дополнительно independently compared **131/131 полное наблюдаемое прерванное prefix free panel** к replay (actual native score/decisions/ticks/physical input/Mesh/spikes/selected cue/W), строго совпадает; не утверждаем byte-identical historical raw owner across processes. Все фиксированные 9 waves actual, 288 lessons, 2880 physical training ticks, 424/576 обычных scored teacher positions (A325/384, B99/192, три B волны33/40/26), 288 native source writes. Full observed 192 free panels / 337 verified full50257 score arrays / 1708 actual free ticks (96+215+310+482+201+404). All native first-eventful old A and B at final. 

| Fixed native panel | Pre exact | Post exact | First correct post | Natural EOS post |
|---|---:|---:|---:|---:|
| old A train | 16/16 | 2/16 | 6/16 | 11/16 |
| old A held grammar | 8/8 | 1/8 | 3/8 | 6/8 |
| **old A total** | **24/24** | **3/24** | **9/24** | **17/24** |
| B train | 0/16 | 0/16 | 9/16 | 7/16 |
| B pair held | 0/16 | **1/16** | 1/16 | 16/16 |
| B grammar held | 0/8 | 0/8 | 4/8 | 4/8 |
| B both held | 0/8 | 0/8 | 0/8 | 8/8 |
| **B total** | **0/48** | **1/48** | **14/48** | **35/48** |

Strict newly acquired B1/48 (held pair one known-constituent new relation), train0/16, held1/32. A retention3/24, потеря 21 ранее exact ответа; 10/24 immediate EOS, 6/24 first-correct but no natural EOS. B17/48 immediate EOS; 13/48 first-correct without EOS (особенно Btrain9/16 first-correct, EOS7/16, непересекающиеся результаты). Все first-eventful, поэтому только факт доступности first event не объясняет дефект. Проблема именно native onset/content × continuation/STOP availability и их динамика после обычных новых воздействий; локализация не равна доказанному причинному исправлению. CA3 source rows и A expression standalone уже могли квалифицироваться, но обычное продолжение обучения одновременно нарушило A и не приобрело B полноценно. Нельзя считать отдельное A192 или prior B dry-run доказательством native continual acquisition/retention. 

Предыдущий truncated partial 1/11 old A exact действительно воспроизведён в этом завершённом rerun; это не выбор лучшего seed. Следующий научный шаг — отдельный механизм preserving existing A read/phase and B eventful teacher, со строгими same-owner controls на known acquired A192 и fixed B96; не включать V17/V18 phase по одному экспонированному результату. 

Lossless compressed 3 parts in results_v17f_replay; concatenation gzip SHA e8ee3358c4defa9dce082582235619b2c7881ae4f4dd63cd8e89305804bb2c4b; raw SHA 685f9089409339fc0450bad766438380dd8ae7940dd399c349852065c314fde0, raw 244,138,823 bytes. Full audit and prefix reproduction audit exact. Original transport failure raw prefix separate untouched. 

Independent audit (assemble gzip to fresh scratch from parts):

    cat results_v17f_replay/*.part-* > /tmp/3719-v17f-complete.jsonl.gz
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$WORKSPACE/.venv-lane1-cpu/bin/python" audit_v17f_actual.py /tmp/3719-v17f-complete.jsonl.gz --history results_v17e_actual/3719-A288.jsonl.gz --out /tmp/3719-v17f-complete-audit.json
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$WORKSPACE/.venv-lane1-cpu/bin/python" audit_v17f_replay_prefix.py results_v17f_partial/*.part-* --replay /tmp/3719-v17f-complete.jsonl.gz --out /tmp/3719-v17f-prefix-audit.json

