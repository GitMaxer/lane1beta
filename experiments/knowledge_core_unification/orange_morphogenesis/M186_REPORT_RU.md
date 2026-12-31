# M186. Человеческие естественные описания и измеренная кинематика
Новый независимый источник: Plappert, Mandery & Asfour, KIT Motion-Language Dataset, Big Data (2016), https://doi.org/10.1089/big.2016.0028 ; официальный архив https://motion-annotation.humanoids.kit.edu/dataset/. Выбран детерминированный 128-клипный subset, ETag и ZIP64 central SHA закреплены, точный HTTP range, CRC и SHA файла проверены, без загрузки raw C3D и без публикации данных. 128/128 извлечены, 93 аннотированных клипа (35 без описаний), 183 уникальных BPE-описания из 191 наблюдаемого, 45 subject/institution groups (cmu26, ekut3, kit64). Отсутствие явно нормализованного subject ID → консервативная общая группа в рамках institution.
6 FIT/CAL/HELD subject-group panels, 223 held captions (217 не встречались в FIT), physical parity views same motion 116/116 top1. Не независимые акторы между parity, gallery — измеренный diagnostic target, не будущая генерация. 4 временных блока joint angles, angular velocity и translation/vertical motion; PCA физики FIT-only. BPE ridge CAL-only, веса per clip, deranged source control.
| Geometry | HELD top1/223 | top5 | source-mispaired top1 | unseen top1/217 | relative MSE |
|---|---:|---:|---:|---:|---:|
| native64 |24|83|12|22|.971|
| native position64|11|64|8|10|1.012|
| HDC512 position-binding|20|83|16|18|.988|
| BPE TF-IDF|33|126|10|32|.951|
CAL выбрал sparse BPE TF-IDF во всех 6 панелях; его простая associative outer-product memory top1 35/223, top5 110, relative MSE .9165. У native/HDC слабый перенос, HDC512 не лучше native64, **не активируем произвольное расширение D**. Есть реальная корреляция текст–физика относительно mispaired, но точная индивидуальная motion retrieval сложна и описания нередко неоднозначны. Никаких synthetic captions или данных/весов исследовательского набора в git. Следом unsupervised physical domains, больше источников и сохранение distributed learning вместо выдачи nearest-ID как ответа.
