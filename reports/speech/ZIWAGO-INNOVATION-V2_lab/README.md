# ZIWAGO Innovation Bundle v2.0 — State, Structure and Stable Speech

Накопительная версия v1 с 22 историческими механизмами, исправлением
`phase_mass` из V1 repair 049/050, новым причинным state experiment,
изолированными seed axes, diversity clock и state-consistent W.
Предыдущие BLOCK_I–VI_DESIGN.md и review-файлы — исторические результаты;
их старые квоты и команды НЕ действуют. Главные новые документы:
AGENTS.md, NIGHT_RUNBOOK_V2.md, BLOCK_VII_DESIGN.md.

Распаковать в НОВЫЙ reports/speech/ZIWAGO-INNOVATION-V2_lab, не поверх V1.
Путь содержит lab, reference, BUNDLE_MANIFEST.json. Все команды -I -B,
с абсолютным --root и уже проверенным SPEECH-013R Python 3.14.6.
Новые живые механизмы пока не испытаны архитектором в Torch.

## Запуск (PowerShell)
```powershell
$root = 'C:\Users\yarma\Desktop\Ziwago18'
$py = Join-Path $root 'reports\speech\.venvs\speech013r_py314\Scripts\python.exe'
Set-Location (Join-Path $root 'reports\speech\ZIWAGO-INNOVATION-V2_lab')
& $py -I -B lab/session_vi.py --root $root --init
& $py -I -B lab/preflight_vi.py
& $py -I -B lab/wave_vi2.py --root $root --wave factor
```
Использовать фактический абсолютный root; при существующем session.json
не вызывать --init. Deadline включает preflight. Если preflight FAIL, не
запускать модели. Новые волны запускать после анализа предыдущих:
`--wave state`, `--wave robust`, `--wave rng`, `--wave axes`.
Далее управлять specs из NIGHT_RUNBOOK_V2.md через session_vi.py --submit.
Не использовать `--core`: это исторический V1 шаблон. Список `--status`
и `--recommend` — вспомогательные, решение агента по новому графику главнее.
