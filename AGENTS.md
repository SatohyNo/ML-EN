# AGENTS.md

## Команды

Только стандартная библиотека Python 3; отдельной сборки нет.

- Тесты: `python3 -m unittest discover -s tests`
- Проверка синтаксиса (вместо линтера): `python3 -m py_compile tools/build_catalog.py tests/test_build_catalog.py`
- Пересобрать главы 6 и 7: `python3 tools/build_catalog.py` (нужен авторизованный `gh`)

## Правила

- `docs/06-frameworks.md` и `docs/07-catalog.md` генерируются скриптом.
- Из источников без лицензии тексты и код не копировать.
