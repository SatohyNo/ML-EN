# AGENTS.md

## Команды

Только стандартная библиотека Python 3; отдельной сборки нет.

- Тесты: `python3 -m unittest discover -s tests`
- Проверка синтаксиса (вместо линтера): `python3 -m py_compile tools/build_catalog.py tests/test_build_catalog.py`
- Обновить списки в README.md: `python3 tools/build_catalog.py` (нужен авторизованный `gh`)

## Правила

- Весь справочник — в `README.md`; блоки между маркерами `<!-- frameworks/catalog:start/end -->` генерируются скриптом.
- Из источников без лицензии тексты и код не копировать.
