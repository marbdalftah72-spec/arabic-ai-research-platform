# Contributing — المساهمة

Thanks for looking. This is a student research workbench; contributions
that keep it honest and dependency-free are welcome.

## Ground rules / قواعد أساسية
- **Standard library only.** No new runtime dependencies.
- **Honest scope.** Demo data must stay labelled as demo data; never
  present demo numbers as benchmark results.
- **Tests first.** Every behaviour change needs a `unittest` case.
- Bilingual docs: user-facing text in English **and** Arabic where practical.

## Run everything / تشغيل كل شيء
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
for f in examples/[0-9]*.py; do PYTHONPATH=src python3 "$f"; done
```

## Adding a module / إضافة وحدة
1. Put it in `src/arabic_ai/`, importable without side effects.
2. Add `tests/test_<module>.py`.
3. Wire it into the CLI through a graceful adapter (see
   `docs/en.md` §2.3) so a missing/broken module never breaks the CLI.
4. Document it in `docs/en.md` and `docs/ar.md`.
