# Contributing

Thanks for helping improve Film Dust Cleaner.

## Development setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements-dev.txt
python test_film_dust.py
```

The test suite uses synthetic images and does not require LaMa weights.

## What to contribute

- Reproducible bug reports with GPU/driver information.
- CPU/GPU compatibility fixes.
- Tests for edge cases (16-bit, protection overlap, high DPI).
- Documentation improvements.
- Performance improvements that do not reduce output quality.

Please avoid:

- committing model weights, `.venv`, or real customer scans;
- adding cloud upload or telemetry;
- replacing the spot path with a global blur or Telea;
- making a GPU mandatory.

## Code style

- Keep the single-file application working.
- Prefer small, focused functions.
- Add a synthetic test for new repair behavior.
- Preserve the rule: **outside the repair mask, pixels must not change**.

## Pull request checklist

- [ ] `python -m py_compile film_dust.py test_film_dust.py`
- [ ] `python test_film_dust.py`
- [ ] New behavior documented
- [ ] No weights or private images included
- [ ] No new network access in the default path
