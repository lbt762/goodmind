# Contributing

Use Python 3.12 in a virtual environment. From the repository root run:

```bash
python -m pip install -r requirements.txt -r requirements-web.txt -r requirements-dev.txt
python -m ruff check .
python -m pytest -q
python -m examples.research_agent
```

GitHub Actions runs the same checks. Format new Python code with `python -m ruff format <file>`. The lint gate checks syntax and undefined names across the repository. Limit formatting of existing files to the code you are changing.

Put regression tests in `tests/`. Use temporary storage and mock external model and search calls in offline tests. The live search script requires provider configuration and runs separately with `python tests/test_search.py`.

Keep `.env`, model credentials, private source documents, and generated runs out of commits. Document new settings in `.env.example`. In a pull request, summarize the change, list the checks you ran, and call out new settings or generated output.
