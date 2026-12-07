# ViZDoom documentation

This directory contains the documentation for ViZDoom.

For more information about how to contribute to the documentation go to our [CONTRIBUTING.md](https://github.com/Farama-Foundation/Celshast/blob/main/CONTRIBUTING.md)

If you edit the C++ documentation (inside `api_cpp`), you need to run to update other files:
```
python scripts/create_python_docs_from_cpp_docs.py
python scripts/create_python_docstrings_from_cpp_docs.py
```

## Agent and LLM support

The website is also published for LLMs and agents: `docs/_extra/llms.txt` (an index of the documentation, update it when adding or renaming pages) and `docs/_extra/robots.txt` are copied to the site root, `sphinx-sitemap` generates `sitemap.xml`, and the docs workflows build a markdown copy of every page (e.g., `introduction/python_quickstart/` → `introduction/python_quickstart.md`) with:

```
sphinx-build -b markdown -d _build/.doctrees docs _build_md
rsync -a --include='*/' --include='*.md' --exclude='*' --prune-empty-dirs _build_md/ _build/
```
