# builds a notebook from a cell file: cells are separated by lines that start with "# %%"
import json, sys, re
src, out = sys.argv[1], sys.argv[2]
cells = [c.strip("\n") for c in re.split(r"(?m)^# %%.*\n", open(src).read()) if c.strip()]
nb = {"cells": [{"cell_type": "code", "execution_count": None, "id": f"cell-{i:02d}", "metadata": {}, "outputs": [], "source": c.splitlines(keepends=True)} for i, c in enumerate(cells)],
      "metadata": {"kernelspec": {"display_name": "Python (yjmob)", "language": "python", "name": sys.argv[3] if len(sys.argv) > 3 else "yjmob"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(out, "w"), indent=1)
print(len(cells), "cells ->", out)
