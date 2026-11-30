"""Check notebook schema and Python syntax without running data or training."""
import ast
from pathlib import Path
import nbformat

root = Path(__file__).resolve().parents[1]
notebook = nbformat.read(root / "notebooks/01_data_audit_and_baseline.ipynb", as_version=4)
nbformat.validate(notebook)
count = 0
for index, cell in enumerate(notebook.cells):
    if cell.cell_type != "code":
        continue
    source = "\n".join(line for line in cell.source.splitlines()
                       if not line.lstrip().startswith(("%", "!")))
    ast.parse(source, filename=f"cell_{index}")
    count += 1
print(f"Valid notebook; {count} Python cells parsed. Training was not executed.")

