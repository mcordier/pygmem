"""Run each experiment in a fresh kernel. Preserve the clean sources."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    output = root / "executed"
    output.mkdir(exist_ok=True)
    for path in sorted(root.glob("*.ipynb")):
        print(f"Running {path.name}", flush=True)
        book = nbformat.read(path, as_version=4)
        NotebookClient(book, kernel_name="python3", timeout=240).execute(cwd=str(root))
        nbformat.validate(book)
        nbformat.write(book, output / path.name)
