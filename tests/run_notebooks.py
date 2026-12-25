"""Execute each notebook in its own kernel. Never save over a notebook by default."""
import argparse
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stages", nargs="*", type=int)
parser.add_argument("--save", action="store_true", help="Refresh outputs for the selected stages")
args = parser.parse_args()
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["MPLCONFIGDIR"] = str(root / ".cache" / "matplotlib")
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
for stage in args.stages or range(12):
    path, = (root / "notebooks").glob(f"{stage:02}_*.ipynb")
    print("Running", path.name, flush=True)
    notebook = nbformat.read(path, 4)
    nbformat.validate(notebook)
    NotebookClient(notebook, timeout=300, kernel_name="python3", record_timing=False).execute(
        cwd=str(path.parent)
    )
    for cell in notebook.cells:
        for out in cell.get("outputs", []):
            if out.output_type == "stream":
                out.text = out.text.replace(str(root), ".").replace(str(Path.home()), "~")
                print(out.text, end="")
    if args.save:
        nbformat.write(notebook, path)
    print(f"\nPASS {path.name}", flush=True)
