"""Run a listings file cell by cell and save an executed notebook.

Usage: python book/run_listings.py book/ch01_listings.py book/ch01_listings.ipynb
Cells start with a line "# %% Listing N.M: title". Each cell prints its
output as it runs; the notebook keeps the output next to the code.
"""
import contextlib, io, sys, time
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output

src, dst = sys.argv[1], sys.argv[2]
cells, cur = [], None
for line in open(src).read().split("\n"):
    if line.startswith("# %% "):
        cur = {"title": line[5:], "code": []}
        cells.append(cur)
    elif cur is not None:
        cur["code"].append(line)

nb, ns, n = new_notebook(), {"__name__": "__main__"}, 0
nb.cells.append(new_markdown_cell("Listings for the chapter. Run the cells in order."))
for c in cells:
    code = "\n".join(c["code"]).strip("\n")
    nb.cells.append(new_markdown_cell("**" + c["title"] + "**"))
    buf, t0 = io.StringIO(), time.time()
    with contextlib.redirect_stdout(buf):
        exec(compile(code, c["title"], "exec"), ns)
    n += 1
    out = buf.getvalue()
    cell = new_code_cell(code, execution_count=n)
    if out:
        cell.outputs = [new_output("stream", name="stdout", text=out)]
    nb.cells.append(cell)
    print(f"--- {c['title']} ({time.time() - t0:.1f}s)", flush=True)
    print(out, flush=True)
nbformat.write(nb, dst)
