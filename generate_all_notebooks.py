import os
import sys
import json
import base64
import io
import time
import traceback
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr

os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = Path("/Users/chandrashanmukhi/Documents/RL").resolve()
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOKS_DIR.mkdir(exist_ok=True)
sys.path.insert(0, str(PROJECT_ROOT))

class NotebookExecutor:
    def __init__(self, filename, title, description):
        self.filename = filename
        self.filepath = NOTEBOOKS_DIR / filename
        self.title = title
        self.description = description
        self.cells = []
        self.exec_count = 1
        self.global_env = {
            "__name__": "__main__",
            "__file__": str(self.filepath),
            "PROJECT_ROOT": str(PROJECT_ROOT)
        }
        self.add_markdown(f"# {title}\n\n{description}")

    def add_markdown(self, md_text):
        lines = [l + "\n" for l in md_text.strip().split("\n")]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        self.cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": lines
        })

    def add_code(self, header_md, code_str, execute=True):
        if header_md:
            self.add_markdown(header_md)
            
        code_lines = [l + "\n" for l in code_str.strip().split("\n")]
        if code_lines:
            code_lines[-1] = code_lines[-1].rstrip("\n")
            
        cell = {
            "cell_type": "code",
            "execution_count": self.exec_count if execute else None,
            "metadata": {},
            "outputs": [],
            "source": code_lines
        }
        
        if execute:
            plt.close('all')
            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            err_msg = None
            
            clean_code = []
            for line in code_str.strip().split("\n"):
                if line.strip().startswith("%matplotlib") or line.strip().startswith("!"):
                    continue
                clean_code.append(line)
            exec_str = "\n".join(clean_code)
            
            try:
                with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                    exec(exec_str, self.global_env)
            except Exception as e:
                err_msg = traceback.format_exc()
                print(f"[ERROR in {self.filename}]: {e}\n{err_msg}", file=sys.stderr)
                
            stdout_text = stdout_buf.getvalue()
            stderr_text = stderr_buf.getvalue()
            
            if stdout_text:
                cell["outputs"].append({
                    "name": "stdout",
                    "output_type": "stream",
                    "text": [l + "\n" for l in stdout_text.splitlines()]
                })
                
            if stderr_text:
                # Filter out benign deprecation/cache warnings if desired, or keep as stream
                filtered_stderr = [l for l in stderr_text.splitlines() if "MPLCONFIGDIR" not in l]
                if filtered_stderr:
                    cell["outputs"].append({
                        "name": "stderr",
                        "output_type": "stream",
                        "text": [l + "\n" for l in filtered_stderr]
                    })
                
            if err_msg:
                cell["outputs"].append({
                    "ename": "Exception",
                    "evalue": str(err_msg.splitlines()[-1]),
                    "output_type": "error",
                    "traceback": [l + "\n" for l in err_msg.splitlines()]
                })
                
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                img_buf = io.BytesIO()
                fig.savefig(img_buf, format="png", bbox_inches="tight", dpi=100)
                img_buf.seek(0)
                b64_str = base64.b64encode(img_buf.read()).decode("utf-8")
                cell["outputs"].append({
                    "data": {
                        "image/png": b64_str,
                        "text/plain": [f"<Figure size {fig.get_size_inches()[0]*100:.0f}x{fig.get_size_inches()[1]*100:.0f} with {len(fig.axes)} Axes>"]
                    },
                    "metadata": {},
                    "output_type": "display_data"
                })
            plt.close('all')
            self.exec_count += 1
            
        self.cells.append(cell)

    def save(self):
        nb_json = {
            "cells": self.cells,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3 (ipykernel)",
                    "language": "python",
                    "name": "python3"
                },
                "language_info": {
                    "codemirror_mode": {"name": "ipython", "version": 3},
                    "file_extension": ".py",
                    "mimetype": "text/x-python",
                    "name": "python",
                    "nbconvert_exporter": "python",
                    "pygments_lexer": "ipython3",
                    "version": "3.9.6"
                }
            },
            "nbformat": 4,
            "nbformat_minor": 4
        }
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(nb_json, f, indent=2)
        print(f"Saved: {self.filepath.name} ({self.filepath.stat().st_size} bytes, {len(self.cells)} cells)")

print("Notebook Generator framework ready.")
