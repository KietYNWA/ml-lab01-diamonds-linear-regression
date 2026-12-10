"""Check that the whole project reproduces, in a throwaway copy of the repository.

Run it with the Python of the pinned environment (requirements.txt plus nbclient, nbformat, ipykernel):

    python tools/run_all.py                                   report in ./run_all_report.md
    python tools/run_all.py --report PATH --save-notebooks DIR
    python tools/run_all.py --fresh                           also recompute the saved results (see below)

Steps, all inside a temporary copy (the files of the repository are only read; the report and the saved
notebooks are written where the options say):
  1. copy the repository without the files that .gitignore keeps out of git (every folder whose name starts
     with "." except .streamlit, caches, virtual environments, ML/ and docs/, Lab*.pdf, archives and videos,
     report/build/ and LaTeX by-products, logs);
  2. common.check(): data/processed/ equals a fresh build from data/raw/;
  3. run every notebook top to bottom in a new kernel of THIS interpreter, from the notebook's folder, after
     clearing its saved outputs and execution counts: eda/01, eda/02, models/M1 to M5, then
     models/evaluation_extras.ipynb if it exists;
  4. run report/make_figures.py (if it exists) and compare the report's tables and numbers that it writes,
     report/generated/*.tex, with the files in the repository as text (line endings are ignored);
  5. run the unit tests (python -m unittest discover -s tests);
  6. compare every number in models/results/*.json after the run with the files in the repository
     (relative difference at most 1e-6). Not compared: the "versions" strings, and the floating-point
     agreement checks of extras.json (keys "check", "span_gap", "largest_relative_distance_to_bound"), which
     measure the difference between two computations of the same number; that notebook asserts them itself,
     and their size is the rounding noise of the machine that ran it.
A last check hashes the repository files before and after the run, to show that nothing in it changed.

The exit code is 0 only if every step passed. The Markdown report gives each step with its time,
every difference found, the Python and package versions, and the git commit when there is one.

--fresh deletes models/results/*.json, models/results/*.joblib and models/*.joblib in the copy before
step 3, so the notebooks recompute every saved number from the data, the test scores included (without
it, M3 and M4 reuse their recorded test scores). Nothing is chosen with these numbers: they must simply
equal the saved ones.
"""
import argparse
import asyncio
import datetime
import fnmatch
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

sys.dont_write_bytecode = True          # leave no __pycache__ folders behind

REPO = Path(__file__).resolve().parent.parent
NOTEBOOKS = ["eda/01_EDA_diamonds.ipynb", "eda/02_Model_selection.ipynb",
             "models/M1_raw_price_ols.ipynb", "models/M2_log_price_ols.ipynb",
             "models/M3_log_price_dummy_ols.ipynb", "models/M4_log_carat_spline.ipynb",
             "models/M5_spline_cut_ols.ipynb"]
OPTIONAL_NOTEBOOKS = ["models/evaluation_extras.ipynb"]            # run last, only if the file exists
SAVED_RESULTS = ["models/results/*.json", "models/results/*.joblib", "models/*.joblib"]   # removed by --fresh
REPORT_NAME = "run_all_report.md"
REPORT_SCRIPT = "report/make_figures.py"                             # writes the report's tables and numbers
GENERATED = "report/generated"                                       # ... as report/generated/*.tex
# Leaves of the results files that are not compared: package versions, and the floating-point agreement checks of
# models/evaluation_extras.ipynb (a rebuilt coefficient or standard error against the saved one, the gap of a
# nested design, the distance of a stone that lies on an interval bound), whose size is rounding noise.
NOT_COMPARED = {"versions", "check", "span_gap", "largest_relative_distance_to_bound"}

# Not copied and not hashed: what .gitignore keeps out of git, at any depth. Folders: every name that starts
# with "." except .streamlit, caches, virtual environments, the course material (ML/, docs/) and the LaTeX
# build folder report/build/. Files: the names, suffixes and patterns below.
KEEP_DOT_DIR = ".streamlit"
SKIP_DIRS = {"__pycache__", "_openml_cache", "ML", "docs"}
SKIP_DIR_PATHS = {"report/build"}
SKIP_SUFFIXES = {".pyc", ".log", ".runlog", ".zip", ".mp4", ".aux", ".bbl", ".blg", ".out", ".toc", ".xdv"}
SKIP_PATTERNS = ["Lab*.pdf", "*.synctex.gz"]
SKIP_FILES = {".DS_Store", ".env", REPORT_NAME}
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
MEMORY_ADDRESS = re.compile(r" at 0x[0-9A-Fa-f]+>")


# ----------------------------------------------------------------------------- files
def skip_dir(rel):
    """True for a folder (path relative to the repository root) whose files stay out of git."""
    name = rel.name
    return ((name.startswith(".") and name != KEEP_DOT_DIR) or name in SKIP_DIRS
            or name.lower().startswith("venv") or rel.as_posix() in SKIP_DIR_PATHS)


def skip_file(rel):
    """True for a file (path relative to the repository root) that stays out of git."""
    name = rel.name
    return (name in SKIP_FILES or rel.suffix.lower() in SKIP_SUFFIXES
            or any(fnmatch.fnmatchcase(name, pattern) for pattern in SKIP_PATTERNS))


def project_files(root, exclude=()):
    """Relative paths of the files that belong to the project (sorted), skipping the paths in exclude."""
    exclude = {Path(p).resolve() for p in exclude}
    found = []
    for folder, dirs, files in os.walk(root):
        folder = Path(folder)
        rel = folder.relative_to(root)
        dirs[:] = sorted(d for d in dirs if not skip_dir(rel / d) and (folder / d).resolve() not in exclude)
        for name in files:
            path = folder / name
            if not skip_file(rel / name) and path.resolve() not in exclude:
                found.append(path.relative_to(root))
    return sorted(found, key=lambda p: p.as_posix())


def snapshot(root, exclude=()):
    """SHA-256 of every project file, to show afterwards that the run changed nothing."""
    return {p.as_posix(): hashlib.sha256((root / p).read_bytes()).hexdigest() for p in project_files(root, exclude)}


def inside(path, folder):
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
        return True
    except ValueError:
        return False


# ----------------------------------------------------------------------------- child processes
def child_env():
    """Environment for the kernels and subprocesses: no bytecode files, the kernel's own plot backend."""
    env = dict(os.environ)
    env.pop("MPLBACKEND", None)                  # some hosts (Colab) set a backend the kernel may not have
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"            # the captured test output is read as UTF-8
    env["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"  # silences a debugger warning printed by every new kernel
    return env


def run_command(cmd, cwd, timeout):
    """Run a command, return (exit code, combined output, seconds)."""
    start = time.perf_counter()
    try:
        done = subprocess.run(cmd, cwd=cwd, env=child_env(), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
        code, output = done.returncode, done.stdout + done.stderr
    except subprocess.TimeoutExpired as exc:
        code, output = -1, f"timed out after {timeout} s\n{exc.stdout or ''}{exc.stderr or ''}"
    return code, output, time.perf_counter() - start


def current_interpreter_kernel_manager():
    """A kernel manager that always starts ipykernel with the interpreter running this script.

    A plain kernel name such as 'python3' can resolve to a kernel spec of another Python installation
    (for example a user-level spec), which would run the notebooks with other package versions.
    """
    from jupyter_client import AsyncKernelManager
    from jupyter_client.kernelspec import KernelSpec
    try:                                               # ipykernel's own spec (it may declare transport encryption)
        from ipykernel.kernelspec import RESOURCES, get_kernel_dict
        fields = get_kernel_dict()
    except ImportError:                                # ipykernel missing: the kernel start reports it
        RESOURCES, fields = "", {}
    fields = {k: v for k, v in fields.items() if k in ("display_name", "language", "metadata", "env", "interrupt_mode")}
    spec = KernelSpec(**{"display_name": "Python 3 (ipykernel)", "language": "python", **fields},
                      argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                      resource_dir=RESOURCES)
    # jupyter_client 8.10+ can encrypt the connection to the kernel (CurveZMQ) when the spec allows it;
    # without that, ipykernel 7 prints a warning for every kernel. Older versions keep their default.
    import zmq
    from traitlets import CaselessStrEnum
    encrypt = "transport_encryption" in AsyncKernelManager.class_trait_names() and zmq.has("curve")

    class CurrentInterpreterKernelManager(AsyncKernelManager):
        if encrypt:
            transport_encryption = CaselessStrEnum(["disabled", "auto", "required"], default_value="auto", config=True)

        @property
        def kernel_spec(self):
            return spec

    return CurrentInterpreterKernelManager


# ----------------------------------------------------------------------------- notebooks
def output_text(cell):
    """The text a code cell shows (stdout, results, errors), to compare a new run with the saved one.

    Pictures and warnings (stderr, which contains machine-specific paths) are left out; backslashes
    become slashes so that Windows and Linux paths compare equal.
    """
    parts = []
    for out in cell.get("outputs", []):
        kind = out.get("output_type")
        if kind == "stream" and out.get("name") == "stdout":
            parts.append(out.get("text", ""))
        elif kind in ("execute_result", "display_data"):
            parts.append(out.get("data", {}).get("text/plain", ""))
        elif kind == "error":
            parts.append(f"{out.get('ename')}: {out.get('evalue')}")
    text = "".join("".join(p) if isinstance(p, list) else p for p in parts).replace("\\", "/")
    text = MEMORY_ADDRESS.sub(" at 0x...>", text)      # <... Styler at 0x1d2d11c56a0> changes on every run
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def execute_notebook(path, timeout, kernel_manager_class):
    """Execute one notebook in place (working directory = its folder) and describe the run."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    nb = nbformat.read(path, as_version=4)
    saved = [output_text(c) for c in nb.cells if c.cell_type == "code"]
    for c in nb.cells:              # start empty: a cell that does not run (after an error) keeps no saved output
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3", kernel_manager_class=kernel_manager_class,
                            resources={"metadata": {"path": str(path.parent)}})
    start = time.perf_counter()
    problem = None
    try:
        client.execute(env=child_env())
    except CellExecutionError as exc:
        problem = ANSI.sub("", str(exc))
    except Exception as exc:                           # kernel died, timeout, kernel did not start...
        problem = f"{type(exc).__name__}: {ANSI.sub('', str(exc))}"
    seconds = time.perf_counter() - start
    nbformat.write(nb, path)

    code = [c for c in nb.cells if c.cell_type == "code"]
    counts = [c.get("execution_count") for c in code]
    errors = sum(1 for c in code for o in c.get("outputs", []) if o.get("output_type") == "error")
    stderr = sum(1 for c in code if any(o.get("output_type") == "stream" and o.get("name") == "stderr"
                                        for o in c.get("outputs", [])))
    changed = [i + 1 for i, (old, c) in enumerate(zip(saved, code)) if old != output_text(c)]
    kernel = nb.metadata.get("language_info", {}).get("version")
    ok = problem is None and errors == 0 and counts == list(range(1, len(code) + 1))
    if ok and kernel != platform.python_version():
        ok, problem = False, f"the kernel ran Python {kernel}, not the Python of this script ({platform.python_version()})"
    return dict(ok=ok, seconds=seconds, code_cells=len(code), executed=sum(c is not None for c in counts),
                errors=errors, stderr_cells=stderr, changed=changed, kernel=kernel, problem=problem)


# ----------------------------------------------------------------------------- results files
def leaves(obj, path=()):
    """(key path, value) for every leaf of a parsed JSON document; a path is a tuple of keys and list indices."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from leaves(value, path + (key,))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from leaves(value, path + (i,))
    else:
        yield path, obj


def key_name(path):
    text = ""
    for part in path:
        text += f"[{part}]" if isinstance(part, int) else (f".{part}" if text else str(part))
    return text


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def relative_difference(a, b):
    """|a - b| / max(|a|, |b|); 0 for equal values (two NaN count as equal), inf when only one is finite."""
    if a == b or (math.isnan(a) and math.isnan(b)):
        return 0.0
    if not (math.isfinite(a) and math.isfinite(b)):
        return math.inf
    return abs(a - b) / max(abs(a), abs(b))


def compare_results(saved, new, rtol, atol):
    """Compare two parsed results files leaf by leaf.

    A number differs when its relative difference is above rtol AND its absolute difference is above atol
    (p-values that underflow to 0 on one machine and not on another are not differences). Every other
    leaf must be equal. Leaves under a key of NOT_COMPARED (package versions and floating-point agreement
    checks) are skipped and counted.
    """
    old_leaves, new_leaves = dict(leaves(saved)), dict(leaves(new))
    report = dict(numbers=0, max_rel=0.0, differences=[], missing=[], extra=[], other=[], skipped=0)
    for path in [*old_leaves, *(p for p in new_leaves if p not in old_leaves)]:
        if any(isinstance(key, str) and key in NOT_COMPARED for key in path):
            report["skipped"] += 1
        elif path not in new_leaves:
            report["missing"].append(key_name(path))
        elif path not in old_leaves:
            report["extra"].append(key_name(path))
        elif is_number(old_leaves[path]) and is_number(new_leaves[path]):
            a, b = float(old_leaves[path]), float(new_leaves[path])
            rel = relative_difference(a, b)
            report["numbers"] += 1
            if max(abs(a), abs(b)) > atol:               # below atol the relative difference means nothing
                report["max_rel"] = max(report["max_rel"], rel)
            if rel > rtol and not abs(a - b) <= atol:
                report["differences"].append((key_name(path), old_leaves[path], new_leaves[path], rel))
        elif old_leaves[path] != new_leaves[path] or type(old_leaves[path]) is not type(new_leaves[path]):
            report["other"].append((key_name(path), old_leaves[path], new_leaves[path]))
    report["ok"] = not (report["differences"] or report["missing"] or report["extra"] or report["other"])
    return report


def text_lines(text):
    """The lines of a text whatever its line endings (CRLF, LF or CR), without the empty piece after a last newline."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def compare_texts(saved, produced, rewritten):
    """Compare text files by name, line by line, ignoring line endings. `saved` and `produced` map a file name to
    its text in the repository and after the run; `rewritten` holds the names that the run wrote. A file the run
    did not write is listed but not compared (it would only be compared with its own copy)."""
    report = dict(files=0, equal=0, differences=[], missing=[], extra=[], not_written=[])
    for name in sorted(set(saved) | set(produced)):
        if name not in produced:
            report["missing"].append(name)
        elif name not in saved:
            report["extra"].append(name)
        elif name not in rewritten:
            report["not_written"].append(name)
        else:
            report["files"] += 1
            old, new = text_lines(saved[name]), text_lines(produced[name])
            if old == new:
                report["equal"] += 1
            else:
                i = next((k for k, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
                report["differences"].append((name, i + 1, old[i] if i < len(old) else "(end of file)",
                                              new[i] if i < len(new) else "(end of file)"))
    report["ok"] = report["files"] > 0 and not (report["differences"] or report["missing"] or report["extra"])
    return report


# ----------------------------------------------------------------------------- environment
def requirement_pins(repo):
    pins = {}
    path = repo / "requirements.txt"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.fullmatch(r"([A-Za-z0-9_.\-]+)\s*==\s*(\S+)", line.split("#", 1)[0].strip())
            if match:
                pins[match.group(1)] = match.group(2)
    return pins


def installed_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_state(repo):
    """Commit and working-tree state, with read-only git commands; None when there is no git information."""
    if not (repo / ".git").exists() or shutil.which("git") is None:
        return None

    def git(*args):
        done = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=60)
        return done.stdout.strip() if done.returncode == 0 else None

    commit, branch = git("rev-parse", "--short", "HEAD"), git("rev-parse", "--abbrev-ref", "HEAD")
    status = git("status", "--porcelain")
    if commit is None:
        return None
    if status is None:
        state = "working tree state unknown"
    elif not status:
        state = "working tree clean"
    else:
        state = f"{len(status.splitlines())} changed or untracked files"
    return f"commit {commit} on branch {branch}, {state}"


# ----------------------------------------------------------------------------- report
def fmt_rel(value):
    return "0" if value == 0 else f"{value:.2g}"


def cell(text):
    return str(text).replace("|", "\\|").replace("\n", " ")


def write_report(path, info, steps, notebooks, comparisons, packages, not_run, generated=None):
    failed = [s["name"] for s in steps if not s["ok"]]
    lines = ["# run_all report", "",
             f"**Result: {'PASS' if not failed else 'FAIL'}**" + (
                 " (every step passed)" if not failed else f" ({len(failed)} failed: {', '.join(failed)})"), "",
             "| | |", "|---|---|"]
    lines += [f"| {cell(k)} | {cell(v)} |" for k, v in info.items()]
    lines += ["", "## Steps", "", "| Step | Result | Time (s) | Details |", "|---|---|---:|---|"]
    lines += [f"| {cell(s['name'])} | {'ok' if s['ok'] else '**FAILED**'} | {s['seconds']:.1f} | {cell(s['details'])} |"
              for s in steps]

    lines += ["", "## Results files: this run against the repository", "",
              f"A number counts as different when its relative difference |a - b| / max(|a|, |b|) is above "
              f"{info['Relative tolerance']} and its absolute difference is above {info['Absolute tolerance']} "
              "(the absolute bound only matters for p-values that underflow to zero). Leaves under "
              + ", ".join(f"`{key}`" for key in sorted(NOT_COMPARED)) + " are not compared: package versions, and "
              "the floating-point agreement checks of `extras.json` (the difference between two computations of the "
              "same number, which the notebook asserts itself; its size is rounding noise). \"Rewritten\" says "
              "whether a notebook wrote the file in this run.", "",
              "| File | Rewritten | Numbers | Max relative difference | Numbers above tolerance | Leaves not compared "
              "| Other differences |",
              "|---|---|---:|---:|---:|---:|---|"]
    for name, c in comparisons.items():
        if "problem" in c:
            lines.append(f"| {name} | | | | | | **{cell(c['problem'])}** |")
            continue
        other = [f"missing: {k}" for k in c["missing"][:5]] + [f"new: {k}" for k in c["extra"][:5]]
        other += [f"{k}: {a!r} -> {b!r}" for k, a, b in c["other"][:5]]
        lines.append(f"| {name} | {'yes' if c['rewritten'] else 'no'} | {c['numbers']} | {fmt_rel(c['max_rel'])} | "
                     f"{len(c['differences'])} | {c['skipped']} | {cell('; '.join(other) or 'none')} |")
    for name, c in comparisons.items():
        if c.get("differences"):
            lines += ["", f"Numbers above tolerance in `{name}` (first 30 of {len(c['differences'])}):", ""]
            lines += [f"- `{k}`: repository {a!r}, this run {b!r} (relative difference {fmt_rel(r)})"
                      for k, a, b, r in c["differences"][:30]]

    lines += ["", "## Report tables and numbers: this run against the repository", ""]
    if generated is None:
        lines.append(f"`{REPORT_SCRIPT}` was not run (see the Steps table).")
    else:
        names = lambda items: ", ".join(f"`{n}`" for n in items) or "none"    # noqa: E731
        lines += [f"`{REPORT_SCRIPT}` rewrote `{GENERATED}/*.tex` in the temporary copy from the results files of "
                  "this run, and each file is compared with the repository's as text, line by line (line endings "
                  "are ignored). The figures it writes (`report/figures/*.png`) are not compared.", "",
                  "| Files compared | Equal | Different | Not written by the script | Only in the repository | "
                  "Only in this run |", "|---:|---:|---:|---|---|---|",
                  f"| {generated['files']} | {generated['equal']} | {len(generated['differences'])} | "
                  f"{names(generated['not_written'])} | {names(generated['missing'])} | {names(generated['extra'])} |"]
        if generated["differences"]:
            lines += ["", "First differing line of each file:", ""]
            lines += [f"- `{name}`, line {i}: repository `{cell(a)[:200]}`, this run `{cell(b)[:200]}`"
                      for name, i, a, b in generated["differences"]]

    lines += ["", "## Notebooks", "",
              "Text outputs are compared with the outputs saved in the repository's notebooks, for information "
              "only (this does not decide the result). Pictures and warnings are not compared.", "",
              "| Notebook | Code cells | Kernel Python | Cells with warnings | Code cells whose text output differs from the saved notebook |",
              "|---|---:|---|---:|---|"]
    for name, r in notebooks.items():
        changed = "none" if not r["changed"] else ", ".join(str(i) for i in r["changed"][:15]) + (
            " ..." if len(r["changed"]) > 15 else "")
        lines.append(f"| {name} | {r['executed']} of {r['code_cells']} | {r['kernel']} | {r['stderr_cells']} | {changed} |")
    if not_run:
        lines += ["", "Notebooks in the repository that this script does not run: " + ", ".join(f"`{n}`" for n in not_run)]
    for name, r in notebooks.items():
        if r["problem"]:
            lines += ["", f"### Error in {name}", "", "```", r["problem"][-4000:].strip(), "```"]
    for s in steps:
        if not s["ok"] and s.get("output"):
            lines += ["", f"### Output of the failed step: {s['name']}", "", "```", s["output"][-4000:].strip(), "```"]

    lines += ["", "## Packages", "", "| Package | requirements.txt | Installed |", "|---|---|---|"]
    lines += [f"| {n} | {want or ''} | {have or 'not installed'}{' (differs)' if want and have and want != have else ''} |"
              for n, want, have in packages]
    lines += ["", "JupyterLab is only needed to open the notebooks by hand; this script executes them with nbclient."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- main
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--report", type=Path, default=Path.cwd() / REPORT_NAME,
                        help=f"Markdown report to write (default: ./{REPORT_NAME})")
    parser.add_argument("--save-notebooks", type=Path, metavar="DIR",
                        help="copy the executed notebooks and the results files of the run to DIR (outside the repository)")
    parser.add_argument("--fresh", action="store_true",
                        help="delete the saved results and model files in the copy first, so every number is recomputed")
    parser.add_argument("--repo", type=Path, default=REPO, help="repository to check (default: the one holding this script)")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds allowed for one notebook cell (default 1800)")
    parser.add_argument("--rtol", type=float, default=1e-6, help="relative tolerance for the results files (default 1e-6)")
    parser.add_argument("--atol", type=float, default=1e-12, help="absolute tolerance for the results files (default 1e-12)")
    parser.add_argument("--keep-temp", action="store_true", help="keep the temporary copy and print where it is")
    return parser.parse_args()


def main():
    args = parse_args()
    for stream in (sys.stdout, sys.stderr):              # a Windows console may not print every character
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        with warnings.catch_warnings():                  # the kernel connection (zmq) needs a selector event loop
            warnings.simplefilter("ignore", DeprecationWarning)
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    if sys.version_info < (3, 11):
        sys.exit(f"Python 3.11 or newer is needed (pandas 3); this is {platform.python_version()}.")
    for module in ("nbclient", "nbformat", "ipykernel"):
        if installed_version(module) is None:
            sys.exit(f"{module} is missing: python -m pip install nbclient nbformat ipykernel")
    repo, report = args.repo.resolve(), args.report.resolve()
    if not (repo / "common.py").is_file():
        sys.exit(f"{repo} does not look like the repository (no common.py).")
    save = args.save_notebooks.resolve() if args.save_notebooks else None
    if save and inside(save, repo):
        sys.exit("--save-notebooks must be a folder outside the repository.")
    if inside(report, repo) and report.name != REPORT_NAME:
        sys.exit(f"Inside the repository the report must be named {REPORT_NAME} (git ignores that name); "
                 "use --report with a path outside the repository otherwise.")

    started = datetime.datetime.now().astimezone()
    t_start = time.perf_counter()
    steps, notebooks, comparisons, not_run, generated = [], {}, {}, [], None

    def step(name, ok, seconds, details, output=""):
        steps.append(dict(name=name, ok=ok, seconds=seconds, details=details, output=output))
        print(f"{seconds:8.1f} s  {'ok    ' if ok else 'FAILED'}  {name}: {details}", flush=True)

    print(f"run_all: {repo}\npython {platform.python_version()} ({sys.executable})", flush=True)
    exclude = [p for p in (report, save) if p is not None]
    before = snapshot(repo, exclude)
    saved_results = {p.name: p.read_text(encoding="utf-8") for p in sorted((repo / "models" / "results").glob("*.json"))}
    saved_generated = {p.name: p.read_text(encoding="utf-8") for p in sorted((repo / GENERATED).glob("*.tex"))}
    git = git_state(repo)

    temp = Path(tempfile.mkdtemp(prefix="run_all_"))
    work = temp / repo.name
    try:
        # 1. copy
        t0 = time.perf_counter()
        files = project_files(repo, exclude)
        for rel in files:
            (work / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / rel, work / rel)
        size = sum((work / rel).stat().st_size for rel in files) / 1e6
        details = f"{len(files)} files ({size:.1f} MB) to a temporary folder"
        if args.fresh:
            removed = [p for pattern in SAVED_RESULTS for p in sorted(work.glob(pattern))]
            for p in removed:
                p.unlink()
            details += f"; --fresh removed {len(removed)} saved files: " + ", ".join(
                p.relative_to(work).as_posix() for p in removed)
        step("Copy the repository", True, time.perf_counter() - t0, details)
        mtimes = {p.name: p.stat().st_mtime_ns for p in (work / "models" / "results").glob("*.json")}

        # 2. data check
        code, output, seconds = run_command(
            [sys.executable, "-B", "-c", "import common; common.check(); print('data/processed/ matches a fresh build')"],
            work, 600)
        error = (output.strip().splitlines() or ["no output"])[-1][:200]
        step("common.check()", code == 0, seconds,
             "data/processed/ equals a fresh build from data/raw/" if code == 0 else f"failed: {error}", output)

        # 3. notebooks
        kernel_manager_class = current_interpreter_kernel_manager()
        order = NOTEBOOKS + [n for n in OPTIONAL_NOTEBOOKS if (work / n).exists()]
        for name in order:
            path = work / name
            if not path.exists():
                step(name, False, 0.0, "notebook not found")
                continue
            r = execute_notebook(path, args.timeout, kernel_manager_class)
            notebooks[name] = r
            details = (f"{r['executed']} of {r['code_cells']} code cells, {r['errors']} errors, "
                       f"kernel Python {r['kernel']}")
            if r["problem"] and r["problem"].strip():
                details += " - " + r["problem"].strip().splitlines()[-1][:200]
            step(name, r["ok"], r["seconds"], details)
        listed = set(NOTEBOOKS + OPTIONAL_NOTEBOOKS)
        not_run = sorted(p.relative_to(work).as_posix() for folder in ("eda", "models")
                         for p in (work / folder).glob("*.ipynb") if p.relative_to(work).as_posix() not in listed)

        # 4. the report's tables and numbers, rebuilt from the results files of this run
        script = work / REPORT_SCRIPT
        if not script.exists():
            step(REPORT_SCRIPT, True, 0.0, "not in this copy of the repository: skipped")
        else:
            written_before = {p.name: p.stat().st_mtime_ns for p in (work / GENERATED).glob("*.tex")}
            code, output, seconds = run_command([sys.executable, "-B", script.name], script.parent, 1800)
            if code != 0:
                error = (output.strip().splitlines() or ["no output"])[-1][:200]
                step(REPORT_SCRIPT, False, seconds, f"failed: {error}", output)
            else:
                produced_tex = sorted((work / GENERATED).glob("*.tex"))
                generated = compare_texts(saved_generated,
                                          {p.name: p.read_text(encoding="utf-8") for p in produced_tex},
                                          {p.name for p in produced_tex if p.stat().st_mtime_ns != written_before.get(p.name)})
                details = (f"{generated['equal']} of {generated['files']} files of {GENERATED}/ written by the script "
                           "equal the repository's as text")
                if not generated["ok"]:
                    details += "; see the section on the report's tables below"
                step(f"{REPORT_SCRIPT} ({GENERATED}/*.tex)", generated["ok"], seconds, details,
                     "" if generated["ok"] else output)

        # 5. unit tests
        code, output, seconds = run_command([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
                                            work, 3600)
        ran = re.search(r"^Ran (\d+) tests? in", output, re.M)
        last = [line for line in output.strip().splitlines() if line.startswith(("OK", "FAILED"))]
        step("Unit tests", code == 0, seconds,
             f"{ran.group(1) if ran else '?'} tests, {last[-1] if last else 'no summary line'}", output)

        # 6. results files
        t0 = time.perf_counter()
        produced = {p.name: p for p in sorted((work / "models" / "results").glob("*.json"))}
        for name in sorted(set(saved_results) | set(produced)):
            if name not in produced:
                comparisons[name] = dict(problem="in the repository but missing after the run")
            elif name not in saved_results:
                comparisons[name] = dict(problem="written by the run but not in the repository")
            else:
                try:
                    c = compare_results(json.loads(saved_results[name]),
                                        json.loads(produced[name].read_text(encoding="utf-8")), args.rtol, args.atol)
                except ValueError as exc:
                    c = dict(problem=f"cannot read the JSON: {exc}")
                else:
                    c["rewritten"] = produced[name].stat().st_mtime_ns != mtimes.get(name)
                comparisons[name] = c
        ok = bool(comparisons) and all(c.get("ok") for c in comparisons.values())
        numbers = sum(c.get("numbers", 0) for c in comparisons.values())
        worst = max((c.get("max_rel", 0.0) for c in comparisons.values()), default=0.0)
        above = sum(len(c.get("differences", [])) for c in comparisons.values())
        step("Results files equal the repository's", ok, time.perf_counter() - t0,
             f"{len(comparisons)} files, {numbers} numbers, max relative difference {fmt_rel(worst)}, "
             f"{above} above tolerance" + ("" if ok else "; see the table below"))

        # copy the executed notebooks and the results files out of the temporary folder
        if save:
            for name in notebooks:
                (save / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(work / name, save / name)
            for path in produced.values():
                (save / "models" / "results").mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, save / "models" / "results" / path.name)
    except Exception as exc:                          # still write the report, with the traceback
        step("run_all itself", False, 0.0, f"{type(exc).__name__}: {exc}", traceback.format_exc())
    finally:
        if args.keep_temp:
            print(f"temporary copy kept in {work}")
        else:
            for _ in range(5):                       # Windows may hold a file a moment after a kernel stops
                shutil.rmtree(temp, ignore_errors=True)
                if not temp.exists():
                    break
                time.sleep(1)

    # 7. the repository did not change
    t0 = time.perf_counter()
    after = snapshot(repo, exclude)
    changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
    step("Repository unchanged", not changed, time.perf_counter() - t0,
         f"{len(before)} files hashed before and after the run" if not changed
         else f"{len(changed)} files changed: " + ", ".join(changed[:10]))

    pins = requirement_pins(repo)
    tools = ["nbclient", "nbformat", "ipykernel", "jupyter_client"]
    packages = [(n, pins[n], installed_version(n)) for n in pins] + [(n, None, installed_version(n)) for n in tools]
    differs = [f"{n} {have} (pinned {want})" for n, want, have in packages if want and have and want != have]
    missing = [n for n, want, have in packages if want and not have]
    package_note = "; ".join(([f"different from requirements.txt: {', '.join(differs)}"] if differs else [])
                             + ([f"not installed: {', '.join(missing)}"] if missing else [])) \
        or "all equal to requirements.txt"
    total = time.perf_counter() - t_start
    info = {
        "Date": started.strftime("%Y-%m-%d %H:%M %Z"),
        "Repository": f"{repo} ({git or 'no git information'})",
        "Mode": ("fresh: saved results and model files deleted in the copy, every number recomputed"
                 if args.fresh else "as committed: notebooks run against the saved results files"),
        "Python": f"{platform.python_version()} ({sys.executable}) on {platform.platform()}",
        "Packages": package_note,
        "Total time": f"{total:.1f} s",
        "Relative tolerance": f"{args.rtol:g}",
        "Absolute tolerance": f"{args.atol:g}",
    }
    write_report(report, info, steps, notebooks, comparisons, packages, not_run, generated)
    if save:
        print(f"executed notebooks and results files copied to {save}")
    failed = [s["name"] for s in steps if not s["ok"]]
    print(f"\nrun_all: {'PASS' if not failed else 'FAIL'} in {total:.1f} s"
          + (f" ({len(failed)} failed: {', '.join(failed)})" if failed else "") + f"\nreport: {report}", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
