"""Build and check the submission archive "Group 13.zip" (lab brief, section 4 "Submission Format").

Run it with the project's environment (README, "Run it"), from any folder:

    python tools/package_submission.py --report REPORT.pdf --video DEMO.mp4 --verify
    python tools/package_submission.py --draft --verify        # before the report and the video exist

The archive has one top folder, "Group 13/", holding
    README.md, CONTRIBUTIONS.md, SUBMISSION_CHECKLIST.md, requirements.txt (the environment file), common.py, app.py,
    .streamlit/, assets/, data/raw/ and data/processed/ (the dataset), eda/, models/, tests/, tools/,
    colab/ and report/ (the LaTeX source of the report, if present),
    report/Lab01_Group13_Report.pdf    copied from --report
    video/demo_Group13.mp4             copied from --video
    LINKS.md                           written here: where each item is in the archive, the dataset links, and
                                       that the complete source code is in the archive.
LINKS.md lists an online copy only when it is given: --video-url for the demo video ("also online") and --code-url
for the source code (only for a public repository; the group's repository is private, so by default no code link).
The PDF and the video are read from the paths given, so they never have to be committed to git. Left out: every
folder whose name starts with "." except .streamlit/, caches, virtual environments, other archives and videos, the
LaTeX build folder report/build/ and LaTeX by-products (.aux, .log, ...), a compiled PDF lying next to the report's
source in report/ (the report goes in only through --report), and the git-ignored course material (ML/, docs/,
Lab*.pdf).

Checks before building. A failure stops the script and no archive is written:
    every required file is present; data/processed/ equals a fresh build from data/raw/ (common.check(), which
    writes nothing); no notebook holds an error output; models/results/m1.json to m5.json hold test scores;
    the report is a PDF and the video an MP4 (both required unless --draft).
Warnings (the archive is still built): a notebook whose execution counts are not 1, 2, 3, ... (it was not saved
from one top-to-bottom run; a notebook saved without any output, like the Colab notebook, is fine); a report
outside the recommended 10-20 pages; an archive larger than --max-mb;
archived files that differ from the last git commit; installed packages that differ from requirements.txt.
After building, every entry is read back and its SHA-256 compared with its source. With --verify the archive is
also extracted to a temporary folder, where "python -B common.py check" and "python -B -m unittest discover tests"
run with the interpreter that runs this script.
--draft writes "Group 13 (draft).zip" instead, so that a draft cannot be uploaded by mistake.
Exit status: 0 = archive written and checked, 1 = a check failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from fnmatch import fnmatch
from importlib import metadata
from pathlib import Path

sys.dont_write_bytecode = True          # importing common.py must not leave __pycache__/ in the repository

ROOT = Path(__file__).resolve().parents[1]
TOP = "Group 13"                         # brief: "a compressed file named Group [Group-ID].zip"
REPORT_ENTRY = "report/Lab01_Group13_Report.pdf"
VIDEO_ENTRY = "video/demo_Group13.mp4"
DATASET_URL = "https://www.openml.org/d/42225"
DATASET_METADATA_URL = "https://www.openml.org/api/v1/json/data/42225"      # reference [6] of the report

ROOT_FILES = ["README.md", "CONTRIBUTIONS.md", "SUBMISSION_CHECKLIST.md", "requirements.txt", "common.py", "app.py"]
FOLDERS = [".streamlit", "assets", "data/raw", "data/processed", "eda", "models", "tests", "tools", "colab", "report"]
REQUIRED = ROOT_FILES + [
    ".streamlit/config.toml", "assets/editorial.css", "assets/diamond-hero.webp",
    "data/raw/diamonds_openml_42225.csv", "data/processed/diamonds_train.csv", "data/processed/diamonds_test.csv",
    "eda/01_EDA_diamonds.ipynb", "eda/02_Model_selection.ipynb", "eda/EDA_findings.md", "eda/MODEL_DECISION.md",
    "models/M1_raw_price_ols.ipynb", "models/M2_log_price_ols.ipynb", "models/M3_log_price_dummy_ols.ipynb",
    "models/M4_log_carat_spline.ipynb", "models/M5_spline_cut_ols.ipynb",
    "models/results/m3.joblib",                                    # app.py loads M3's fitted pipeline from it
    "tests/test_common.py", "tests/test_app.py", "tools/package_submission.py",
]
RESULTS = [f"models/results/m{i}.json" for i in range(1, 6)]

KEEP_DOT_DIR = ".streamlit"            # the only folder starting with "." that goes in (the app's theme)
SKIP_DIRS = {"__pycache__", "_openml_cache", "ML", "docs"}       # ML/ and docs/: git-ignored course material
SKIP_SUFFIXES = {".pyc", ".pyo", ".log", ".runlog", ".tmp", ".bak", ".salt",
                 ".aux", ".bbl", ".blg", ".out", ".toc", ".xdv",              # LaTeX by-products (.synctex.gz: .gz)
                 ".zip", ".7z", ".rar", ".tar", ".gz", ".tgz",                # archives, earlier builds included
                 ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".wmv"}    # videos: only --video goes in
SKIP_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini", "secrets.toml", "run_all_report.md"}  # secrets.toml: Streamlit's secrets file; run_all_report.md: output of tools/run_all.py
PAGE = re.compile(rb"/Type\s*/Page(?![A-Za-z])")                  # a page object of a PDF (not /Pages)


class Log:
    """Prints one line per check and keeps the failures and warnings."""

    def __init__(self):
        self.failures: list[str] = []
        self.warnings: list[str] = []

    def ok(self, text: str) -> None:
        print(f"[ok]   {text}")

    def warn(self, text: str) -> None:
        self.warnings.append(text)
        print(f"[warn] {text}")

    def fail(self, text: str) -> None:
        self.failures.append(text)
        print(f"[fail] {text}")


def size(n_bytes: int) -> str:
    return f"{n_bytes / 1e6:.1f} MB" if n_bytes >= 100_000 else f"{n_bytes / 1e3:.0f} kB"


def shorten(items: list, limit: int = 8) -> str:
    items = [str(i) for i in items]
    return ", ".join(items[:limit]) + (f", ... ({len(items) - limit} more)" if len(items) > limit else "")


def sha256_of(stream) -> str:
    """SHA-256 of an open binary stream, read in blocks of 1 MB."""
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- what goes in
def skipped_folder(rel: Path) -> bool:
    """True if `rel` (a path relative to the repository root) lies in a folder that stays out of the archive:
    a folder whose name starts with "." other than .streamlit (version control, editor and tool settings,
    caches), a cache, a virtual environment (venv*), the course material, or the LaTeX build folder report/build/."""
    folders = rel.parts[:-1]
    if folders[:2] == ("report", "build"):
        return True
    return any((part.startswith(".") and part != KEEP_DOT_DIR) or part in SKIP_DIRS or part.startswith("venv")
               for part in folders)


def wanted(path: Path) -> bool:
    """True for a file of the repository that belongs in the archive."""
    rel = path.relative_to(ROOT)
    if skipped_folder(rel):
        return False
    name = rel.name
    if name in SKIP_NAMES or name.startswith(".env") or path.suffix.lower() in SKIP_SUFFIXES:
        return False
    if fnmatch(name, "Lab*.pdf"):                                  # the lab handout (git-ignored)
        return False
    if rel.parts[0] == "report" and len(rel.parts) == 2 and path.suffix.lower() == ".pdf":
        return False                    # a compiled report next to main.tex: the PDF goes in only through --report
    return path.is_file() and not path.is_symlink()


def repository_files() -> list[str]:
    """Paths (relative to the repository root, with /) of the repository files that go into the archive."""
    files = [name for name in ROOT_FILES if (ROOT / name).is_file()]
    for folder in FOLDERS:
        if (ROOT / folder).is_dir():
            files += [p.relative_to(ROOT).as_posix() for p in (ROOT / folder).rglob("*") if wanted(p)]
    return sorted(set(files))


# ----------------------------------------------------------------------------- checks
def check_data(log: Log) -> None:
    """data/processed/ must equal a fresh build from data/raw/. common.check() rebuilds in memory and writes nothing."""
    sys.path.insert(0, str(ROOT))
    try:
        import common
        common.check()
    except ImportError as exc:
        log.fail(f"common.py cannot be imported ({exc}); run this script with the project's environment")
    except Exception as exc:                                       # AssertionError, FileNotFoundError, ...
        first = (str(exc).strip().splitlines() or [""])[0][:300]
        log.fail(f"data: common.check() failed ({type(exc).__name__}: {first}). data/processed/ must stay exactly "
                 "as `python common.py` builds it; restore the two files from main")
    else:
        log.ok("data: data/processed/ matches a fresh build from data/raw/ (common.check())")


def check_results(log: Log) -> None:
    """The five result files must exist and hold test scores (the app reads test MAE from them)."""
    bad = []
    for name in RESULTS:
        try:
            float(json.loads((ROOT / name).read_text(encoding="utf-8"))["test"]["MAE"])
        except FileNotFoundError:
            bad.append(f"{name} is missing")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            bad.append(f"{name} has no readable test MAE ({type(exc).__name__}: {exc})")
    if bad:
        log.fail("results: " + "; ".join(bad))
    else:
        log.ok("results: models/results/m1.json to m5.json hold test scores")


def notebook_findings(path: Path) -> tuple[list[str], list[str]]:
    """Failures and warnings of one saved notebook: an error output fails, execution counts out of order warn.
    A notebook saved without any output and execution count (such as the Colab notebook) is not warned about."""
    try:
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    except (OSError, ValueError, KeyError) as exc:
        return [f"cannot be read as a notebook ({exc})"], []
    code = [c for c in cells if c.get("cell_type") == "code"]
    failed = [f"code cell {i} of {len(code)} (In [{c.get('execution_count')}])" for i, c in enumerate(code, 1)
              if any(out.get("output_type") == "error" for out in c.get("outputs", []))]
    failures = [f"error output in {shorten(failed)}"] if failed else []
    never_run = all(c.get("execution_count") is None and not c.get("outputs") for c in code)
    runs = [(i, c.get("execution_count")) for i, c in enumerate(code, 1) if "".join(c.get("source", "")).strip()]
    breaks = [] if never_run else [(i, count) for (i, count), want in zip(runs, range(1, len(runs) + 1))
                                   if count != want]
    warnings = [f"execution counts are not 1, 2, ..., {len(runs)} (first break: code cell {breaks[0][0]} of "
                f"{len(code)} has In [{breaks[0][1]}]), so the saved outputs are not from one top-to-bottom run "
                "(Restart & Run All, then save)"] if breaks else []
    return failures, warnings


def check_notebooks(log: Log, files: list[str]) -> None:
    notebooks = [name for name in files if name.endswith(".ipynb")]
    clean = 0
    for name in notebooks:
        failures, warnings = notebook_findings(ROOT / name)
        for text in failures:
            log.fail(f"{name}: {text}")
        for text in warnings:
            log.warn(f"{name}: {text}")
        clean += not failures
    if clean == len(notebooks):
        log.ok(f"notebooks: {len(notebooks)} notebooks, none with an error output")


def pdf_pages(data: bytes) -> int:
    """Number of page objects in a PDF, counting those inside compressed object streams too (0 if none found).

    A plain count: a PDF that was edited in place (incremental update) can be over-counted.
    """
    count = len(PAGE.findall(data))
    for match in re.finditer(rb"(?<!end)stream\r?\n", data):
        end = data.find(b"endstream", match.end())
        try:
            count += len(PAGE.findall(zlib.decompressobj().decompress(data[match.end():end])))
        except zlib.error:                                         # not a Flate stream (an image, a font, ...)
            pass
    return count


def check_report(log: Log, path: Path | None, draft: bool) -> None:
    if path is None:
        if draft:
            log.warn("report: none given (--draft); the archive has no report")
        else:
            log.fail("report: give the final report with --report PATH (a PDF), or build a draft with --draft")
        return
    if path.is_dir():
        log.fail(f"report: {path} is a folder; give the PDF file itself with --report")
        return
    if not path.is_file():
        log.fail(f"report: {path} does not exist")
        return
    data = path.read_bytes()
    if not data.startswith(b"%PDF-"):
        log.fail(f"report: {path.name} is not a PDF file")
        return
    pages = pdf_pages(data)
    log.ok(f"report: {path.name}, {size(len(data))}, " + (f"{pages} pages" if pages else "page count not found"))
    if pages and not 10 <= pages <= 20:
        log.warn(f"report: {pages} pages; the brief recommends 10-20 pages")


def is_mp4(path: Path) -> bool:
    """An MP4 file: the .mp4 extension and an 'ftyp' box at the start (ISO base media file format)."""
    with path.open("rb") as stream:
        return path.suffix.lower() == ".mp4" and stream.read(12)[4:8] == b"ftyp"


def check_video(log: Log, path: Path | None, draft: bool) -> None:
    if path is None:
        if draft:
            log.warn("video: none given (--draft); the archive has no demo video")
        else:
            log.fail("video: give the demo video with --video PATH (an .mp4 file), or build a draft with --draft")
        return
    if path.is_dir():
        log.fail(f"video: {path} is a folder; give the .mp4 file itself with --video")
    elif not path.is_file():
        log.fail(f"video: {path} does not exist")
    elif not is_mp4(path):
        log.fail(f"video: {path.name} is not an MP4 file (convert it first; OBS: File > Remux Recordings)")
    else:
        log.ok(f"video: {path.name}, {size(path.stat().st_size)}")


class GitMissing(Exception):
    """The git program cannot be started (not installed, or not on PATH)."""


def git(*args: str) -> str | None:
    """Output of a read-only git command run in the repository, or None if the command fails (for example
    outside a git repository) or takes longer than a minute. Raises GitMissing if git cannot be started.

    --no-optional-locks keeps `git status` from rewriting the index, so nothing in .git/ changes.
    """
    try:
        done = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), *args], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=60)
    except OSError as exc:
        raise GitMissing(str(exc)) from exc
    except subprocess.TimeoutExpired:
        return None
    return done.stdout if done.returncode == 0 else None


def check_git(log: Log, files: list[str]) -> None:
    """Warn if the archived files are not those of the last commit, or the branch is not main."""
    try:
        top = git("rev-parse", "--show-toplevel")
    except GitMissing:
        log.warn("git: the git program was not found (not installed or not on PATH), so the archived files were "
                 "not compared with the last commit")
        return
    if top is None or not Path(top.strip()).is_dir() or not os.path.samefile(top.strip(), ROOT):
        log.ok(f"git: {ROOT} is not the root of a git repository, so there is no commit to compare with "
               "(git check skipped)")
        return
    branch = (git("rev-parse", "--abbrev-ref", "HEAD") or "?").strip()
    commit = (git("rev-parse", "--short", "HEAD") or "?").strip()
    records = (git("status", "--porcelain=v1", "-z", "--untracked-files=all") or "").split("\0")
    changed, skip = set(), False
    for record in records:                                         # "XY path"; a rename or copy is followed
        if skip or len(record) < 4:                                # by a record holding its old path
            skip = False
            continue
        changed.add(record[3:])
        skip = any(code in "RC" for code in record[:2])
    differ = sorted(set(files) & changed)
    if differ:
        log.warn(f"git: {len(differ)} archived file(s) differ from commit {commit} (modified or untracked): "
                 f"{shorten(differ)}")
    if branch != "main":
        log.warn(f"git: building from branch {branch}, not main")
    if not differ and branch == "main":
        log.ok(f"git: branch main, commit {commit}, archived files as committed")


def check_environment(log: Log) -> None:
    """Warn if this interpreter's packages differ from the exact pins (--verify runs the tests with them)."""
    differ = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s*([A-Za-z0-9_.-]+)==([^\s#]+)", line)
        if not match or match.group(1) == "jupyterlab":           # jupyterlab only opens the notebooks
            continue
        name, pinned = match.groups()
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = "not installed"
        if installed != pinned:
            differ.append(f"{name} {installed} (pinned {pinned})")
    python = sys.version.split()[0]
    if differ:
        log.warn(f"environment: Python {python}; packages differ from requirements.txt: {shorten(differ)}")
    else:
        log.ok(f"environment: Python {python}, packages as pinned in requirements.txt")


# ----------------------------------------------------------------------------- the archive
def links_text(files: list[str], has_report: bool, has_video: bool, video_url: str | None, draft: bool,
               code_url: str | None = None) -> str:
    """LINKS.md: where each item the brief asks for is, in this archive and online. The complete source code is in
    the archive; an online copy of the code (code_url, --code-url) or of the video (video_url, --video-url) is listed
    only when it is given."""
    absent = "not in this draft"
    code = [f"`{name}`" for name in ("common.py", "app.py") if name in files]
    code += [f"`{folder}/`" for folder in ("eda", "models", "tests", "tools", "colab")
             if any(name.startswith(folder + "/") for name in files)]
    lines = ["# Lab 01, Group 13: links and where each item is", ""]
    if draft:
        lines += ["**Draft build: do not submit.** The report or the demo video may be missing.", ""]
    lines += [
        "Predicting the price of a diamond (USD) from carat, cut, color and clarity with five linear-regression "
        "models, M1 to M5. How to install and run everything: `README.md`.",
        "",
        "| Item (brief, section 4) | In this archive | Online |",
        "|---|---|---|",
        f"| Dataset | `data/raw/diamonds_openml_42225.csv` (raw file, never edited) and the 80/20 split in "
        f"`data/processed/` | OpenML dataset 42225: <{DATASET_URL}> (metadata: <{DATASET_METADATA_URL}>) |",
        f"| Source code | The complete source code is in this archive, in the folder `{TOP}/`: {', '.join(code)} | "
        f"{f'Public repository: <{code_url}>' if code_url else ''} |",
        "| Environment file | `requirements.txt` | |",
        f"| Demo video | {f'`{VIDEO_ENTRY}`' if has_video else absent} | "
        f"{f'Also online: <{video_url}>' if video_url else ''} |",
        f"| Report (PDF) | {f'`{REPORT_ENTRY}`' if has_report else absent} | |",
    ]
    if "report/main.tex" in files:
        lines.append("| Report source (LaTeX) | `report/main.tex`, `report/sections/`, `report/generated/`, "
                     "`report/figures/`; how to rebuild it: `README.md`, \"Report\" | |")
    lines.append("")
    return "\n".join(lines)


def write_archive(target: Path, entries: dict[str, Path | bytes]) -> None:
    """Write every entry under the top folder; bytes are written as they are, paths are copied.

    Files that are already compressed (video, pictures) are stored as they are; the rest is deflated.
    """
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9, strict_timestamps=False) as archive:
        for name, source in entries.items():
            if isinstance(source, bytes):
                info = zipfile.ZipInfo(f"{TOP}/{name}", date_time=time.localtime()[:6])
                info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o100644 << 16   # a plain file
                archive.writestr(info, source)
            else:
                stored = Path(name).suffix.lower() in {".mp4", ".webp", ".png", ".jpg", ".jpeg", ".gif"}
                archive.write(source, f"{TOP}/{name}", zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)


def check_archive(log: Log, target: Path, entries: dict[str, Path | bytes]) -> None:
    """Read the archive back: the same entries, and the SHA-256 of each equal to that of its source."""
    expected = {f"{TOP}/{name}" for name in entries}
    mismatched = []
    try:
        with zipfile.ZipFile(target) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or set(names) != expected:
                log.fail(f"archive: entries differ from the plan (extra: {shorten(sorted(set(names) - expected))}; "
                         f"missing: {shorten(sorted(expected - set(names)))})")
                return
            for name, source in entries.items():
                with archive.open(f"{TOP}/{name}") as packed:          # reading to the end also checks the CRC
                    got = sha256_of(packed)
                if isinstance(source, bytes):
                    want = hashlib.sha256(source).hexdigest()
                else:
                    with source.open("rb") as original:
                        want = sha256_of(original)
                if got != want:
                    mismatched.append(name)
    except zipfile.BadZipFile as exc:
        log.fail(f"archive: cannot be read back ({exc})")
        return
    if mismatched:
        log.fail(f"archive: SHA-256 differs from the source for {shorten(mismatched)} (was a file changed "
                 "during the build?)")
    else:
        log.ok(f"archive: {len(entries)} entries read back, each SHA-256 equals its source")


def check_extracted(log: Log, target: Path) -> None:
    """--verify: extract the archive to a temporary folder and run the data check and the tests there."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    with tempfile.TemporaryDirectory(prefix="group13_verify_", ignore_cleanup_errors=True) as tmp:
        with zipfile.ZipFile(target) as archive:
            archive.extractall(tmp)
        for args in (["common.py", "check"], ["-m", "unittest", "discover", "tests"]):
            shown = "python -B " + " ".join(args)
            start = time.time()
            try:
                done = subprocess.run([sys.executable, "-B", *args], cwd=Path(tmp) / TOP, env=env,
                                      capture_output=True, text=True, encoding="utf-8", errors="replace",
                                      timeout=1800)
            except subprocess.TimeoutExpired:
                log.fail(f"verify: {shown} did not finish within 30 minutes in the extracted copy")
                continue
            lines = [line.strip() for line in (done.stdout + "\n" + done.stderr).splitlines() if line.strip()]
            result = " | ".join(line for line in lines if line.startswith(("OK", "Ran ", "FAILED")))
            if done.returncode == 0:
                log.ok(f"verify: {shown} in the extracted copy: {result or 'exit 0'} ({time.time() - start:.0f} s)")
            else:
                print("\n".join(lines[-30:]))
                log.fail(f"verify: {shown} failed in the extracted copy (exit {done.returncode}): {result}")


def print_summary(target: Path, entries: dict[str, Path | bytes]) -> None:
    folders: dict[str, list[int]] = {}
    for name, source in entries.items():
        group = name.split("/", 1)[0] + ("/" if "/" in name else "")
        folders.setdefault(group, []).append(len(source) if isinstance(source, bytes) else source.stat().st_size)
    with target.open("rb") as stream:
        digest = sha256_of(stream)
    print(f"\nwrote {target}")
    print(f"  size {size(target.stat().st_size)}, {len(entries)} files, SHA-256 {digest}")
    print(f'  inside "{TOP}/" (uncompressed sizes):')
    for group, sizes in sorted(folders.items(), key=lambda item: (not item[0].endswith("/"), item[0].lower())):
        files = f"{len(sizes)} file{'s' if len(sizes) > 1 else ''}, " if group.endswith("/") else ""
        print(f"    {group:<24} {files}{size(sum(sizes))}")


# ----------------------------------------------------------------------------- main
def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Build and check the submission archive "Group 13.zip".')
    parser.add_argument("--report", type=Path, help=f"the final report (PDF), copied in as {REPORT_ENTRY}")
    parser.add_argument("--video", type=Path, help=f"the demo video (MP4), copied in as {VIDEO_ENTRY}")
    parser.add_argument("--video-url", help="link to an online copy of the demo video, listed in LINKS.md as also "
                                            "online (share it with anyone who has the link)")
    parser.add_argument("--code-url", help="link to the source code online, listed in LINKS.md; give it only for a "
                                           "public repository (without it, LINKS.md says only that the complete "
                                           "source code is in the archive)")
    parser.add_argument("--draft", action="store_true",
                        help='report and video optional; writes "Group 13 (draft).zip", which must not be submitted')
    parser.add_argument("--verify", action="store_true",
                        help="also extract the archive to a temporary folder and run the data check and the tests")
    parser.add_argument("--max-mb", type=float, default=50.0,
                        help="warn when the archive is larger (default 50); compare with Moodle's maximum file size")
    args = parser.parse_args(argv)
    for option, link in (("--video-url", args.video_url), ("--code-url", args.code_url)):
        if link and not re.fullmatch(r"https?://\S+", link):
            parser.error(f"{option} must be a link starting with http:// or https://")
    args.report = args.report.expanduser().resolve() if args.report else None
    args.video = args.video.expanduser().resolve() if args.video else None
    return args


def stopped(log: Log, target: Path, when: str) -> int:
    """Say why nothing was written, and that an archive from an earlier run (if any) is now out of date."""
    print(f"\nStopped: {len(log.failures)} check(s) failed {when} (the [fail] lines above). "
          f"No new {target.name} was written.")
    if target.is_file():
        built = time.strftime("%Y-%m-%d %H:%M", time.localtime(target.stat().st_mtime))
        print(f"The {target.name} already there is from an earlier run ({built}); do not submit it before a run "
              "of this script succeeds.")
    return 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")                   # file names with accents on any console
    log = Log()
    target = ROOT / (f"{TOP} (draft).zip" if args.draft else f"{TOP}.zip")
    print(f"Packaging {ROOT} into {target.name}")

    missing = [name for name in REQUIRED if not (ROOT / name).is_file()]
    if missing:
        log.fail(f"required files missing: {shorten(missing, 20)}")
    else:
        log.ok(f"required files: all {len(REQUIRED)} present")
    files = repository_files()
    check_results(log)
    check_data(log)
    check_notebooks(log, files)
    check_report(log, args.report, args.draft)
    check_video(log, args.video, args.draft)
    check_git(log, files)
    check_environment(log)
    if log.failures:
        return stopped(log, target, "before building")

    entries: dict[str, Path | bytes] = {name: ROOT / name for name in files}
    if args.report:
        entries[REPORT_ENTRY] = args.report
    if args.video:
        entries[VIDEO_ENTRY] = args.video
    entries["LINKS.md"] = links_text(files, bool(args.report), bool(args.video), args.video_url,
                                     args.draft, args.code_url).encode("utf-8")
    entries = dict(sorted(entries.items()))
    partial = ROOT / f"{TOP}.partial.zip"                          # renamed to the target only once it passes
    try:
        write_archive(partial, entries)
        check_archive(log, partial, entries)
        if args.verify and not log.failures:
            check_extracted(log, partial)
        if not log.failures:
            os.replace(partial, target)
    except OSError as exc:
        log.fail(f"archive: cannot write {target.name} ({exc}). If it is open in another program, close it "
                 "and run again")
    finally:
        partial.unlink(missing_ok=True)
    if log.failures:
        return stopped(log, target, "after building")
    if target.stat().st_size > args.max_mb * 1e6:
        log.warn(f"archive: {size(target.stat().st_size)}, above {args.max_mb:g} MB. Compare with the maximum file "
                 "size on the Moodle upload page; if it is too big, make the video smaller")
    print_summary(target, entries)
    print(f"\n{len(log.warnings)} warning(s); read the [warn] lines above." if log.warnings else "\nNo warnings.")
    if args.draft:
        print("This is a draft: do not submit it. Delete it when you are done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
