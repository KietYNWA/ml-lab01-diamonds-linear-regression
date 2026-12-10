# Run the whole project on Google Colab

`Lab01_Diamonds_Colab.ipynb` reruns the project on a clean Colab machine (Linux) and checks that every saved number comes back. It installs the pinned packages of `requirements.txt` and runs `tools/run_all.py --fresh`, which works in a temporary copy of the repository. With `--fresh` it first deletes the saved results and model files in that copy, so every number, the test scores included, is recomputed on Colab:

1. `common.check()`: the processed train and test files equal a fresh build from `data/raw/`;
2. the notebooks, top to bottom and in order (`eda/01`, `eda/02`, `models/M1` to `M5`, then `models/evaluation_extras.ipynb` if it exists), each from empty outputs in a new kernel started from the notebook's folder;
3. `report/make_figures.py` (if it exists): the report's tables and numbers in `report/generated/*.tex` against the saved files, as text;
4. the unit tests (`python -m unittest discover -s tests`);
5. every number in `models/results/*.json` against the saved file (relative difference at most 1e-6).

Nothing in the repository changes: `run_all.py` hashes its files before and after the run. The project uses no GPU, so a CPU runtime should be enough (inferred, not tested on Colab). The Streamlit app is not run on Colab: run it on your own computer with `python -m streamlit run app.py` (main `README.md`, "Run it").

**Colab itself was not tested.** The notebook was run locally (outside Colab its Drive and installation steps are skipped), and `run_all.py --fresh` passed on a Windows machine; the menu names, dialogs and times on Colab below are expected, not observed, and whether every number stays within the tolerance on Linux is what the run will show (inferred, not tested on Colab).

A step-by-step guide in Vietnamese is in [`HUONG_DAN_COLAB_vi.md`](HUONG_DAN_COLAB_vi.md).

## Steps

1. **Make `repo.zip`**, one of:
   - The submission archive `Group 13.zip`, renamed `repo.zip` (a grader has only this file).
   - GitHub (group members only: the repository is private): open the repository, choose the branch to check, **Code → Download ZIP**, rename the file `repo.zip`. The branch must contain `tools/run_all.py`.
   - From a local clone, on the branch to check: `git archive --format=zip --output ../repo.zip HEAD` (committed files only).
   The notebook looks for the folder that holds `common.py` and `tools/run_all.py` at any depth.
2. **In Google Drive**, create the folder `MyDrive/Lab01_Diamonds/` and upload `repo.zip` into it.
3. **In Colab**, open `colab/Lab01_Diamonds_Colab.ipynb` (File → Upload notebook), keep the CPU runtime, choose **Runtime → Run all**, and allow access to Google Drive. The installation and the run take several minutes (`run_all.py --fresh` alone took about 2 to 6 minutes on a Windows machine; the time on Colab was not measured). After step 4 of the notebook, check that the printed versions are those listed in the **Comment** cell under it.
4. **Results**, in `MyDrive/Lab01_Diamonds/`:
   - `run_all_report.md`: PASS or FAIL, the time of every step, every difference found, Python and package versions;
   - `run_outputs/`: the executed notebooks and the results files of the run (replaced on each run);
   - `run_outputs.zip`: the report and `run_outputs/` in one file, to send back.

JupyterLab, pinned in `requirements.txt`, is not installed on Colab: Colab is itself the notebook interface, and `run_all.py` executes the notebooks with nbclient.

## The same check without Colab

From the repository root, with the pinned environment (nbclient, nbformat and ipykernel come with JupyterLab; otherwise `python -m pip install nbclient nbformat ipykernel`):

```bash
python tools/run_all.py                    # report in run_all_report.md (git ignores it)
python tools/run_all.py --fresh            # also deletes the saved results in the copy, so every number is recomputed
python tools/run_all.py --report ../run_all_report.md --save-notebooks ../run_outputs
```

Other options: `--keep-temp` (keep the temporary copy), `--timeout` (seconds per cell, default 1800), `--rtol` and `--atol` (tolerances of the comparison, default 1e-6 and 1e-12). The exit code is 0 only if every step passed.
