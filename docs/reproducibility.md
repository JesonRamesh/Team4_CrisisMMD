# Reproducibility guide

This guide follows the coursework's actual submission requirements: preparation, exact CPU/full commands, configurations, seeds, hardware, selected checkpoints and retained numerical artifacts. Reproducibility is 10 CW marks; no more detailed marking allocation was supplied. See the [requirement-to-evidence map](marking_evidence.md) and [research sources](reference_practices.md).

The integrated delivery contains Eric's C1 models, recorded experiments and checkpoint handoff through commit `9aa66c90df8f594033fc4399c1730c0e0866cbba`, followed by the reproducibility and report-figure work. These components are delivered together in `main`; the source branches are `feature/part-c1-integration` and `feature/reproducibility-report-figures`.

## 1. Environment and preparation

Reference: CPython **3.13.5** on Windows 11; pinned direct/transitive dependencies in [requirements-lock.txt](../requirements-lock.txt). The clean verification environment uses **torch 2.11.0+cpu**, **torchvision 0.26.0+cpu**, NumPy 2.3.1, pandas 2.3.1, scikit-learn 1.7.2, Matplotlib 3.10.3 and CodeCarbon 3.3.2. The [reference environment snapshot](../configs/environment_reference.json) describes the pre-existing verification environment, which used the matching CUDA 12.8 wheels; the fresh CPU verification is recorded separately under `results/repro/`. Neither snapshot is claimed as every historical training environment.

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lock.txt
```

Linux/macOS: create a Python 3.13 virtual environment and activate it with `source .venv/bin/activate`. Linux uses the CPU wheel command above; macOS installs the same public versions from PyPI, then the lock file. The current revision's installation verification was on Windows; this is not a claim that a Linux/macOS run was tested. GPU users may use the official `cu128` wheel index for the same PyTorch versions. [PyTorch's version-specific installation page](https://pytorch.org/get-started/previous-versions/#v2110) provides the supported combinations.

Follow the README data instructions. Model reproduction requires the six **official agreed-label TSVs** and, for image/fusion, the **team's existing feature cache**. Raw images are unnecessary for cached-feature inference or retraining. Do not regenerate features. The [recipe](../configs/reproduction.json) contains split counts/hashes, class/model settings, seed policy and the cache/mask hashes. Cache SHA-256 is `c8443e3e840cb487bfe121ab3e7ce3f88934eb2c3ad643f4c9705cc000baeb68`.

```powershell
python -m src.repro_audit --preflight
# If the official TSVs are elsewhere:
python -m src.repro_audit --preflight --data-root "C:/path/to/CrisisMMD_v2.0"
```

Preflight verifies all six TSV counts and reference hashes, nonempty string IDs, image-ID uniqueness, training-only vocabularies and shared cache bytes. It fails when required inputs are absent or altered. The reference TSV hashes identify the files used by the group, not a new dataset release. Metadata preparation does not silently substitute all-label splits or drop model-specific rows.

## 2. Level A: recompute saved results and rebuild report figures

This level needs no weights or cache. Official TSVs are optional for the artifact audit; without them it verifies cross-model sample consistency and warns that external membership has not been checked.

```powershell
python -m src.repro_audit
python -m src.report_figures
```

The audit exits nonzero on inconsistencies and writes `results/repro/audit.json`. It checks model/seed coverage; 182 CSVs' IDs, labels, probabilities and argmax; all-class macro/weighted F1, accuracy, per-class counts and confusion matrices; best validation epoch; C1 fixed masks; unique environmental IDs and run coverage; and the committed A/B/C `runs.csv`/`summary.csv` tables, including sample SD and median-validation seed selection. With official TSVs available it also checks exact row membership/order and regenerates masks in memory to validate the committed mask.

Expected complete delivery: **55 result records = 54 learned runs + one deterministic majority result**, **182 prediction CSVs**, **six aggregate tables**, **70 historical environmental records**. The ledger also contains debug/search/cache runs and therefore has more rows than the final-result set. Audit success proves saved-artifact consistency. It does not prove fresh checkpoint inference, successful CPU retraining, or perfect historical energy accounting.

`src.report_figures` creates seven vector PDFs and seven PNGs in `figures/report/`, with source CSVs, [English captions](../results/report/captions.md) and an input/output fingerprint manifest in `results/report/`. See the [figure catalogue](report_figures.md). Existing team summaries/figures can separately be rebuilt from saved results:

```powershell
python -m src.aggregate --part A --task informative
python -m src.aggregate --part B --task humanitarian
python -m src.aggregate_c1
python -m src.env_report --ci-range 150 300
```

These commands perform no inference and do not add tracker rows. Material verification/plotting energy is not assumed to be zero simply because a command does not log it automatically; disclose the report's measurement boundary.

## 3. Level B: restore and evaluate selected checkpoints

[configs/checkpoints.json](../configs/checkpoints.json) maps each of 18 learned model variants to its median-validation seed, best epoch, original metrics, filename and SHA-256. The coursework requires a selected checkpoint for each compulsory task; this broader manifest also supports the team's per-model handoff convention. On 8 December 2026 all 18 files in the supplied Drive-download archive matched these selections and passed strict restoration against the paired final metrics. The nine previously recorded hashes were unchanged; the other nine fingerprints now identify the supplied bytes, rather than independently establishing their original training provenance. All 18 are available for subsequent inference checks.

Repeat the file and restoration checks after downloading:

```powershell
python -m src.verify_checkpoints
# Optionally also verify the downloaded archive and shared feature file:
python -m src.verify_checkpoints --archive "C:/path/to/checkpoints.zip" --features "C:/path/to/resnet18_imagenet1k_v1.pt"
```

This writes `results/repro/checkpoint_inventory.json` and exits nonzero on missing/mismatched files, metadata or states. It does not run a forward pass, generate predictions or append an experiment row.

Download original `.pt` files from the [team Drive checkpoints folder](https://drive.google.com/drive/folders/1XVTn41aTaLCrW2QymZhw8sJ1cst_LEBN) into `checkpoints/`. The default command below verifies the file SHA, restores the architecture/vocabulary on CPU and checks the paired metadata; it performs no forward pass:

```powershell
python -m src.evaluate_checkpoint --checkpoint checkpoints/A-inf-fusion-textcnn-s0-final-01.pt --metrics results/A/informative/fusion_textcnn/seed0/metrics.json --sha256 b81284dca2f22d90e3e6f72a99c656f632698b206badfc0307d9dfbe05fd1c76
```

After separately agreeing a fresh experiment ID, add `--execute --exp-id <approved-id>` and use an isolated output root:

```powershell
$env:CRISISMMD_OUTPUT_ROOT = "reproductions/checkpoint-cpu-review"
python -m src.evaluate_checkpoint --checkpoint checkpoints/A-inf-fusion-textcnn-s0-final-01.pt --metrics results/A/informative/fusion_textcnn/seed0/metrics.json --sha256 b81284dca2f22d90e3e6f72a99c656f632698b206badfc0307d9dfbe05fd1c76 --device cpu --execute --exp-id <approved-id>
Remove-Item Env:CRISISMMD_OUTPUT_ROOT
```

Use a concrete unused ID in place of the placeholder. Bash equivalents set `export CRISISMMD_OUTPUT_ROOT=...` before execution and `unset CRISISMMD_OUTPUT_ROOT` afterwards. This matters because the output-root variable also redirects subsequent plotting outputs.

The evaluator uses the saved epoch and vocabulary, the shared cache and official dev/test splits. C1 uses all five fixed conditions; random training dropout is disabled. It retains predictions, hashes, environment records and a field-by-field comparison to the source metrics. Default absolute metric tolerance is `1e-6`; a different predicted class can exceed it and is reported as a reproduction discrepancy, not silently accepted. No hyperparameters or checkpoints are chosen using the new test outputs.

Legacy A/B checkpoints omit some provenance fields, including embedded class labels. The evaluator therefore requires their original filename, SHA and paired metrics, uses the official label order, loads state strictly, and records `labels_embedded_in_checkpoint=false`. C1's complete embedded metadata is checked directly. Merely being able to load a legacy file cannot independently prove its historical label mapping.

Actual inference appends a new `EnvRun` record under the separate output root; `cache_checkpoint_used` starts with `evaluation; ` so the environmental reporter classifies it as Evaluation. Keep that ledger and metadata with any subsequent group total. Do not delete or overwrite the original 70 rows.

## 4. Level C: full CPU retraining

```powershell
python scripts/reproduce.py --device cpu --suffix 02 --output-root reproductions/cpu-final-02 --plan-json reproductions/cpu-final-02-plan.json
```

The default only prints/saves a plan. It includes the A majority baseline; every A learned model at seeds 0/1/2; B's five architectures with ordinary and weighted CE at all three seeds; and C1 baseline/dropout/ablation at all three seeds: **55 commands**. Use `--parts A`, `--parts B` or `--parts C` to scope a plan. `--device cuda` changes the device but retains the same configurations. `configs/reproduction.json` gives portable argument arrays; the runtime plan also captures the actual Python executable and output root.

The common budget is Adam, learning rate 0.001, batch size 64, maximum 20 epochs and patience 3. Embeddings are 128-d, text length 64, vocabulary min frequency 2; each task fits its own vocabulary. B class weights are computed from training labels only. Fusion keeps the same 512→256 image projection and 128-unit MLP while swapping the text encoder. C1 fixes the already validation-selected `p=0.50`; this final-run recipe does **not** repeat the original three-rate validation search. The original search scores and all four validation-only run records remain in the notes/ledger.

Actual execution additionally requires `--execute --approved-ids <json-file>`, where the JSON array contains every individually approved ID exactly once. The script checks inputs, rejects IDs already in the original ledger, requires an empty/new output directory, and directs all new checkpoints/results/figures/logs to that isolated root. It aborts on the first failed subprocess, whose `EnvRun` retains its outcome. A fresh two-digit suffix is required for any repeat. Never run an unreviewed plan merely to demonstrate the script.

The runtime/energy entries saved with a full run cover its training and final evaluations. Preserve the new ledger, resolved plan and preflight report; compare its resulting metrics against the committed results without replacing them. Cross-platform execution is supported by Python subprocess argument arrays, not shell-specific command strings.

## 5. Verification claims and limitations

The revision includes a fresh Windows CPU environment installation, saved-result audit, input checks, synthetic contract tests and figure rebuild. The [verification record](../results/repro/verification.json) identifies exactly what was executed. Model execution is governed by the README's experiment-ID approval rule; a printed plan, synthetic model test or successful checkpoint restoration must not be described as a completed fresh training experiment.

Historical training used Apple M4 Pro CPU, AMD CPU and NVIDIA RTX 4060/5060/5070 Laptop GPUs; per-run device/RAM information is retained in `env_tracker.csv`. Do not compare their training times or energy as if measured on one controlled machine. The existing random-seed settings cover Python, NumPy, Torch and cuDNN options, but do not guarantee bitwise identity across versions, hardware or CPU/GPU kernels. [PyTorch's reproducibility guidance](https://docs.pytorch.org/docs/stable/notes/randomness.html) explicitly describes these limits.

| Device recorded in original ledger | CPU threads | Recorded system RAM |
|---|---:|---:|
| Apple M4 Pro CPU | 14 | 26 GB |
| AMD CPU (Family 25 Model 117) | 16 | 16 GB |
| RTX 5060 Laptop GPU ×1 with AMD CPU | 16 | 16 GB |
| RTX 4060 Laptop GPU ×1 with Intel CPU | 32 | 17 GB |
| RTX 5070 Laptop GPU ×1 with Intel CPU | 20 | 34 GB |

These are the logger's reported thread counts and rounded system-RAM values, not GPU VRAM specifications. Historical package versions were not saved for every run.

## 6. Attribution and submission

Use the project README's official dataset/model references. CrisisMMD is distributed under CC BY-NC-SA 4.0; retain the dataset terms and attribution. Cite Ofli et al. (2020) separately for published accuracies, Torchvision/ResNet18 for the frozen encoder, and CodeCarbon for operational energy tracking. Repository practices and figure guidance adapted as ideas are linked in [reference_practices.md](reference_practices.md); no claim is made that high stars establish scientific quality. Preserve licences if code or assets are actually reused.

Before submission, repeat the checksum check on externally downloaded checkpoints and make sure the marker can access the Drive folder; include the report's qualitative cases, environmental narrative and contribution statement; confirm the module's AI-use wording and deadline on Moodle. Submit source, configurations, logs, numerical artifacts and figure code/exports, without the raw image archive, shared feature cache, checkpoints or virtual environment in Git. The external download instructions and checksums supply those dependencies.

After committing the reviewed snapshot, run `python scripts/build_submission.py`. It packages the Git commit into `reproductions/Team4_CrisisMMD-<commit>.zip`, rejects prohibited tracked data/weights/environments, and records the commit, file count and archive SHA-256 in `submission_manifest.json`. The archive is a code/results bundle; external inputs and the final group report/video remain separately delivered items.

## GitHub changes to include

| Commit to GitHub | Evidence it supplies |
|---|---|
| `README.md`, this guide and `docs/marking_evidence.md` | Preparation, exact CPU/full commands, hardware, expected outputs, grading-requirement mapping and honest verification boundaries. |
| `.python-version`, `requirements-lock.txt`, `configs/environment_reference.json` | A pinned and actually tested reference environment, kept distinct from historical machines. |
| `configs/reproduction.json`, `configs/checkpoints.json` | All model/seed settings, official split/cache/mask fingerprints, and all 18 selected weights mapped to epoch, results and checksum. |
| `src/repro_audit.py`, `src/verify_checkpoints.py`, `src/evaluate_checkpoint.py`, `scripts/reproduce.py`, output-root support in `src/config.py` | Executable saved-result audit, asset validation, selected-weight inference and isolated full retraining. |
| `tests/test_reproducibility.py`, `tests/test_checkpoint_reload.py` and existing C1 tests | Checks that commands parse, corruption is detected and model/mask contracts survive restoration. |
| `results/repro/` | The actual CPU verification, input, saved-prediction and all-checkpoint inventory records. Add newly executed inference results and their environmental ledger if those runs are approved and performed. |
| Original `results/A/`, `results/B/`, `results/C/`, `masks/`, `env_tracker.csv`, `env_tracker_meta.jsonl` | The retained predictions/probabilities, selected epochs, all-class metrics, fixed C1 conditions and original run history. Preserve these existing files. |
| `src/report_figures.py`, `figures/report/`, `results/report/`, `docs/report_figures.md` | Rebuildable report figures with source data, captions and statistical definitions. |
| `scripts/build_submission.py` | A code/results snapshot without private/local input assets. |

Keep the 18 `.pt` weights, ResNet18 cache, downloaded ZIP, raw data and virtual environments out of Git. Supply the accessible external download location and committed checksums instead. The brief does not publish internal submarks for the 10-point reproducibility criterion, so this evidence set is aligned with its stated requirements rather than a guarantee of full marks.
