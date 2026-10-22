# kaggle-runner

Runs GPU experiments on Kaggle from anywhere that can reach GitHub. GitHub Actions holds the
Kaggle token and talks to the Kaggle API; results come back on the `results` branch.

```
experiments/<name>/  ──kaggle-push──▶  Kaggle kernel bkiani86/kr-<name> (GPU)
                                              │ runs
results branch ◀──kaggle-fetch── log + /kaggle/working outputs
```

## One-time setup

1. Repository secret **`KAGGLE_API_TOKEN`**: Kaggle → Settings → API Tokens → Generate New Token,
   then GitHub → Settings → Secrets and variables → Actions → New repository secret.
2. Optional repository variable **`KAGGLE_USERNAME`** (defaults to `bkiani86`).

## An experiment

```
experiments/my-exp/
  main.py            entry point (or main.ipynb)
  experiment.json    optional settings
  utils.py, ...      any extra files; bundled and unpacked next to main.py on Kaggle
```

`experiment.json` (all keys optional):

| key | default | meaning |
|---|---|---|
| `accelerator` | `"NvidiaTeslaT4"` | Kaggle machine: `NvidiaTeslaT4` (2×T4), `NvidiaL4`, `NvidiaL4X1`, `TpuV5E8`, ... or `"cpu"` |
| `internet` | `true` | allow pip installs and downloads inside the kernel |
| `datasets` | `[]` | Kaggle datasets to mount, e.g. `"owner/dataset-slug"` → `/kaggle/input/dataset-slug` |
| `competitions` | `[]` | competition slugs to mount |
| `kernels`, `models` | `[]` | other kernels / models to mount |
| `timeout_seconds` | none | maximum run time |

Write anything you want back to `/kaggle/working/` (metrics JSON, CSVs, plots). Files over 40 MB
are skipped when fetching (listed in `status.json`) so the results branch stays small.

The folder name must be 3–50 characters of `a-z`, `0-9` and `-`. The Kaggle kernel is
`kr-<name>`; pushing again creates a new version of the same kernel.

## Running

From the Actions tab (Run workflow) or from a terminal with `gh`:

```
python tools/kr.py push  my-exp            # send to Kaggle
python tools/kr.py fetch my-exp --wait 30  # poll up to 30 min, then pull log + outputs
python tools/kr.py show  my-exp            # print the latest results already fetched
```

Results land in the `results` branch under `results/<name>/push.json` and
`results/<name>/run/` (`status.json`, Kaggle log, output files).

GPU time counts against the Kaggle account's weekly quota. The Actions jobs only push and fetch,
so they use little of GitHub's free minutes; long `--wait` values are the main cost.
