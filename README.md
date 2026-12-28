# How much normal data does an alarm limit need?

Code and results for the paper *How much normal data does an alarm limit need? Evidence from two simulated plants, a compressor and 56 wind turbines* (manuscript in preparation).

A fault detector raises an alarm when a score passes a limit. We measured how often a limit set from a short normal record gives too many false alarms later. The target is 1% false alarms, and a limit is called reliable if at most 2% of later normal scores exceed it.

## Folders

| Folder | Content |
|---|---|
| `code/` | Download and test scripts. Predictions and decision rules are at the top of each main test script. |
| `pipeline/` | Simulated gas pipeline (C and Python), its test and its results |
| `runs/` | Result files of all tests |
| `logs/` | Output of the scripts |
| `analysis/` | Number checks and the figures of the paper |
| `exploratory/` | Two calculations on the hold-out check, made after all other results were known |

## Scripts

| Script | Data | Purpose |
|---|---|---|
| `get_tep.py` | Tennessee Eastman | Reads the needed runs from the public files |
| `pilot.py`, `pilot2.py`, `pilot3.py` | Tennessee Eastman, modes 1 to 3 | Exploratory pilots, including the Kalman filter |
| `confirm.py` | Tennessee Eastman, modes 4 to 6 | Confirmation of the pilots |
| `detectors.py` | Tennessee Eastman, modes 2 to 6 | Other detectors |
| `pipeline/pipeline_test.py` | Gas pipeline | Second simulated plant |
| `metro.py` | MetroPT-3 | Train compressor |
| `wind.py` | CARE to Compare | 36 wind turbines |
| `wind2.py`, `wind3.py` | CARE to Compare | Better detectors and daily renewal; `make_wind3.py` creates `wind3.py`, which corrects the scoring of 11 faults |
| `ready.py` | CARE to Compare | Hold-out check |
| `farms.py`, `fresh.py` | Kelmarsh, Penmanshiel | Download and confirmation on 20 further turbines |
| `checked.py` | All 56 turbines | Hold-out check that judges the checked limit itself |
| `review_checks.py` | All 56 turbines | Scores from past data only, and the rule "keep if passed, set again if failed" |
| `ceiling_loo.py` | All 56 turbines | Best fixed limit, set from all other data of a turbine |
| `rules.py` | All 56 turbines | Upper confidence bound, daily renewal, other thresholds and height of the limits |

## How to run

```
pip install -r requirements.txt
export KF_ROOT=$PWD
python code/get_tep.py --help
```

The scripts read data from `$KF_ROOT/data/raw` and write to `$KF_ROOT/runs`. The LSTM tests need a GPU to finish in reasonable time. Trained models are not included. The original runs used Python 3.14.

The stored results can be checked without any download:

```
python analysis/check_numbers.py
python analysis/check_differences.py
python analysis/check_last_tests.py
```

### The last four scripts

They need `data/care/care.zip` (CARE to Compare) and the Kelmarsh and Penmanshiel archives in `data/farms`, both under `$KF_ROOT`. Run them in this order, because `checked.py` fills `data/cache`:

```
mkdir -p data/cache
python code/checked.py --care data/care/care.zip --farms data/farms --cache data/cache --stored runs --out runs/checked
python code/review_checks.py
python code/ceiling_loo.py
python code/rules.py
```

These tests were added when all other turbine results were known, so their data were not fresh. In `checked.py` and `rules.py` the predictions were fixed before the new values were calculated; `review_checks.py` and `ceiling_loo.py` are exploratory. After the runs, only file paths were changed in `review_checks.py`, `ceiling_loo.py` and `rules.py`. In `checked.py`, one line that merges the stored files was corrected before any result was shown.

## Data

The raw data are not included. Please download them from the publishers and follow their licences.

| Data | Source |
|---|---|
| Tennessee Eastman, multimode | doi:10.11583/DTU.13385936 |
| Gas demand of Great Britain | https://zenodo.org/record/3572726, save as `pipeline/gb_demand_2017_2018.csv` |
| MetroPT-3 | doi:10.24432/C5VW3R |
| CARE to Compare, version 6 | doi:10.5281/zenodo.15846963 |
| Kelmarsh | doi:10.5281/zenodo.16807551 |
| Penmanshiel | doi:10.5281/zenodo.16807304 |

## Note on the hold-out check

In `ready.py` and `fresh.py` the check tests a limit from the first half of the record, while the limit that is judged comes from the whole record. `checked.py` judges the checked limit itself.

## Licence

The code is under the MIT licence, see `LICENSE`. The raw data belong to their publishers and have their own licences.
