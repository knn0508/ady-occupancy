# Third-party packages and licences (versions = requirements.lock.txt)
Checked from installed package metadata on 2026-11-27. All allow commercial use.

Direct dependencies (requirements.txt):
| Package | Version | Licence |
|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause (+ bundled permissive) |
| pandas | 3.1.1 | BSD-3-Clause |
| pyarrow | 26.0.1 | Apache-2.0 |
| scipy | 1.18.1 | BSD-3-Clause |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| lightgbm | 4.7.0 | MIT |
| xgboost | 3.4.1 | Apache-2.0 |
| catboost | 1.2.10 | Apache-2.0 |
| optuna | 5.1.0 | MIT |
| PyYAML | 6.0.4 | MIT |
| holidays | 0.91 | MIT |
| convertdate | 2.4.1 | MIT |
| pytest (tests only) | 9.2.0 | MIT |

Transitive packages are MIT, BSD, Apache-2.0, PSF or MPL-2.0 (tqdm), with these two to note:
- PyMeeus 0.5.12 (dependency of convertdate): LGPLv3. Used unmodified as a library; LGPL permits
  commercial use. Not vendored or modified.
- nvidia-nccl-cu13 2.32.6 (pulled in by the xgboost Linux wheel): NVIDIA proprietary licence
  (redistribution of the binary permitted, commercial use allowed). It is not used: the whole
  pipeline runs on CPU only.

No pre-trained models, no LLMs, no paid or commercial APIs anywhere in the pipeline.
Models are fitted from scratch on the competition train.csv.
