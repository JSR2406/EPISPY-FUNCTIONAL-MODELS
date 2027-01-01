# EpiSpy · Synthetic Research Contract

Experimental repository for reproducible **structural validation**, not a
clinical prediction service. The historic artifact files and data are unverified
and must not be used to diagnose, assess disease risk or guide treatment. No
clinical prediction, model loading, training, medical recommendation, personal
data entry, external enrichment or provider call is enabled in this review
branch.

## Run locally

Python 3.11+:
```sh
python -m pip install -r requirements.txt
python research.py
python -m pytest -q
python api.py
```

- `GET /research/eval`: fixed synthetic development, validation and held-out
  structural contract cases, expected/actual labels, confusion counts and stable
  fixture digest; never an estimate of disease/model performance.
- `GET /research/artifacts`: original Git tree metadata; no bytes are loaded.
- `GET /health`: explicit disabled-model/provider/prediction status.
- Old POST prediction endpoints return 410 without parsing inputs.
- `python check_models.py` prints recorded metadata only. Optional
  `--verify-bytes` hashes known local pickle blobs without deserializing.
  A match establishes **byte identity only**, not safety, origin, training
  provenance, performance or clinical validity. Verification was not run on
  the actual committed binaries during this review.

The historic code claimed 22 features but passed 24, fit preprocessing on the
full synthetic cohort before a split, used internally computed clinical-like
labels and emitted fallback percentages if prediction failed. Neither historical
data origin/license nor model training metadata, integrity or clinical
performance was independently validated. The six serialized artifacts and
seven data files remained untouched; only Git metadata was inspected. Historical
training/provider scripts are disconnected in this branch, with prior source
retained in Git history. The synthetic harness validates type/order/known
categorical flags and missing context without inventing absent features; labels
are hand-authored contract verdicts, not patient or disease classes. The
development, validation and held-out datasets are small, distinct contract
fixtures rather than a clinical benchmark; no fitting or calibration occurs.

Production clinical deployment is explicitly out of scope. Independent clinical
and data governance review, approved provenance and license, secure artifact
format/training pipeline, patient privacy/security/consent, real-world evaluation
under qualified oversight, calibration, fairness and safety review would be
required before any clinical-facing functionality. Do not submit personal
health data.
