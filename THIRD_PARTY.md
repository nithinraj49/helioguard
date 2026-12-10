# Third-party software, models and data

HelioGuard's own code is released under the Apache License 2.0 (`LICENSE`, Copyright 2026 Nithin Raj). That licence covers **this repository's code only**.
It does not change the terms of anything listed below. Licences were read on 2026-12-05 from the installed package metadata or from the sources' public pages;
where something could not be confirmed, the entry says so. Check the current terms yourself before redistributing or using this work commercially.

## Read this first: NRLMSIS (non-commercial)
The atmosphere model used for storm-time density (`helioguard/atmosphere_msis.py`) is **NRLMSIS 2.0, accessed through the `pymsis` package**.
`pymsis` itself is MIT-licensed, but the MSIS model it wraps is not: the pymsis README states that "the MSIS2 code is not available for commercial use without
contacting NRL", and the `MSIS2_LICENSE` file in the pymsis repository grants "a non-exclusive, non-transferable license ... for academic, non-commercial, purposes only"
(Naval Research Laboratory / U.S. Government). This repository does not copy MSIS source; `pymsis` is a declared dependency. **Anyone using the NRLMSIS-based code paths
for anything commercial must first obtain permission from NRL.** The Apache-2.0 licence on HelioGuard does not grant that permission.
Model reference: Emmert, J. T., et al. (2021), "NRLMSIS 2.0: A whole-atmosphere empirical model of temperature and neutral species densities", Earth and Space Science, 8, e2020EA001321, doi:10.1029/2020EA001321.

## Python dependencies
| Package | Version checked | Licence | Notes |
|---|---|---|---|
| pymsis | 0.13.0 | MIT (Regents of the University of Colorado) | wrapper only; see the NRLMSIS section above |
| PennyLane | 0.45.1 | Apache-2.0 | QAOA and the hybrid QNN, on classical simulators |
| pennylane-lightning | 0.45.0 | Apache-2.0 | `lightning.qubit` simulator |
| OR-Tools | 9.15 | Apache-2.0 | classical baseline (CP-SAT) |
| PyTorch | 2.14 (local), 2.11 (Colab run) | BSD-style (several component licences; see its metadata) | |
| transformers | 5.20.2 (local), 5.22.0 (Colab run) | Apache-2.0 | |
| peft | 0.21.2 | Apache-2.0 | LoRA adapters |
| accelerate | 1.15.0 | Apache-2.0 | |
| huggingface_hub | 2.2.0 | Apache-2.0 | Hub mirror of checkpoints |
| safetensors | 0.8.0 | Apache-2.0 | |
| torchao | 0.18.0 (Colab run only) | not verified here (not installed on this machine) | check before redistributing |
| NumPy | 2.5.4 | BSD-3-Clause (plus bundled components) | |
| SciPy | 1.18.1 | BSD-3-Clause | |
| sgp4 | 2.27 | MIT | |
| pydantic | 2.14.1 | MIT | |
| requests | 2.34.2 | Apache-2.0 | |
| pytest | 9.1.1 | MIT | development only |

## Models
| Model | Licence | Notes |
|---|---|---|
| Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct (Qwen team, Alibaba Cloud) | Apache-2.0 (the Hugging Face model cards show "License: apache-2.0"; the cards contain no further licence text) | The base models are downloaded, not stored in this repository. LoRA adapters trained here are derivatives of them; no adapter or checkpoint is committed. |

## Methods
- **GVPO** (Group Variance Policy Optimization) is implemented in `verispace_engine/gvpo.py` from the published method. The reference repository named in the project notes (`github.com/jszkc/GVPO`) was not used and no code from it is included.
- **GRPO** (the baseline) is likewise implemented here from its published description.

## Data
| Source | What is used | Terms and attribution |
|---|---|---|
| **GFZ Potsdam, Kp index** | Kp (3-hourly) series for the real storms behind the 1,000 train and 50 eval tasks (`tasks/*.jsonl`) and the space-weather fixtures | **CC BY 4.0** (as stated by the project owner; the GFZ data and legal-notice pages read on 2026-12-05 did not themselves state a licence, so confirm it on the dataset's DOI landing page). **Cite:** Matzka, J., Stolle, C., Yamazaki, Y., Bronkalla, O. and Morschhauser, A. (2021), "The geomagnetic Kp index and derived indices of geomagnetic activity", Space Weather, 19, e2020SW002641, doi:10.1029/2020SW002641. Dataset DOI: 10.5880/Kp.0001. |
| **CelesTrak SW-All** (space-weather indices compiled from NOAA and GFZ sources) | Kp, Ap and F10.7 for the Feb 2022 and May 2024 replays and the task storms. Committed excerpts: `tests/fixtures/sw_feb2022.csv`, `tests/fixtures/sw_may2024.csv` (added 2026-10-19; the exact download date was not recorded) | The CelesTrak space-weather page lists the files and states no terms of use or attribution requirement (read 2026-12-05). The pymsis README asks users of these data to cite CelesTrak and Matzka et al. (2021). |
| **CelesTrak GP and SATCAT** | Test fixtures only: `tests/fixtures/tle_51461.txt`, `tests/fixtures/gp_51461.csv` (one element set and one GP record for STARLINK-3181, NORAD 51461) and `tests/fixtures/satcat_2022-010.csv` (21 catalogue rows for the 2022-010 launch). **Source: celestrak.org, fetched 2026-10-19** (stated in `tests/test_celestrak_data.py`) | No terms are stated on the CelesTrak space-weather page. Keep these fixtures to this single element set and catalogue extract; they can be replaced by synthetic equivalents without changing any result (see `docs/release_audit.md`, item 5). |
| **Space-Track.org** (US Space Force catalogue) | Used on the author's machine to calibrate ballistic coefficients and build the QNN training intervals (`helioguard/data/spacetrack.py`) | **Raw Space-Track data is not redistributed.** The Space-Track user agreement restricts redistribution of raw data such as TLEs. This repository contains no Space-Track downloads: credentials are read from the environment or a git-ignored `.env`, downloads are cached in a git-ignored `.cache/`, and the committed `reports/*.json` hold only derived statistics (a median ballistic coefficient, object ids, counts and mean errors). The only element-set text in the Space-Track code's tests is a **synthetic** fixture (invented objects 99001 and 99002). To reproduce those reports you need your own Space-Track account. |

## Vendored in the demo page (`demo/vendor/`)
| Item | Version | Licence | Notes |
|---|---|---|---|
| three.js | r128 (`three.min.js`, from the three.js r128 release via cdnjs) | MIT (Copyright 2010-2021 three.js authors); text in `demo/vendor/three/LICENSE.txt` | Vendored so the page makes no third-party request. Not loaded by the page until the 3D view is added. |
| Barlow Condensed (weights 400, 600, 700, Latin subset, woff2) | 5.0.8 (Fontsource build, via jsDelivr) | SIL Open Font License 1.1 (Copyright 2017 The Barlow Project Authors); text in `demo/vendor/fonts/OFL.txt` | Used for headings. The files were downloaded once and are served from the page's own folder. |

## Not third-party
Spacecraft, fleets, altitudes, thrust values and rewards in the tasks are synthetic and **illustrative**, not operator data. Storm dates and Kp series are real (see GFZ above).
