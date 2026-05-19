# Datasets

Chronos ships with **deterministic synthetic traces** for every dataset
mentioned in the paper so that the experiments run end-to-end out of the box.
This document points at the **public, real-world sources** used in the paper.

Drop the downloaded files into `data/raw/<name>/*.csv` (one
`timestamp,bandwidth_mbps` row per line for ABR; format documented below for
each dataset) and `load_dataset(name, root=Path("data/raw"))` will pick them up
in preference to the synthetic fallbacks.

---

## 1. Adaptive Bitrate Streaming (ABR)

The ABR experiments in §5 use four network-trace corpora.

### 1.1 Oboe
A diverse mix of throughput traces collected by the original Oboe paper.

* Paper: Akhtar et al., *Oboe: Auto-tuning Video ABR Algorithms to Network
  Conditions*, SIGCOMM 2018.
* Trace download: <https://github.com/USC-NSL/Oboe> (see the `traces/` folder).

### 1.2 FCC Broadband
The U.S. Federal Communications Commission's *Measuring Broadband America*
project — a multi-million-row dataset of household-level throughput
measurements.

* Landing page: <https://www.fcc.gov/oet/mba/raw-data-releases>
* Pensieve preprocessing scripts: <https://github.com/hongzimao/pensieve>
  under `traces/fcc/`.

### 1.3 3G/HSDPA
Norwegian Telenor's 3G/HSDPA mobile-network traces collected by Riiser et al.

* Reference: Riiser, Vigmostad, Griwodz, Halvorsen, *Commute Path Bandwidth
  Traces from 3G Networks*, MMSys 2013.
* Download: <https://github.com/hongzimao/pensieve/tree/master/traces/3g>

### 1.4 Puffer
A live streaming research platform with throughput measurements collected at
scale from real users.

* Project page: <https://puffer.stanford.edu>
* Data dumps: <https://puffer.stanford.edu/data/>
* Paper: Yan et al., *Learning in situ: a randomized experiment in video
  streaming*, NSDI 2020.

---

## 2. CartPole (§5 / §6.2 case study)

CartPole-v1 is loaded directly from
[Gymnasium](https://gymnasium.farama.org/), no extra dataset required:

```python
import gymnasium as gym
env = gym.make("CartPole-v1")
```

---

## 3. Spark TPC-H Scheduling

The scheduling experiments use a synthetic generator that mirrors the
TPC-H benchmark workload shape (22 queries with varying DAG depth and stage
counts). For **real** TPC-H traces, see:

* TPC-H specification: <https://www.tpc.org/tpch/>
* The Decima scheduler's data pipeline:
  <https://github.com/hongzimao/decima-sim>

Once you have the trace files, point `SchedulingEnvironment` at them by
overriding the `_load_workload` method — see
`algorithms/scheduling/scheduler.py` for the expected DAG schema.

---

## 4. Layout expected on disk

```
data/
└── raw/
    ├── oboe/         # *.csv, columns: timestamp, bandwidth_mbps
    ├── fcc/          # *.csv, same schema
    ├── 3g/           # *.csv, same schema
    ├── puffer/       # *.csv, same schema
    └── tpch/         # *.json, one DAG spec per file (optional)
```

If a folder is missing, the corresponding `load_dataset(name)` call silently
falls back to the deterministic synthetic traces shipped with the repo. This
keeps CI green even without the (potentially several-GB) raw downloads.
