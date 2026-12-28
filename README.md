# Kinematic SDE

**[Open the interactive vibration lab](https://salemmorelli1.github.io/kinematic-sde/)** · [Methods and derivations](docs/math-formulation.md) · [Benchmark JSON](src/kinematic_sde/configs/results.json) · [Automated checks](https://github.com/salemmorelli1/kinematic-sde/actions/workflows/ci.yml)

**What can a test engineer infer when both gauges go silent for 90 seconds?** A simulated spring-mounted mass keeps vibrating. Its predicted displacement drifts back toward equilibrium while the range of plausible positions expands. Scrub the replay to see where the true position falls outside the estimated band.

Kinematic SDE combines irregular probe and accelerometer readings with a continuous-time PyTorch particle filter. It preserves what an engineer could have seen at each instant, even when the logger delivers old readings later. Every instrument and trace is synthetic.

## Try it in a minute

1. Open **Sensor outage** at 150 seconds. Hide **True position**, play through the return of the gauges at 190 seconds, then show the reference again. Toggle the Kalman overlay and compare interval widths.
2. Choose **Late batches**. The illustrated batch at 150 seconds contains 15 late readings. The engine replays ten earlier clock ticks once. Scroll through **Sensor arrivals** to compare sample and receipt times.
3. Choose **Load change**. The drive current shifts at 150 seconds. The change detector flags the new level while the estimated displacement still assumes the original equilibrium.
4. Select **Normal** to inspect the same noise realization without the disturbance. **Export replay** downloads all 161 frames. **Benchmarks** separates the single demonstration from the evaluation study.

GitHub Pages serves four recorded simulations from the Python package. All chart controls, comparisons and exports work in a browser. The local service also generates simulations for different seeds and offers paced WebSocket playback.

## Nintendo Switch Pro

Pair the controller or plug in a USB data cable. Open the dashboard over HTTPS or localhost, focus the tab, then press and release a button. Wait for **Switch Pro** in the header. The first press wakes the controller without starting playback.

| Switch Pro | Vibration lab |
| --- | --- |
| A / B | Play or pause / stop and return to Replay |
| L / R | Previous or next experiment |
| ZL / ZR | Step one frame backward or forward. Hold to scrub. |
| D-pad left / right | Change the uncertainty interval |
| D-pad up / down | Increase or decrease playback speed |
| X / Y | Cycle Replay, Benchmarks and Methods / toggle the Kalman estimate |
| Left stick | Move horizontally to scrub or vertically to adjust speed |
| Right stick | Scroll the page or pan wide tables |
| Press left / right stick | Toggle true position / probe readings |

Press **−** or click the controller icon to check the live inputs. If the buttons are reversed, choose **Nintendo Switch Pro** or **Standard** under **Button layout**. Select a binding and press a button or move a stick in the indicated direction to change it. Rest both sticks before using **Center sticks**. Increase the dead zone if there is still drift.

Preferences stay in this browser for this dashboard. Switching tabs, opening settings or disconnecting the pad pauses playback. The [Chromium checks](scripts/controller_smoke.py) simulate both standard and raw input. Physical button ordering can vary by browser and connection.

## What the experiment found

Each scenario uses **50 held-out test seeds** and 39 separate calibration seeds. Entries in the first three columns are mean per-run displacement RMSE in millimetres. KF denotes a linear Kalman filter. Coverage is the fraction of simulated true positions inside each nominal 90% interval, averaged across runs.

| Scenario | Fixed-step KF | Variable-step KF | Particle filter | Gaussian | Split | Adaptive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 0.421 | 0.417 | **0.276** | 89.2% | 89.2% | 90.2% |
| Late batches | 0.477 | 0.474 | **0.350** | 89.5% | 90.0% | 90.4% |
| Load change | 0.518 | **0.515** | 0.617 | 64.9% | 89.3% | 90.4% |
| Entire outage run | 0.495 | 0.492 | **0.418** | 89.8% | 88.6% | 89.7% |
| Only the 90 s gap | 0.656 | 0.656 | **0.649** | 90.2% | 86.4% | 87.6% |

- **Missing readings.** During the gap, the 90% split interval averaged 2.057 mm wide and covered 86.4% of positions. The Gaussian band averaged 2.173 mm and covered 90.2%. A nominal level does not promise coverage in every outage.
- **Delayed readings.** Replaying late data reduced mean RMSE from 0.35398 to 0.35018 mm. The paired reduction was 0.00381 mm with a standard error of 0.00146 mm. It cost an average of 569 additional tick evaluations per trial. The benefit was small here.
- **Model mismatch.** The variable-step KF had the lowest error under a preload change. The particle filter’s Gaussian interval covered only 64.9%. Split calibration raised coverage to 89.3% while increasing mean width from 0.941 to 1.671 mm. A wider band cannot fix a biased center.

The adaptive comparison uses delayed simulated reference labels. The fixed split calibration knows the scenario and tick. The published results describe this fixture and its specified disturbances. They do not establish performance on real equipment.

## Run locally

Use 64-bit Python 3.11–3.13. In Windows Git Bash, start from the cloned repository. The CPU wheel keeps the install independent of CUDA.

```bash
python -m venv .venv
if [ -f .venv/Scripts/activate ]; then
  source .venv/Scripts/activate
else
  source .venv/bin/activate
fi
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu
python -m pip install -e ".[dev]"
python -m pytest -q
kinematic-sde
```

Open the [local dashboard](http://127.0.0.1:8001/) or [interactive API](http://127.0.0.1:8001/docs). Leave the terminal running while using the service. Press **Ctrl+C** to stop it. The first request for a scenario computes its calibration sample and may take several seconds. The server caches results in memory.

For Docker, run `docker compose up --build` and open the same dashboard. The container runs as an unprivileged user with a read-only root filesystem and exposes port 8001 on localhost. Stop it with `docker compose down`.

| Interface | Result |
| --- | --- |
| `GET /healthz` | Service health |
| `GET /api/runs/delay?seed=42` | A complete synthetic run with a different seed |
| `GET /api/benchmark` | Frozen holdout metrics and standard errors |
| `WS /ws/outage?start=70&speed=10` | One JSON frame per tick from index 70 at 10× speed |

Profiles are `normal`, `delay`, `outage` and `load`. Seeds 2000–2038 are reserved for calibration. The WebSocket accepts a starting frame from 0 to 160 and speed from 0.5 to 100. It streams a completed simulation at the recorded time intervals. There is no hardware ingestion endpoint.

## Inspect and reproduce

| Question | Implementation |
| --- | --- |
| Where do the signals come from? | [Generator](src/kinematic_sde/simulation.py) and [fixture parameters](src/kinematic_sde/configs/bench.yaml) |
| How does time enter the dynamics? | [Exact transitions and Euler–Maruyama](src/kinematic_sde/dynamics.py) · [Decision record](docs/ADR-001-continuous.md) |
| What if packets arrive out of order? | [Bounded replay](src/kinematic_sde/replay.py) · [Decision record](docs/ADR-002-replay.md) |
| How are uncertainty and changes evaluated? | [Calibration](src/kinematic_sde/calibration.py) · [Change detector](src/kinematic_sde/changepoint.py) · [Study](src/kinematic_sde/benchmark.py) |
| How does a frame reach the screen? | [HTTP and WebSocket API](src/kinematic_sde/api.py) · [Pages build](scripts/build_pages.py) · [Browser tests](scripts/browser_smoke.py) |

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ruff check src tests scripts
ruff format --check src tests scripts
mypy src
kinematic-benchmark > study-local.json
python scripts/check_results.py study-local.json
python -m pip install -e ".[ui]"
python -m playwright install chromium
python scripts/browser_smoke.py --api
python scripts/build_pages.py
python scripts/browser_smoke.py
```

The [workflow](.github/workflows/ci.yml) tests the installed package on three Python versions. It reproduces the study on Python 3.12, checks Docker, exercises both dashboards, publishes the tested Pages artifact from `main` and verifies the public revision and controls. The browser tests use 1440 px and 390 px viewports.

Part of a portfolio of reproducible decision tools alongside [Aegis Resolve](https://github.com/salemmorelli1/aegis-resolve).
