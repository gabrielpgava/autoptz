# PR #2 — local macOS ARM64 validation

Initial validation: 2026-11-04; corrective follow-up: 2026-11-05. Scope: `gabrielpgava/autoptz`,
`fix/macos-arm64-tracker-packaging`, [PR #2](https://github.com/gabrielpgava/autoptz/pull/2).
All execution is local; no main changes, upstream writes, cloud CI, merge or release.

## Host and dependencies

- Apple M3 Pro, 12 CPU cores, 18 GB RAM; native `arm64`, no Rosetta.
- macOS 27.0.1 (26A434), Python 3.12.15, Xcode installed.
- Torch 2.15.0, torchvision 0.29.2, ONNX Runtime 1.24.1, NumPy 2.2.6,
  SciPy 1.16.3, cyndilib 0.1.3, PyInstaller 6.22.3.
- BoxMOT **distribution 19.0.0**; its module incorrectly reports **18.0.0**.
  Both values are now reported rather than conflated.
- Installed with `python tools/install.py --dev --packaging --editable --with-tracking`.
  `pip check` passed.

## Failures found and corrections

1. SciPy 1.15.3's ARM64 native extension failed macOS loader/Mach-O validation.
   BoT-SORT silently fell back to `simple_iou`; the mandatory preflight correctly
   failed. SciPy 1.16.3 fixed this host. Pin changed **only on Darwin ARM64**;
   Windows, Linux and Intel Mac retain 1.15.3, with marker regression tests.
2. ReID readiness previously meant constructor success, not inference success.
   A real OSNet forward now gates readiness; failed MPS initialization/warmup
   retries CPU. Invalid/failed runtime embeddings disable the backend and retain
   the error, rather than leaving an apparently active appearance service.
3. Default OSNet paths depended on CWD/BoxMOT's installation directory. They now
   resolve to the writable AutoPTZ `models/reid/` cache; BoxMOT creates a lock next
   to the checkpoint, so loading directly from a read-only bundle is unsafe.
4. The service's `active` flag could contradict disabled/responsive mode. It now
   reflects the same effective state as its displayed status.
5. The EP comparison lacked P95, mislabeled configured providers as actual
   placement, and could stop before testing CPU after a forward failure. It now
   reports tails, uses identical seeded inputs, continues after errors and exits
   nonzero if any provider benchmark fails.
6. One identity test attempted an actual InsightFace download and timed out after
   60 seconds. Missing-backend tests now explicitly isolate optional dependencies
   and perform no network/model loading. This initial failure was not a pass.
7. A Rosetta/mismatched venv could produce a mislabeled ARM64 build. The build
   rejects a host/Python architecture mismatch before dependency installation.
8. The first complete suite found three stale target-lock fixtures: a 10-pixel
   box is above the existing 2% cutoff in a 480-pixel frame, not below it.
   Fixtures now use 8-pixel boxes; new 9/10-pixel boundary tests preserve the
   existing runtime cutoff rather than changing PTZ policy to satisfy stale tests.
9. The first ARM64 bundle built but **failed actual ReID preflight**:
   `operator torchvision::nms does not exist`. The installed PyInstaller hook
   expects `torchvision._C`, while torchvision 0.29.2 loads `_C_stable.so`.
   Both that extension and private `.dylibs` were absent. The spec now collects
   native torchvision files recursively with explicit `.so`, `.so.*`, `.pyd`,
   `.dll` and `.dylib` patterns, preserving their directories. A static regression
    test checks the collection; the rebuilt app passed real-weight inference on
    both MPS and CPU from an unrelated working directory.
10. A second complete suite found an orchestration fixture that unintentionally
    initialized real detector/face models. Its background InsightFace download
    prevented timely worker shutdown, failing the source-close assertion.
    The module now isolates native model builders by default; focused tests
    provide their own fake stacks. All 70 orchestration tests then passed.
    This fixes test isolation, not production model-download cancellation.
11. Investigating the remaining skipped test found an obsolete `download=False`
    keyword in the cached-detector helper. It now uses `allow_download=False`,
    without network access. The test then genuinely ran and **failed**: YOLO11n
    did not detect a procedural silhouette in eight generated frames. The positive
    detection assertion is retained; no threshold, detector or synthetic renderer
    was changed to force a pass. This still needs a justified detection fixture
    or separately reviewed synthetic-scene improvement. Actual NDI detections
    do not make this automated assertion pass.

No identity thresholds, tracker association policy, physical PTZ control,
Windows/Linux build flow, or existing feature gates were changed.

## Detector: CoreML versus CPU

Command, run without concurrent inference:

```bash
/usr/bin/time -l .venv/bin/python tools/bench/ep_compare.py \
  --model autoptz/models/yolo11n.onnx --runs 100 --precision auto
```

Five warmups, 100 timed forwards, the same seeded float32 input per provider.
Provider options remain the application's `make_session` defaults.

| Requested / configured provider | Mean ms | P50 ms | P95 ms | Mean-derived FPS |
| --- | ---: | ---: | ---: | ---: |
| CoreML / CoreML | 8.83 | 8.77 | 9.40 | 113.2 |
| CPU / CPU | 22.01 | 22.15 | 23.26 | 45.4 |

ORT reported **11 CoreML partitions, 311/321 graph nodes supported**. This is
partition capability evidence, not CPU/GPU/ANE device placement. **ANE use is
unverified**: no Core ML/Instruments operator-device trace was collected.
Combined benchmark process maximum RSS: 234,225,664 bytes (~223 MiB).
These are model-only timings, not capture-to-display or capture-to-PTZ latency.

Detector: `yolo11n.onnx`, 10,741,318 bytes,
SHA-256 `00b33e3b96ee2b1c105314d23bb73ca0e19aebcb5ef88e579fae4d394a07d41c`.
The upstream `models-v1/SHA256SUMS` request returned 404; the existing legacy
download fallback supplied the model without an upstream integrity manifest.
The locally recorded hash is reproducibility evidence, not upstream attestation.

## Actual OSNet checkpoint and inference

Default `osnet_x0_25_msmt17.pt`, 3,057,863 bytes, fetched to the user cache from
BoxMOT's registered Google Drive URL (`id=1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF`).
SHA-256 `6f57607fed9f502b9efed546108132ee715df5a5b6e6932c6269bacb47f59f99`.

Validation separately loaded the checkpoint with `torch.load(weights_only=True)`
and compared **565 compatible tensors** against the instantiated model on each
device. No non-classifier/non-batch-counter tensors were missing. This rules out
the upstream loader's possible false success with zero matched pretrained layers.
Each forward produced a finite, L2-normalized `(1, 512)` embedding.

| Requested | Actual parameter device | Fallback | P50 ms | P95 ms |
| --- | --- | --- | ---: | ---: |
| MPS | `mps:0` | None | 11.97 | 12.60 |
| CPU | `cpu` | None | 6.02 | 6.53 |

Five warmups and 50 timed calls per device; one 128×256 synthetic person crop,
full `BodyReID.embed` path including preprocessing and CPU result materialization.
These validate real pretrained inference, **not identity accuracy** on people.
CPU was faster for this small single-crop workload; the MPS-first default was not
changed based on one microbenchmark. `AUTOPTZ_REID_DEVICE=cpu` is available.
Combined two-device process maximum RSS: 644,497,408 bytes (~615 MiB);
this is not a per-device incremental memory measurement.

Source `--check-tracking --reid-weights <absolute-cache-path>` also passed from
an unrelated working directory: `botsort`, MPS parameters, normalized `(1,512)`,
no fallback, `neural_engine_verified=false`. Its single forward was 13.43 ms,
maximum process RSS 657,195,008 bytes; this one-shot number is not P50/P95.

Weights and biometric data are not committed. The registry does not establish
the dataset/checkpoint's commercial redistribution rights; no ReID or InsightFace
weights are embedded in this validation build. Verify licensing before release.

## Real NDI and operator acceptance

A real NDI HX2 camera was discovered on the local network. A 15-second read-only
`tools/ingest_probe.py` run received **391 frames**, connected throughout, no ingest
errors; steady delivered throughput was approximately **26.5 FPS**.
No physical PTZ commands were sent.

An isolated native GUI then ran for approximately 180 seconds with a fresh SQLite,
face recognition and outputs disabled, and **digital PTZ only**. Metrics contain
no frames, names or appearance templates. It received **5,313 frames**; steady
delivered FPS P50 was 30.00. Seven simultaneous person tracks were observed.
Application-reported dropped frames: 8; estimated transport drops, stale and
duplicate counters: 0. NDI queue depth was unavailable (`-1`), not zero.

| GUI/worker metric after 15-second startup exclusion | P50 ms | P95 ms |
| --- | ---: | ---: |
| Reported pipeline latency | 55.30 | 65.85 |
| Ingest/wait | 33.24 | 36.67 |
| Detector stage | 20.14 | 22.27 |
| Tracker stage | 2.11 | 13.16 |
| Capture age | 1.35 | 6.19 |

Maximum parent RSS was 889,831,424 bytes (~849 MiB); child RSS reached 19,922,944
bytes. No build or model benchmark ran concurrently. These GUI telemetry samples
are stage observations, not independently instrumented physical actuation latency.

The operator reported “Manteve o alvo correto”, but **all 1,486 telemetry samples
were `idle`, with no target-marked track and no physical or digital PTZ activity**.
ReID remained enabled but `warming`, not active. Consequently this run proves
live NDI/detection/tracking throughput, **not manual selection or crossing
acceptance**.

An instrumented repeat foregrounded a distinctly titled test window and recorded
selection commands as well as telemetry. The operator again reported an active
target and successful crossings, but it recorded **zero selection commands**,
**all 1,490 target states `idle`**, no target-marked tracks and no ReID initialization.
It received 5,318 frames, with digital-only PTZ throughout. The operator-selection
and crossing acceptance therefore remains **unverified**, not passed. A positive
report alone does not override contradictory runtime evidence; the reason no
selection reached this test instance was not established.

This ingest result does not establish target-lock accuracy, crossing robustness,
stop-on-loss, physical calibration or 30-minute stability. Those require separate
operator/hardware acceptance; do not infer them from the model smoke tests.

## Automated checks and compiled bundle

- Ruff: passed for `autoptz/ tests/ tools/`.
- Ruff format: passed, 249 files.
- Mypy typed runtime/config gate: passed, 13 source files.
- Focused regression tests: passed, 76 cases before full-suite verification.
- Source and frozen `--selftest`: both passed ORT selection, spawned shared memory
  and message round-trips. Provider selection does not establish ANE use.
- `bash -n packaging/build_macos.sh`: passed.
- First full pytest run: 119 files, 2,216 cases, three stale-fixture failures,
  one skip, no crashes/timeouts. Second run: 2,220 cases, one orchestration
  fixture failure, one skip, no crashes/timeouts. A subsequent run completed in
  112.44 seconds with 2,219 passes and one skip, but the skip concealed the stale
  API call above. **Pre-follow-up result: 119 files, 2,220 cases in 117.50 seconds;
  2,219 passed, one failed, zero skips/errors/crashes/timeouts.** Only
  `tests/test_synthetic_people.py::test_real_detector_finds_a_silhouette` failed.
  Execution used one process per file for native-library isolation, without
  automatic retries. This was a failing suite, not a green result. Reproduce with
  `AUTOPTZ_MODEL_PATH="$PWD/autoptz/models/yolo11n.onnx" .venv/bin/python -m pytest tests/test_synthetic_people.py -q`.
- First ARM64 bundle: built in 179.42 seconds, maximum RSS 2,352,201,728 bytes
  (~2.19 GiB), approximately 1.3 GiB on disk. `file` confirmed Mach-O `arm64`.
  Real-weight frozen preflight failed as described above.
  The corrected build completed in **116.98 seconds**, maximum RSS 2,005,745,664
  bytes (~1.87 GiB); bundle apparent size 1,326,800,310 bytes. Its executable is
  native Mach-O `arm64`. `codesign --verify --deep --strict` passed; the signature
  is **ad-hoc**, with no Developer ID/team, not a notarized distribution build.
  Frozen `--check-tracking --reid-weights <absolute-cache-path>` passed on MPS
  (`mps:0`) and with `AUTOPTZ_REID_DEVICE=cpu` (`cpu`), each producing a finite,
  normalized `(1,512)` embedding, BoT-SORT active, no fallback and no errors.
  The MPS preflight maximum process RSS was 701,792,256 bytes (~669 MiB);
  its single timed forward was 14.21 ms, not a P50/P95 benchmark.
  Both builds use
  `python -m PyInstaller packaging/autoptz.spec --noconfirm`.
  This deliberately avoids the shell script's all-tier/pose/InsightFace downloads:
  only YOLO11n is bundled, and real OSNet weights remain external in writable cache.
  The full DMG/signing/notarization pipeline is not being exercised.

## Follow-up corrections

The detector failure was isolated with a real positive control: the same cached
YOLO11n detected people in the existing `autoptz/assets/mark_people_1080p.mp4`
(OpenCV vtest-derived, BSD-3-Clause; see `NOTICE.md`). Frame 0 contains a manually
annotated left-hand person at `(625,400,715,590)` in the 1920×1080 frame. The test
requires a person box with IoU ≥0.5 against that annotation, plus no detections
on a separate blank frame. Procedural animation assertions remain unchanged.
No detector weights, preprocessing, production confidence thresholds or model
defaults were changed. The eight tests in `test_synthetic_people.py` now pass.
The clip SHA-256 is
`65ebe8c49f504686da9469a5dfe1323f311d9a382e70cd63b86cb53b2e3b206b`.

Real model initialization now occurs once in a module-scoped fixture, not during
test collection. No weights are downloaded. Only an absent cached model is skipped;
an invalid explicit path or corrupt model fails instead of being silently skipped.
Both failure paths were checked in separate local pytest runs (two expected setup
errors and zero skips for each deliberately invalid configuration).

A separate startup bug was reproduced in the optional `AUTOPTZ_MODEL_SERVER=1`
process-worker path: target, identity-target and tracking-enable commands arriving
before `start()` were discarded because the command queue did not exist. The fix
buffers only those three controls, flushes them atomically in FIFO order, and
discards pending commands on stop. Physical nudge/home/menu/preset commands are
never buffered for delayed replay. Regressions cover ordered startup, concurrent
flush, stop/restart, failed-spawn cleanup/retry, stop during startup and exclusion
of physical commands both before and during startup or across a queue replacement.
The ordered-startup, startup physical-command and failed-spawn tests failed before
their runtime fixes and passed afterwards. Failed spawn retains pending controls
but closes the failed queues; a retry delivers controls once in the original order.

This does **not** explain the previous idle NDI trials: those used
`AUTOPTZ_MODEL_SERVER=0`, and no selection commands were observed. New offscreen Qt
tests trigger the real `Set Target` / `Set Target and Track`, `Stop Tracking` and
`Clear` QActions over a letterboxed 1920×1080 preview. They route commands through
the real client, supervisor and camera worker and assert the correct camera/track
ID and returned locked/paused/idle telemetry. No native model or physical PTZ is
started by these tests; they do not establish real crossing accuracy.

**Intermediate automated result: 119 files, 2,227 passed in 116.36 seconds; zero failures,
errors, skips, crashes or timeouts**, using the same isolated per-file execution
without automatic retries. Ruff, formatting (249 files), typed-core mypy (13 files)
and the focused worker/menu regressions also passed. This predates the final
startup/shutdown regressions below. The prior silhouette failure
is resolved with a justified fixture, not suppressed or converted into a skip.

The follow-up ARM64 bundle was rebuilt in 123.23 seconds, maximum RSS
1,824,030,720 bytes (~1.70 GiB). Its executable is Mach-O `arm64`, and local
`codesign --verify --deep --strict` passes. Signing remains ad-hoc, not Developer ID
or notarization. No new model weights were added.

### Native GUI shutdown and dependency collision

The first frozen file-playback smoke rendered the bundled licensed clip with
person boxes and BoT-SORT, but **aborted on SIGTERM (exit -6)**. Its crash report
showed native macOS termination while capture was still active; OpenCV reported
`Can't fetch data from terminated TLS container` and shared memory leaked.
Compilation/preflight success did not validate GUI shutdown.

Exit requests now queue `QCoreApplication.exit(0)` instead of re-entering native
`QApplication.quit()` from a close event or signal handler. Engine/store/frame
cleanup runs once on `aboutToQuit`, before the native loop returns, with a
`finally` fallback for a returned or raising loop. The signal hard-exit backstop
was removed: a forced process exit must not turn incomplete cleanup into success.
Tests cover queued signal delivery, repeated quit notification, normal loop return,
exceptional return and cleanup ordering. Window/Mark/restart callers use the same
exit request.

The environment also contained overlapping OpenCV wheels: contrib 4.11.0.86 and
standard 4.14.0.94, with `cv2` actually loading 4.14.0. This collision passed
`pip check`. Base requirements now share the standard `opencv-python==4.11.0.86`
owner already required by BoxMOT, InsightFace and Ultralytics. Both old owners
were removed together in the project venv and the single pinned wheel installed.
Native `cv2` reports 4.11.0, SIFT/ECC are present, and `pip check` passes.
This fixes dependency ownership; it does not establish that wheel overlap alone
caused the native shutdown abort. Earlier performance tables retain their original
environment/results rather than being represented as new measurements.

### Final follow-up verification

- **119 files, 2,240 passed in 114.61 seconds; zero failures, errors, skips,
  crashes or timeouts.** Tests ran in isolated per-file processes without retries.
  Ruff, formatting (249 files), typed-core mypy (13 files), `pip check` and
  `bash -n packaging/build_macos.sh` pass.
- Final ARM64 bundle: **120.93 seconds**, maximum build RSS **1,613,578,240 bytes**
  (~1.50 GiB). Mach-O is native `arm64`; `codesign --verify --deep --strict` passes
  with an ad-hoc signature only. The bundled native CV library contains the
  OpenCV **4.11.0** build identifier, confirming that the former 4.14 binary was
  not retained from the overlapping environment.
- Source and frozen `--selftest` pass again. Frozen real-weight preflight from
  outside the checkout passes on both MPS (`mps:0`) and CPU (`cpu`): BoT-SORT,
  finite normalized `(1,512)` embedding, no fallback/errors, ANE still unverified.
  These functional reruns are not new comparative latency benchmarks.
- The rebuilt **actual `.app` GUI** ran for 40 seconds from an unrelated scratch
  directory with no venv/Python path in its environment. A fresh SQLite profile
  used only digital PTZ and the bundled licensed clip/model; user profiles were
  untouched. Its own window showed person boxes, track IDs and Healthy/30 FPS.
  Capture reported 25.7 FPS during startup, then 30.0 FPS for three samples.
  SIGTERM completed in **0.337 seconds**, exit code **0**, no forced kill,
  traceback, CoreML execution error, TLS abort or SHM-leak warning. Maximum child
  RSS reported by the controller was **749,912,064 bytes** (~715 MiB).
  Screenshots, SQLite, logs and harness remain outside the repository.

This smoke validates normal bundled-file playback and shutdown, not real NDI HX2
decode, operator-selected crossings, or cancellation of stuck native I/O. Static
review identified pre-existing worker join-timeout paths that can discard handles
or report a stopped engine before every child has ended. They were not exercised
by the clean file exit and are not claimed fixed; the roadmap records the separate
shutdown/resource-ownership work. No physical PTZ movement was sent.

At follow-up time NDI discovery found zero sources, and the owner confirmed
**“Sem câmera agora”**. Real HX2 reception in the frozen GUI, selected-person
crossings, camera disconnect/reconnect and the 30-minute real-camera soak cannot
be accepted in this session. Prior positive operator reports remain unverified.

## Merge readiness

**The reproduced automated and native-GUI blockers are fixed; real-camera
production acceptance remains pending.** The full local automated suite now
passes, including the detector and operator-command regressions; frozen file
playback and normal shutdown pass too. This does not establish real
operator-selected crossing/reacquisition performance or stuck-I/O safety.
The ARM64 build is suitable for controlled digital-only validation, not a claim
that live-production tracking acceptance criteria have all been met.
Native Windows/Linux/Intel Mac execution, ANE placement profiling and physical
PTZ/stop-on-loss/calibration/30-minute soak validation remain outside this evidence.
The build still emits an unresolved `libswiftCoreMedia.dylib` warning; live NDI
ingest was exercised in source, while the frozen GUI exercised file playback, so
frozen NDI HX decode still needs separate acceptance. No push is performed:
updating the open PR would trigger existing cloud workflows and needs explicit
owner authorization under the local-only policy.
