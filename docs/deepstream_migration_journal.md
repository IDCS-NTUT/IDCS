# DeepStream and Low-Latency Control Migration Journal

## Purpose

This journal records the evidence, decisions, implementation plan, validation
results, and brief progress of each work session that modernizes the IDCS video,
tracking, estimation, and gimbal-control pipeline.

The target outcome is a measured reduction in sensor-to-actuator latency while
preserving detection range, target identity, safety behavior, and pointing
accuracy. FPS and inference latency are supporting metrics; they are not the
success criteria by themselves.

## Working plan

1. Establish a reproducible baseline on the PC, Jetson, and Raspberry Pi.
   Measure frame age and latency at capture, decode, inference, tracking,
   command publication, serial transmission, and encoder feedback boundaries.
2. Remove avoidable buffering and measure the effect of RTP jitter-buffer,
   queue, decoder, and encoder settings.
3. Build a minimal DeepStream proof of concept that keeps frames in NVMM from
   source/decode through TensorRT inference and exports detection metadata only.
4. Benchmark capture and inference resolutions against detection recall by
   distance, target pixel size, p50/p95/p99 latency, throughput, and GPU load.
5. Add and compare DeepStream tracking configurations, beginning with NvSORT
   and NvDCF before evaluating TensorRT ReID where identity data justifies its
   cost.
6. Add a timestamp-aware line-of-sight target estimator and validate its bearing
   and bearing-rate estimates using recorded data.
7. Implement PD plus consistently defined target-rate feedforward in shadow
   mode, compare it with the existing PID/MPC outputs, then validate on hardware
   under bounded safety limits.
8. Improve RS485 feedback scheduling and/or prediction so the controller is not
   falsely treated as 50 Hz when encoder observations arrive more slowly.
9. Migrate return-video overlay and encoding to a non-blocking DeepStream branch,
   retain existing ZMQ schemas during transition, and remove the legacy pixel
   path only after regression and hardware acceptance tests pass.

## Acceptance criteria (to quantify after baseline)

- Sensor-to-ControlCmd and sensor-to-serial-send latency reported at p50, p95,
  and p99, with a target chosen from the measured baseline.
- No hidden queue may grow without a latest-only/leaky policy in the live path.
- Detection recall and identity continuity must be reported by target distance
  and apparent pixel size.
- Closed-loop pointing error, overshoot, settling time, and target reacquisition
  must be no worse than the accepted baseline.
- Emergency stop, manual authority, command gating, and hard gimbal limits must
  remain independent of the perception pipeline.

## Session log

### 2026-08-16 — Repository survey and migration hypothesis

Progress:

- Mapped the PC, Jetson, RPi, shared schemas/configuration, launch scripts, test
  suite, stored gimbal traces, and current TensorRT/BoT-SORT/MPC paths.
- Identified a 200 ms RTP jitter buffer in the Jetson network receiver.
- Confirmed that received/captured NVMM frames are converted to CPU RGBA/BGR,
  copied into NumPy, uploaded to CUDA for inference, and returned through CPU
  memory before hardware encoding.
- Confirmed the active configuration uses 1080p video, a 1920-square search
  inference engine, a 960-square tracking engine, and BoT-SORT with ReID off.
- Confirmed the existing Kalman filter estimates gimbal plant state inside MPC;
  the PID path differentiates filtered target error and does not implement a
  clean target line-of-sight rate feedforward term.
- Read stored yaw sweep evidence showing approximately 50.9 ms mean RS485 reply
  latency and approximately 150.4 ms maximum latency.
- Initial SSH probes reached both configured devices but authentication was not
  available at that time. The user has now installed the public key; live
  read-only inventory and baseline discovery are in progress.

Decisions:

- Treat DeepStream primarily as a zero-copy pipeline and optimized metadata/
  tracking framework, not as an assumption that TensorRT execution itself will
  become faster.
- Preserve the current ZMQ message contracts during migration.
- Do not select a lower inference resolution until recall-versus-range evidence
  is available.

### 2026-08-16 — Live device inventory after SSH access was restored

Progress:

- Completed read-only SSH inventory of the Jetson at `192.168.0.5` and the
  Raspberry Pi at `192.168.0.3`.
- Verified that the local and Jetson copies of the five core perception/control
  files are byte-identical: `server.py`, `receiver.py`, `yolo_engine.py`,
  `multi_target_tracker.py`, and `controller.py`. Network, perception, and
  system configuration files also match. `control.yaml` differs and must be
  reconciled before hardware experiments.
- Measured healthy wired-link reachability: zero loss in the short tests, about
  0.8 ms average PC-to-device RTT, and about 0.2--0.24 ms average Jetson-to-Pi
  RTT. These tests establish connectivity only; they do not characterize RTP
  jitter under load.
- Confirmed that no IDCS perception/control processes were running during the
  inventory, so live pipeline latency and utilization could not yet be sampled.

Jetson evidence:

- The deployed platform is Ubuntu 24.04.4, L4T 39.2, TensorRT 10.16.2, and
  DeepStream 9.1. This supersedes the repository documentation that names
  JetPack 6.2.1/L4T 36.4.4.
- The Jetson is in `MAXN_SUPER` power mode. At idle it used about 4.0 GiB of
  7.4 GiB RAM, had about 3.3 GiB available, used some swap, and reported zero
  GPU activity during the sample.
- Core GStreamer/DeepStream elements (`nvarguscamerasrc`, `nvv4l2decoder`,
  `nvvidconv`, `nvinfer`, `nvtracker`, `nvstreammux`, `nvdsosd`, and
  `nvv4l2h264enc`) are discoverable.
- The full `deepstream-app` executable does not start because
  `libgstrtspserver-1.0.so.0` is missing. Several optional plugins also report
  missing Triton, Rivermax, and OpenTelemetry libraries. The minimal pipeline
  should avoid optional components, but the package installation needs a
  dependency audit.
- A bounded `trtexec` load test proved that the existing
  `small_1280.engine` cannot be deserialized by TensorRT 10.16.2. All TensorRT
  plan files must be treated as platform-version-specific and rebuilt from ONNX
  on this Jetson before either the legacy or DeepStream inference path can run.
- A one-frame `nvarguscamerasrc` test reported `No cameras available`. The
  `nvargus-daemon` journal contains camera-provider failures, including an
  inability to open the bandwidth ioctl device. Camera hardware/device-tree and
  the L4T 39.2 upgrade must be validated before camera-based benchmarking.
- The CH340/CH341 RS485 adapter is present as `/dev/ttyCH341USB0` and the `idcs`
  account belongs to `dialout`.
- PC and Jetson are NTP synchronized, but the application primarily exchanges
  `time.monotonic()`-derived timestamps. Monotonic epochs are not comparable
  across machines. The current timestamp model therefore cannot directly
  measure PC-capture-to-Jetson latency and needs an explicit clock-domain design.

Raspberry Pi evidence:

- The device is a Raspberry Pi 4 Model B running Debian 13 and Python 3.13.
- No project virtual environment with the required OpenCV/ZMQ dependencies was
  found in the checked paths, and no IDCS services were running.
- No physical camera is detected, which is acceptable only if the Pi remains a
  manual-control and return-display node.
- Hardware video decode and KMS/Wayland sinks are available.
- `vcgencmd get_throttled` returned `0x50000`: no current low-bit throttle flag
  was set, but historical undervoltage/throttling flags are latched. Power
  integrity should be corrected or cleared/retested before performance trials.
- The Pi reports NTP as unsynchronized. This reinforces the need to avoid
  subtracting timestamps from different monotonic or unsynchronized wall-clock
  domains.

Immediate plan adjustment:

1. Restore a runnable hardware baseline before measuring or refactoring:
   reconcile Jetson configuration, repair camera availability, rebuild TensorRT
   engines for TensorRT 10.16.2, complete the minimal DeepStream dependencies,
   and create/verify the Pi runtime environment.
2. Define timestamp semantics in the schemas: clock domain, originating host,
   capture timestamp, and per-host monotonic stage durations. Use synchronized
   wall/TAI/PTP time only for cross-host latency, or carry an explicitly measured
   clock-offset estimate.
3. Add passive stage instrumentation before changing jitter-buffer or inference
   behavior, then collect an idle and loaded baseline.
4. Begin the DeepStream proof of concept only after a camera or deterministic
   recorded source and a native TensorRT 10.16 engine are known-good.

Risks and blockers:

- No meaningful inference benchmark is currently possible: the camera is
  unavailable and the serialized engines are incompatible with the installed
  TensorRT runtime.
- Installing dependencies, rebuilding engines, changing camera configuration,
  or starting hardware control processes would mutate device state and was not
  performed during this information-gathering session.

### 2026-08-16 — Provisional training and streaming resolution

Progress:

- Set a provisional data-collection and transport target of **1280x720 (16:9)
  at 60 FPS** so model training and dataset preparation can begin without
  waiting for the DeepStream implementation.

Decision rationale:

- 720p halves the pixels per frame versus the current 1080p stream, while 60 FPS
  halves nominal frame spacing from 33.3 ms to 16.7 ms.
- It preserves the native 16:9 geometry used by the UI and avoids the waste of
  training/streaming square images only to letterbox them for a detector.
- It is a practical transport resolution for an 8 GB Orin NX. The detector
  benchmark should begin at a 960-square TensorRT input (letterboxed from
  1280x720), with 640 and 1280-square variants retained as comparison points.

Training guidance:

- Keep original 1280x720 frames and labels as the dataset source of truth.
  Augmentation/export may letterbox to the deployment tensor shape; do not bake
  the letterbox padding into stored annotations.
- Include a deliberate range/pixel-size split in validation. For small drones,
  record the bounding-box width/height in source pixels and report recall for
  distant/small objects separately.
- Do not discard existing higher-resolution captures; they remain useful for
  crop-based training, super-resolution research, and a later accuracy ceiling
  comparison.

Required hardware validation before this becomes a committed runtime setting:

1. Restore camera availability on the Jetson and enumerate supported sensor
   modes.
2. Confirm sustained 1280x720 at 60 FPS with the required exposure, gain, and
   motion blur limits.
3. Measure H.264 transport loss/jitter, DeepStream p50/p95/p99 frame age, GPU
   load, and thermal behavior.
4. Compare detector recall, localization/bearing error, ID continuity, and
   closed-loop pointing error against 1080p/30 at representative target ranges.
5. Keep 1280x720/60 only if its small-target recall and pointing quality meet the
   agreed acceptance threshold; otherwise test 1440x810/45 or 1080p/45 before
   increasing model size.

### 2026-08-16 — Camera investigation status

Progress:

- Inspected the Jetson camera software and performed a bounded one-frame
  `nvarguscamerasrc` acquisition test. The plugin is installed and
  `nvargus-daemon` is running, but acquisition returns `No cameras available`.
- The Argus service log shows camera-provider initialization failures after the
  L4T 39.2 platform upgrade, including a bandwidth-ioctl failure.
- The Raspberry Pi reports no attached camera. It currently appears suitable for
  control/return-video duties rather than as the image source.

Conclusion:

- The camera has been investigated for software availability and basic
  acquisition, but its sensor model, supported modes, actual frame rate, image
  quality, and 1280x720/60 capability cannot be verified until the Jetson camera
  hardware/Argus issue is restored. The 1280x720/60 selection remains a
  training-facing provisional target, not a confirmed sensor mode.

### 2026-08-16 — Camera re-check after reported attachment

Progress:

- Re-ran Argus enumeration and bounded acquisition attempts after the camera was
  reported attached. `nvargus_nvraw --lps` cannot enumerate a camera; both a
  120-frame 1280x720/60 pipeline and a 60-frame 1920x1080/30 pipeline exit
  immediately with `No cameras available`.
- Confirmed that no competing camera client was running.
- Confirmed that the Tegra capture, VI, and NVCSI kernel modules are loaded, but
  did not find a registered camera-sensor node in the active device-tree probe.

Conclusion and next prerequisite:

- The attached camera is still not electrically/driver-visible to the Jetson.
  This prevents sensor-mode enumeration and all resolution/FPS testing.
- Before software work proceeds, identify the exact camera module/sensor and
  carrier-board CSI connector used. Then, with the Jetson powered off, verify
  cable orientation, full connector latch engagement, correct CSI port, and
  compatibility with the L4T 39.2 camera driver/device-tree configuration. A
  non-supported sensor requires its matching driver and device-tree overlay;
  changing GStreamer resolutions cannot make an unregistered sensor appear.

### 2026-08-16 — Camera recovery and sensor-mode validation

Progress:

- Investigated the new JetPack boot configuration. Jetson-IO had correctly
  created the `JetsonIO` boot entry with the `CSI Camera IMX219 Dual` overlay.
- The subsequent boot log shows the IMX219 driver loading. One expected sensor
  address reports I2C `-121` because the dual overlay expects a second camera;
  the attached camera on the other connector binds successfully. This is normal
  for a single camera under the dual overlay.
- Retested after the post-configuration reboot. Argus now enumerates the camera
  as `jakku_front_RBP194` (IMX219), `/dev/video0` exists, and capture completed
  successfully at both 1280x720/60 and 1920x1080/30.

Validated IMX219 modes:

| Mode | Maximum frame rate |
| --- | ---: |
| 3280x2464 | 21 FPS |
| 3280x1848 | 28 FPS |
| 1920x1080 | 30 FPS |
| 1640x1232 | 30 FPS |
| 1280x720 | 60 FPS |

Decision:

- **1280x720 at 60 FPS is now confirmed as the new camera and training stream
  resolution.** Store training captures at this native sensor mode. Initial
  deployment benchmarking will use 960-square letterboxed inference while
  retaining 640 and 1280 variants for comparison.
- The dual overlay need not be changed to proceed with one camera. A later
  cleanup can select the matching single-camera overlay for the connected port,
  which removes the expected missing-second-sensor boot warning but is not a
  runtime blocker.

### 2026-08-16 — Existing training-data audit

Progress:

- Audited the training directory one level above the repository:
  `/home/idcs/Desktop/project/train/dataset2`.
- Found 51,857 image/label pairs occupying 3.6 GiB, split into 42,141 training,
  6,828 validation, and 2,888 test images. Every image in each split has a
  same-stem YOLO label file.
- Identified the source as Roboflow's 2023 general People Detection dataset,
  originally containing 17,401 images and then augmented. The included `op.py`
  explicitly rewrites every label class to `1`.
- Confirmed sampled annotations use class `1` (`person`) and the source README
  describes a people-only corpus. It contains no evidence of drone annotations.
- Confirmed heterogeneous, augmented geometry rather than a native IMX219
  collection: samples include 572x572, 596x596, 640x640, 500x375, 375x500,
  and a small number of larger 16:9 frames. The README documents random crops,
  flips, brightness/exposure changes, blur, and salt-and-pepper noise.
- Found that `data.yaml` declares `../train/images`, `../valid/images`, and
  `../test/images`. Resolved relative to the YAML file, those paths do not
  exist. It must be corrected before a standard Ultralytics run can find this
  dataset.

Decision:

- Do **not** use `dataset2` to train the primary drone detector for the new
  1280x720/60 IMX219 pipeline. It can be retained as an auxiliary person-only
  dataset after repairing its YAML paths and explicitly preserving class mapping
  `1 = person`.
- Begin a new versioned native-camera dataset with unmodified 1280x720 IMX219
  images. Use it as the source of truth; apply deterministic train-time
  letterboxing and augmentation rather than saving only pre-augmented crops.
- For every native capture session, record scene, range, target pixel width and
  height, lighting, motion/blur condition, and camera controls. Split train,
  validation, and test by capture session/scene rather than by neighboring
  frames so temporal duplicates cannot leak across splits.

Next data work (not yet performed):

1. Define the drone/person class taxonomy and annotation policy.
2. Capture and label a small native IMX219 pilot set at 1280x720/60.
3. Add a dataset validation script that checks YAML path resolution, paired
   images/labels, class balance, box-size distribution, and scene-level split
   leakage before every training run.

### 2026-08-16 — External-data decision for rapid model training

Progress:

- Researched publicly available target-drone datasets appropriate to a fixed,
  ground-facing IMX219 camera.
- Confirmed that VisDrone is largely collected *from a UAV platform* and is not
  a primary match for detecting another small UAV from the ground. It may offer
  generic small-object training value but should not determine the model's
  target-drone performance.

Decision:

- Search for the original, pre-merge drone annotations first. If the images in
  `dataset2` were merged from a drone corpus, the included class-rewrite script
  has made the current labels unusable for separating drones from people.
- If that original labeled source cannot be recovered, download new drone data;
  do not train `dataset2` as if it were a valid drone/person two-class corpus.
- Prioritize data that shows UAVs as targets from fixed ground, handheld, or
  surveillance cameras. It must include small targets, sky/ground backgrounds,
  motion blur, and birds or other hard negatives.

Recommended external starting set:

1. **Anti-UAV**: large annotated RGB/IR target-UAV tracking sequences with
   challenging backgrounds and tiny targets. Convert RGB sequences to detection
   frames while preserving video-level train/validation/test grouping.
   Official repository: https://github.com/ZhaoJ9014/Anti-UAV
2. **MAV-VID**: single-UAV videos from other UAVs, ground surveillance cameras,
   and handheld devices; useful for viewpoint diversity. Access/conversion is
   documented by the UAV Detection and Tracking Benchmark:
   https://github.com/KostadinovShalon/UAVDetectionTrackingBenchmark
3. **Drone-vs-Bird**: especially valuable for learning the hard false-positive
   boundary. It requires acceptance of its data-use agreement; do not assume its
   license permits all deployment uses.
4. **DroneSwarms**: request-gated anti-UAV data with many very small drone
   instances; use it only after reviewing its access and usage terms:
   https://hiyuur.github.io/

Rapid training rule:

- Start a drone-only baseline if drone labels arrive before valid person data.
  A correct one-class drone model is preferable to a two-class model trained on
  mislabeled objects. Add `person` only after its labels and class mapping are
  independently validated.
- When merging valid sources, map classes explicitly (`drone = 0`,
  `person = 1`), retain source/sequence metadata, and deduplicate or split by
  sequence before augmentation. Never apply a global class-ID rewrite.

### 2026-08-16 — Dataset conversion contract

Progress:

- Defined the required conversion boundary for downloaded external datasets.

Decision:

- Convert only when the downloaded source is not already valid YOLO detection
  format. Many anti-UAV datasets use video/frame metadata or JSON annotations;
  some MAV-VID exports may already have YOLO labels. Inspect the source first,
  then use a source-specific, versioned converter rather than editing labels in
  place.
- The final training layout must contain `train`, `valid`, and `test` image and
  label directories, with one label file per image. Each non-empty label row is
  `class_id x_center y_center width height`, where coordinates are normalized to
  `[0, 1]` and the class mapping is explicit (`drone = 0`, `person = 1`).
- Frame-derived datasets must be split by original video/sequence before frame
  extraction or augmentation, preventing adjacent frames from leaking into
  validation/test. Run the planned validator after conversion and before any
  training run.

### 2026-08-16 — Person-dataset selection

Progress:

- Selected CrowdHuman as the recommended primary external person dataset for a
  research/prototype training run: https://www.crowdhuman.org/download.html
- It provides 15,000 training and 4,370 validation images with approximately
  470,000 human instances across train/validation. Its annotations include
  visible, full-body, and head boxes plus ignore/occlusion metadata.

Decision:

- Convert CrowdHuman's line-delimited JSON (`.odgt`) to YOLO detection labels,
  using visible-body boxes (`vbox`) for the initial detector and ignoring boxes
  marked `ignore` or tagged `mask`. Map every retained `person` annotation to
  class `1` when merged with a drone corpus (`drone = 0`, `person = 1`).
- Do not use CrowdHuman without a licensing decision: its terms restrict use to
  non-commercial research and education and prohibit redistribution of image
  data. For a commercial deployment path, select a separately reviewed source
  with appropriate image and annotation rights; COCO is broad and useful but
  much larger (118k training images) and needs filtering/conversion to a
  person-only subset.

### 2026-08-16 — CrowdHuman download fallback

Progress:

- User reported that CrowdHuman's Google Drive mirrors are unavailable. It is
  therefore removed as the immediate acquisition path.
- Identified the maintained official Open Images V7 distribution as an optional
  supplement. Its downloader supports selecting image IDs/classes instead of
  requiring the entire 1.9M-image detection corpus:
  https://storage.googleapis.com/openimages/web/download_v7.html

Decision:

- Use the existing `dataset2` as the immediate **person-only** component. It is
  already local and its labels have deliberately been mapped to class `1`.
  Repair its YAML paths when creating the merged training manifest, but do not
  mistake it for a drone/person dataset.
- If more person diversity is needed, selectively download Open Images V7
  `Person` bounding-box images and annotations through the official downloader
  or a class-filtering client. Retain the source license metadata and convert
  only the selected records to YOLO class `1`.
- Avoid a full COCO download for the first rapid iteration: the official COCO
  2017 training archive alone is roughly 19 GB and requires class filtering.
  It remains a later fallback when broader context classes are required.

### 2026-08-16 — Correction: old mixed images versus old labels

Progress:

- User clarified that the old image collection visually contains both drones and
  people. This changes the handling of `dataset2`.

Correction and decision:

- Because every existing annotation was rewritten to class `1`, `dataset2` is
  unsafe even as a person-only source unless image provenance proves that every
  retained image came from a people-only source. Any drone image labeled as a
  person would directly corrupt two-class training.
- Recover original pre-rewrite labels if possible. Otherwise, rebuild from
  independently labeled drone and person sources, then merge them with the
  explicit mapping `drone = 0`, `person = 1`.

Open Images guidance:

- Open Images V7 is the practical maintained person-source alternative. It has
  1.74M training images with detection annotations overall, and its related V6
  statistics identify 95,335 images with dense human-body-class annotation.
  The official site does not publish one stable person-only V7 image count, but
  its selective downloader can fetch a bounded `Person` subset instead of the
  full corpus: https://storage.googleapis.com/openimages/web/download_v7.html
- For the first model, target **5,000--10,000 verified person images** rather
  than maximum scale. This is ample as the secondary class beside a smaller,
  domain-matched drone corpus and is much faster to convert, validate, and train.
- Prefer Open Images V7 over unverified community mirrors. It has maintained
  download tooling and per-image license metadata. Treat COCO and WiderPerson as
  later alternatives rather than blocking the first training run.

### 2026-08-16 — Anti-UAV-RGBT acquisition audit

Progress:

- Inspected the newly downloaded `../train/Anti-UAV-RGBT` corpus (4.3 GB). It
  is a video tracking dataset, not an image/YOLO dataset: each sequence contains
  `visible.mp4`, `infrared.mp4`, and a same-length JSON annotation for each
  modality.
- The visible/RGB annotations have the expected unambiguous schema:
  `exist[i]` identifies whether the UAV is visible at frame `i`, and
  `gt_rect[i]` is `[left, top, width, height]`. A sampled sequence is 1,000
  frames at 1,920 x 1,080 and 20 FPS.
- The local download contains 136 physical training sequences (126,810 frames;
  122,835 frames with a target present). Its supplied split manifests declare
  160 training and 67 validation sequences. Twenty-four declared training
  sequences and **all 67 validation sequences are absent locally**. The 91 test
  sequences are present but will remain untouched as a held-out source split.
- Among present-target RGB annotations, 82 rectangles fall partly outside the
  recorded frame. A converter must clip such boxes to image bounds and reject
  boxes that become empty; absent-target frames must receive an empty YOLO label
  file only when deliberately selected as negative samples.

Decision and next implementation:

- Do not run the supplied `framecut.py`: it extracts every frame, creates highly
  correlated samples, and does not create labels. Keep RGB only for the first
  camera model; IR data is a later separate modality experiment.
- Build a source-specific converter that uses only the manifest-listed sequences
  actually present, splits **by sequence** (never by frame), samples positive
  frames at a configurable interval, adds a bounded number of true-negative
  frames, clips boxes, and writes YOLO labels with `drone = 0`.
- The 136 currently present train sequences can support a temporary training
  split, but a trustworthy official validation set requires retrieving the
  missing 67 validation sequences (and preferably the remaining 24 training
  sequences) before reporting model quality. Person data remains a separate,
  correctly labelled class-1 source for the final merged corpus.

### 2026-08-16 — Anti-UAV-RGBT converter implementation

Progress:

- Added `tools/convert_antiuav_rgbt_to_yolo.py`. It reads the visible/RGB video
  and its JSON directly, keeps sequences in one split, samples at a configurable
  cadence, clips valid positive boxes, writes empty labels for intentionally
  sampled target-absent frames, and emits `dataset.yaml` plus a machine-readable
  conversion report.
- Corrected for the corpus's legitimate absent-target representation:
  `exist = 0` may pair with either `gt_rect = []` or a four-value placeholder.
  A non-four-value rectangle is rejected only when the target is marked present.
- The converter refuses to silently fabricate a validation split. In the current
  incomplete download it requires an explicit `--temporary-val-fraction`, uses a
  deterministic **sequence-level** holdout, and marks that condition in the
  report. It never trains on the provided test directory.
- Full dry-run validation passed. With a 20-frame stride (1 FPS for this 20 FPS
  source), it plans 5,299 drone positives plus 54 negatives for training and
  864 positives plus 17 negatives for the temporary validation holdout.
- A real two-sequence smoke conversion passed, producing matching image/label
  pairs, valid normalized YOLO labels, and an empty label file for a sampled
  no-UAV frame. Python byte-compilation also passed.

Next execution plan:

```bash
python tools/convert_antiuav_rgbt_to_yolo.py \
  --source-root ../train/Anti-UAV-RGBT \
  --output-root ../train/yolo-antiuav-rgb \
  --temporary-val-fraction 0.15 \
  --frame-stride 20 --negative-stride 60
```

This produces an interim **drone-only** dataset. Do not merge the old relabeled
`dataset2`; merge only a separately verified person source as class `1`. Once
the official validation sequences arrive, rerun conversion without the
temporary-holdout option and use the official validation split for training
decisions.

### 2026-08-16 — Open Images person-data acquisition route

Progress:

- Rechecked the current official Open Images V7 download route. Its browser
  page is an index of raw archives rather than a class-filtering UI; manual
  navigation is needlessly error-prone for a `Person` subset.
- Selected the supported FiftyOne dataset-zoo path instead. It can request only
  `detections` for class `Person`, cap the sample count, retain source labels,
  and export the result directly in YOLO layout. Open Images documents this
  partial-download workflow, and FiftyOne documents YOLO export.

Plan:

- Acquire a deterministic 5,000-image training subset and 1,000-image
  validation subset with `classes=["Person"]`, `only_matching=True`,
  `shuffle=True`, and a fixed seed. Do not use Open Images test images for
  training.
- The temporary export is a one-class YOLO dataset where Person is class `0`.
  Remap it to `person = 1` only during the controlled final merge with Anti-UAV
  (`drone = 0`), rather than modifying downloaded labels in place.

### 2026-08-16 — Two-class dataset and training plan

Plan:

1. Finish and audit both source exports independently. Anti-UAV contributes
   RGB drone images with `drone = 0`; Open Images contributes Person images but
   temporarily encodes them as class `0`. Count images and instances, check
   image/label pairing and normalized coordinates, and visually spot-check each
   source before any merge.
2. Create a versioned final corpus, proposed as
   `../train/yolo-drone-person-v1`, with the canonical mapping
   `0 = drone`, `1 = person`. Copy or hard-link source images using prefixed
   filenames; rewrite only Open Images labels from `0` to `1`; leave source
   directories and their original labels unchanged.
3. Preserve splits at the **source-sequence/source-image** level. Final train
   is Anti-UAV train plus Open Images train; final validation is Anti-UAV's
   temporary sequence holdout plus Open Images validation. Do not use either
   source test split for training. Replace the temporary Anti-UAV validation
   component with its official validation sequences when they become available.
4. Run a post-merge validator: class IDs must be only `0` or `1`, every image
   must have the correct label companion, boxes must be non-empty/in-bounds, and
   filenames must be unique. Produce per-source/per-class counts and a sampled
   contact sheet, not just one combined total.
5. Train an initial two-class model, evaluate drone and person AP separately,
   then export ONNX/TensorRT and benchmark on the confirmed 1280 x 720 @ 60 FPS
   camera stream. Select inference size only from measured latency and small
   drone recall; it is not necessary to permanently resize the raw dataset.

Decision:

- Do not add the old `dataset2` to this merge because its labels no longer
  faithfully distinguish people from drones. The anticipated ~5.3k sampled
  Anti-UAV drone images and 5k Open Images Person images make a sensible first
  balanced image-level training baseline; final balance will be based on the
  measured instance counts, not assumed from image counts.

### 2026-08-16 — Open Images transfer status

Progress:

- Confirmed the corrected FiftyOne export remains active as background process
  PID 341184, owned by its launched shell PID 341179.
- It is still downloading the required Open Images training index; 3.0 GB has
  been cached so far, and no final YOLO files are expected until that index and
  the selected Person images finish downloading.

### 2026-08-16 — Codex configuration check

Progress:

- Inspected the local Codex CLI configuration (v0.147.0). It already trusts the
  project parent directory, enables network access for the development
  permission profile, and uses request-based approvals.

Decision:

- No `config.toml` change is needed for the active dataset download or the
  planned merge/training work. The running FiftyOne process is an ordinary
  background OS process; its lifecycle and download behaviour are not improved
  by changing Codex model, approval, or sandbox settings.
- Keep request-based approval rather than globally enabling unrestricted access.

### 2026-08-16 — Open Images transfer progress update

Progress:

- The FiftyOne Python process remains active after 15 minutes.
- Its required train-index cache is now 4.2 GB. The selected Person images and
  final YOLO export have not started yet, so the export directory is correctly
  still empty.

### 2026-08-16 — Long-running task monitoring design

Plan:

- A background shell monitor can safely observe a process, write a timestamped
  status/completion/failure marker, and optionally emit a local desktop
  notification. That makes process state durable and inspectable without
  repeatedly polling manually.
- A shell cannot by itself wake an inactive Codex conversation. For automatic
  post-completion work, use an explicitly requested durable Codex goal together
  with the monitor's marker. The continuation first verifies the result, then
  performs only the previously authorized next step (for this run: audit the
  Person export and prepare the controlled merge).
- Do not change `.codex/config.toml` for this. Use a per-task monitor and
  marker under the project/training workspace so it is visible, removable, and
  does not create an unbounded system service.

### 2026-08-16 — Open Images Person export completed and audited

Progress:

- The background FiftyOne process has finished. Its export at
  `../train/openimages-person-yolo` contains the requested 5,000 training and
  1,000 validation images, each with a matching YOLO label file.
- Structural validation passed: train has 21,309 Person instances and validation
  has 2,470; all 23,779 label rows use the expected temporary class ID `0`, have
  five numeric YOLO fields, and lie within normalized image bounds. There are no
  orphan labels, unpaired images, or invalid rows.

Next implementation gate:

- The Person source is ready for the controlled two-class merge. Before writing
  the final corpus, run the Anti-UAV converter in full, then combine the two
  verified sources with the planned `drone = 0`, `person = 1` mapping and
  preserve their train/validation partitions.

### 2026-08-16 — Two-class merge implementation started

Progress:

- Started the full Anti-UAV visible/RGB conversion with the planned temporary
  sequence-level validation holdout. It is actively extracting the verified
  1-FPS samples into `../train/yolo-antiuav-rgb`.
- Added `tools/merge_yolo_drone_person.py`. It verifies source image/label
  pairs, validates all YOLO rows, remaps the Open Images source class `0` to
  canonical `person = 1`, retains Anti-UAV as `drone = 0`, namespaces filenames,
  and hard-links images when possible to avoid a second large image copy.
- The merger's syntax check and a limited dry run passed. Full merging correctly
  remains gated on completion of Anti-UAV's validation output.

Next implementation step:

- When the converter finishes, audit its complete report and run the merger to
  create `../train/yolo-drone-person-v1`; then run the final two-class dataset
  validator before beginning training.

### 2026-08-16 — Two-class corpus completed and validated

Progress:

- Completed Anti-UAV conversion at `../train/yolo-antiuav-rgb`: 5,350 train
  images (5,296 drone instances, including 54 intentional negatives) and 881
  validation images (864 drone instances, including 17 negatives). Three
  sampled invalid target boxes were rejected safely. All remaining labels are
  paired, class-0-only, and in bounds.
- Ran the controlled merger to `../train/yolo-drone-person-v1`. All 12,231
  images are hard-linked rather than duplicated; labels are new files with the
  canonical class map `0 = drone`, `1 = person`.
- Final validation passed with no invalid rows, orphan labels, pairing failures,
  or duplicate stems across splits:
  - train: 10,350 images; 5,296 drone and 21,309 person instances
  - validation: 1,881 images; 864 drone and 2,470 person instances
- Visual spot checks confirmed a correctly framed visible-light UAV example and
  a valid Person example. The Anti-UAV source includes its camera overlay; this
  is acceptable for the first baseline but remains a deployment-domain gap to
  address with captured local footage later.

Training readiness:

- `../train/yolo-drone-person-v1/dataset.yaml` is ready for a two-class YOLO
  baseline. Image counts are near-balanced, but person instances outnumber
  drone instances about 4:1; report per-class precision/recall and drone AP,
  rather than relying on combined mAP alone.
- The Anti-UAV validation component is a temporary sequence-level holdout until
  the missing official validation sequences are obtained. Keep this limitation
  in every experimental result.

### 2026-08-16 — Initial training configuration recommendation

Environment:

- The available training GPU is an NVIDIA RTX 2070 with 8 GB VRAM. The deployed
  camera stream is confirmed at 1280 x 720 @ 60 FPS, while the current runtime
  configuration still has an unnecessarily expensive 1920-pixel search engine.

Recommended first baseline:

- Start from the standard COCO-pretrained YOLOv8-small checkpoint, not the
  repository's existing engines/checkpoints whose label provenance has not yet
  been audited. Train a two-class detector with the completed
  `../train/yolo-drone-person-v1/dataset.yaml`.
- Use `imgsz=960`, `batch=4`, `epochs=120`, `patience=25`, `device=0`,
  `workers=4`, AMP enabled, disk cache, deterministic seed, AdamW
  (`lr0=0.001`, `lrf=0.01`, `weight_decay=0.0005`), and three warm-up epochs.
  This is the practical RTX-2070 starting point for small UAVs. Do not begin at
  1280 or 1920; run that comparison only if drone recall at 960 is insufficient.
- Use conservative camera-realistic augmentation: horizontal flip 0.5, vertical
  flip 0, rotation ±5 degrees, translate 0.1, scale 0.5, HSV h/s/v
  0.01/0.5/0.3, mosaic 0.5 with the final 15 epochs mosaic-free, and mixup 0.
  Avoid arbitrary upside-down imagery or aggressive perspective transforms for
  this fixed/gimballed camera baseline.

Evaluation and deployment gate:

- Report drone precision, recall, AP50, and AP50-95 separately from Person;
  persons outnumber drones by instances about 4:1 even though image counts are
  near-balanced. Do not compensate by duplicating correlated Anti-UAV frames;
  add more distinct UAV sequences if drone recall is inadequate.
- Export the winning 960-pixel model to ONNX/TensorRT, then measure DeepStream
  throughput and end-to-end latency on 1280 x 720 input before changing the
  production inference size. Keep 1280 as a conditional accuracy experiment,
  not the default latency target.

### 2026-08-16 — Jetson FP16 YOLO26 capability verification

Device-specific environment and paths:

- Target device: Jetson Orin 8 GB at `192.168.0.5`, running in
  `MAXN_SUPER` power mode with TensorRT 10.16.2, CUDA device compute capability
  8.7, and 7,546 MiB reported usable GPU memory.
- Jetson Python environment: `/home/idcs/Desktop/project` (activate with
  `source /home/idcs/Desktop/project/bin/activate`). The deployed repository
  checkout is `/home/idcs/Desktop/project/IDCS`.
- Test assets and generated native engines are under
  `/home/idcs/Desktop/project/IDCS/assets/models/yolo/`:
  `yolo26{n,s,m}.pt`, `yolo26{n,s,m}.onnx`, and
  `yolo26{n,s,m}.engine`.

Verification state:

- Exported YOLO26 N, S, and M checkpoints to fixed-shape
  `1 x 3 x 960 x 960` ONNX. TensorRT engines are being built natively on the
  Orin using FP16 only (`--fp16`); no PC-built engine is used or considered
  deployable on the Jetson.
- All native FP16 engines built and passed TensorRT's timed inference run
  (`500 ms` warm-up, `10 s` duration, CUDA Graphs):
  - N: 7.9 MB engine; 135.60 qps; 8.16 ms mean host latency; 7.37 ms mean GPU
    compute time; 8.93 ms p95 host latency.
  - S: 22 MB engine; 65.41 qps; 16.09 ms mean host latency; 15.25 ms mean GPU
    compute time; 20.03 ms p95 host latency.
  - M: 43 MB engine; 38.13 qps; 26.93 ms mean host latency; 26.16 ms mean GPU
    compute time; 28.12 ms p95 host latency.
- The engines were serialized successfully under TensorRT 10.16.2 and are
  locally deserializable on the target. Engine generation took about 354 s (N),
  443 s (S), and 499 s (M). M's builder skipped some high-workspace tactics
  because only about 200--250 MB of temporary device memory was available, but
  still completed and passed inference.
- During the initial N build, the device was stable at approximately 20.5 W
  input and 64 C. Memory headroom was limited (roughly 1.5 GB free), therefore
  M is acceptable only if both engine construction and timed inference succeed
  under the normal runtime memory footprint.

Dataset storage audit:

- `../train/yolo-drone-person-v1` contains 12,231 JPEG images (about 2.42 GiB)
  and matching labels, but also 12,231 per-image `.npy` decoded-image disk-cache
  files totaling about 48.49 GiB. These caches explain the approximately 52 GB
  directory size; they are training-throughput optimizations only and do not
  improve accuracy or inference performance.
- The JPEGs are hard-linked to their source datasets (link count 2), not copied.
  The `.npy` files and `labels/*.cache` can be regenerated and are the only
  disposable portion of the merged dataset; retain images, labels, and
  `dataset.yaml`.

### 2026-08-16 — DeepStream 60-FPS foundation

Progress:

- Adopted 60 FPS as the runtime target. The first DeepStream performance path
  uses YOLO26n at 960 because its 135.6-FPS TensorRT-only result leaves room for
  decode, tracking, metadata, overlay, and return encode. YOLO26s at 65.4 FPS
  has insufficient full-pipeline headroom at 960; YOLO26m is a 30-FPS candidate.
- Added `jetson/deepstream/nvdsinfer_yolo26_parser.cpp`, a DeepStream custom
  bbox parser for the YOLO26 NMS output tensor `output0` shaped `1x300x6`
  (`x1, y1, x2, y2, confidence, class`). It compiled successfully against the
  Jetson's DeepStream 9.1 and CUDA 13.2 headers.
- Added the isolated FP16 `nvinfer` profile at
  `configs/deepstream/nvinfer_yolo26n_960.txt`, its generic COCO labels, a
  Jetson preflight command, and `scripts/run_deepstream_file_smoke.sh`.
- Jetson preflight passed: the parser library and engine exist; `nvinfer`,
  `nvtracker`, `nvstreammux`, `nvv4l2decoder`, and `nvdsosd` load; and the
  target-native `yolo26n.engine` deserializes under TensorRT 10.16.2.

Decisions:

- Begin with file/replay source, NVMM hardware decode, `nvinfer`, and no
  tracker; use the supplied NvSORT profile as the first tracker comparison.
  Do not enable NvDCF or ReID until their incremental FPS, latency, memory,
  ID-switch, and reacquisition impact is measured.
- The generic YOLO26 COCO engine validates DeepStream throughput and parser
  integration only. It must never publish control-driving drone/person classes.
  Preserve the current server and ZMQ/control contracts until a trained
  two-class engine and an `NvDsObjectMeta` to `DetectionMsg` adapter are ready.

### 2026-08-16 — DeepStream Python metadata binding

Progress:

- Built NVIDIA's official PyDS 1.2.3 binding from source for the Jetson's
  Python 3.12 environment and installed it only in
  `/home/idcs/Desktop/project` (the project venv). Import verification passed
  for `gst_buffer_get_nvds_batch_meta`, `NvDsFrameMeta`, and `NvDsObjectMeta`.
- Added `jetson/deepstream/verify_pipeline.py`, an isolated replay verifier
  that attaches a pad probe after `nvinfer` or NvSORT, counts DeepStream frame
  and object metadata, records tracker IDs, and writes a JSON report. It does
  not publish ZMQ or control messages.
- Staged the existing 4K H.264 60-FPS replay (`assets/videos/two.mp4`) on the
  Jetson. Hardware decode, `nvstreammux`, raw-tensor `nvinfer`, and the native
  engine all reached PLAYING. The parser-enabled metadata replay remains the
  acceptance run; do not claim 60-FPS end-to-end performance until its report
  is complete.

Interim blocker (resolved in the following session):

- Ran the bounded parser-enabled, paced replay verification. `nvinfer`
  successfully deserializes and initializes `yolo26n.engine`, but no frame
  metadata reaches the post-inference pad probe before the 90 s timeout, so no
  JSON report is produced. This is a DeepStream nvinfer/parser integration
  failure, not a successful 60-FPS result. Decoder-only and
  decoder-plus-`nvstreammux` pipelines reach PLAYING with the same source;
  continue by inspecting the fixed-output custom parser contract and
  nvinfer's first-buffer behavior before running NvSORT or ReID comparisons.

### 2026-08-16 — Detector-only DeepStream metadata and 60-FPS gate passed

Verification method:

- Checked the implementation against NVIDIA's DeepStream custom-model and
  `nvinfer` API documentation. The detector configuration uses the documented
  `parse-bbox-func-name` entry point and an absolute `custom-lib-path`; the
  exported C++ function matches `NvDsInferParseCustomFunc`.
- Added one-shot diagnostics to the custom parser. A native GStreamer run
  proved that DeepStream passes one `output0` layer with 1,800 elements and
  network size 960 x 960, the parser returns successfully, and object metadata
  is attached before the pipeline reaches PLAYING.
- Found the actual replay-harness fault: a downstream-leaky queue before the
  hardware H.264 decoder discarded compressed access units. Dropping reference
  frames can prevent decoded output even though decoder and `nvinfer` initialize
  normally. File-verification queues now block instead of dropping; the future
  live path will apply latest-only behavior only at safe decoded-frame or
  metadata boundaries.
- Ran `jetson.deepstream.verify_pipeline` from the Jetson project venv against
  the complete 4K H.264 replay. The pad probe consumed both `NvDsFrameMeta` and
  `NvDsObjectMeta`; this is a metadata-path test, not merely a TensorRT timing
  or GStreamer state check.

Results:

| Run | Frames | Objects | Measured duration | FPS |
| --- | ---: | ---: | ---: | ---: |
| Unpaced capacity | 1,840 | 1,868 | 17.222 s including startup | 106.838 |
| PTS-paced real time | 1,840 | 1,868 | 30.606 s first-to-last frame | 60.086 steady state |
| PTS-paced including engine/pipeline startup | 1,840 | 1,868 | 31.091 s | 59.181 |

- The paced run produced detections on 1,666 frames. Its source PTS span was
  30.632 s, and it completed without dropped DeepStream frame metadata or a
  pipeline error.
- Reports are retained locally under ignored runtime artifacts as
  `artifacts/deepstream/detector-{unpaced,paced}-2026-08-16.json`; their SHA-256
  hashes are `aabc6d766f28c5eca0b050b4677f8c22eda460ba75a1d48695d98030fad0e51f`
  and `b25436944d706e0d2598e3a337a3cf21b464ff16a857992a843184b319f46719`,
  respectively.

Decision:

- The detector-only DeepStream gate is passed for YOLO26n FP16 at 960 on this
  Jetson: valid frame/object metadata is demonstrated and measured capacity has
  enough headroom to sustain the 60-FPS replay.
- These are generic COCO detections and establish execution capacity only, not
  drone/person accuracy. They remain isolated from ZMQ publication and gimbal
  control.
- NvSORT, NvDCF, and ReID were deliberately excluded from this acceptance run.
  The next implementation boundary is the `NvDsObjectMeta` to existing
  `DetectionMsg` adapter; tracker and ReID cost must then be measured as
  incremental detector-side workloads.

### 2026-08-16 — DetectionMsg shadow adapter and NvSORT comparison

Implementation:

- Added `jetson/deepstream/shadow_adapter.py`, a pure conversion layer from
  `NvDsObjectMeta` fields to the existing `DetectionMsg`/`Box` schema. It
  clips and normalizes boxes, preserves tracker IDs when present, sets no
  target-selection fields, and has no GStreamer, ZMQ, or control dependency.
- Extended `jetson.deepstream.verify_pipeline` with `--shadow-jsonl`. It
  writes one schema-valid, control-disabled DetectionMsg per replay frame and
  never opens a ZMQ socket. File `src_ts_ms` is relative source PTS; `rx_ts_ms`
  and `infer_ts_ms` use Jetson monotonic time. This mode is intentionally not a
  cross-host latency measurement.
- Added decoder-to-infer-input and infer/tracker/metadata timing. Because
  `nvstreammux` rewrites GStreamer PTS, replay telemetry correlates its single
  source, batch-one buffers by preserved FIFO order; all 1,840 buffers matched
  at every measured stage.
- Added five off-device-safe unit tests for clipping, schema serialization,
  timestamp conversion, and FIFO timing. They passed in the Jetson project
  venv.
- DeepStream 9.1 rejected obsolete `nvtracker` element properties
  `enable-batch-process` and `enable-past-frame`; removed them. `nvtracker`
  then exposed a missing `libmosquitto.so.1` dependency in
  `libnvds_nvmultiobjecttracker.so`. Installed the required Ubuntu package
  `libmosquitto1` (about 215 KiB installed). Preflight now checks low-level
  tracker-library dependencies with `ldd`.

Matched PTS-paced 4K replay results (1,840 frames, 30.6 s source span):

| Metric | Detector only | NvSORT | Difference |
| --- | ---: | ---: | ---: |
| Steady pipeline FPS | 60.085 | 60.987 | sustained 60 FPS in both runs |
| Infer/tracker/metadata stage p50 | 8.622 ms | 8.661 ms | +0.039 ms |
| Infer/tracker/metadata stage p95 | 8.737 ms | 8.763 ms | +0.026 ms |
| Mean RAM (31 one-second samples) | 2,550.7 MB | 2,690.3 MB | +139.6 MB |
| Maximum RAM | 2,566 MB | 2,693 MB | +127 MB |
| Metadata frames | 1,840 | 1,840 | no frame loss |
| Boxes | 1,868 | 1,629 | tracker policy filters tentative/shadow detections |
| Unique tracker IDs | 0 | 2 | plumbing only; no identity-quality conclusion |

Validation and decision:

- Detector and NvSORT JSONL files both parse as the existing DetectionMsg
  schema. All boxes are normalized and bounded; target and control fields are
  absent. The files contain 1,840 messages each, with 1,868 detector boxes and
  1,629 tracked boxes respectively.
- NvSORT is accepted as the first DeepStream tracker baseline on this device.
  The generic COCO replay provides no ground-truth ID-switch, reacquisition, or
  drone/person quality evidence, so NvDCF and TensorRT ReID are **deferred**.
- Evidence is retained under ignored `artifacts/deepstream/`, including JSONL,
  reports, and 31-sample tegrastats logs. Shadow JSONL SHA-256 values are
  detector `841cab5f72efac6f73f3680861fd6bfbcad97e6b42950f7945448833e0fdcb46`
  and NvSORT `05115d3ce97c3adfef44e2d543bc6cee6a510cc4f0eb6a89e345cfe80dc8b677`.

Next boundary:

- Implement live PC-header matching by `frame_id` so DeepStream can carry the
  original `src_ts_ms` and true Jetson receive time into the same adapter.
  Keep output shadow-only until a trained two-class model passes accuracy and
  safety acceptance; do not couple the generic COCO engine to control.

### 2026-08-23 — Provisional two-class checkpoint deployment compatibility

Progress:

- Received `assets/models/yolo/small_960.pt` (YOLO26s detect task, classes
  `{0: drone, 1: person}`). It is explicitly a partially trained checkpoint,
  suitable for export and pipeline compatibility testing only.
- Exported it natively on the Jetson to fixed `1 x 3 x 960 x 960` ONNX with
  the end-to-end `output0` shape `1 x 300 x 6`, then built
  `small_960.engine` with TensorRT 10.16.2 FP16. Engine generation completed
  in 430.612 s and produced a 21.176 MiB plan.
- The 10-second native TensorRT run passed: 43.975 QPS, 22.688 ms mean GPU
  compute, 23.634 ms mean host latency, and 23.758 ms p95 host latency.
- Added a separate two-class DeepStream profile
  `configs/deepstream/nvinfer_small_960_drone_person.txt` and two-class labels,
  plus a verifier `--nvinfer-config` switch. The established YOLO26n profile
  remains untouched as the 60-FPS baseline.
- Preflight passed for the new engine/profile. Its PTS-paced full replay also
  passed parser/schema integration: 1,840 metadata frames and 1,840
  schema-valid control-disabled shadow messages. It emitted 160 class-1
  (person) boxes on the available replay; that replay contains no labelled
  basis for accuracy assessment.

Performance decision:

- The provisional model achieved 38.724 steady DeepStream FPS (47.490 s for a
  30.632 s source span), with a 65.811 ms p50 and 68.711 ms p95
  infer/metadata stage. It therefore **does not satisfy the 60-FPS runtime
  gate at 960**.
- Retain it for parser, metadata, and future accuracy tests while training
  completes. Do not use it for control, ZMQ shadow publication, NvSORT
  evaluation, or production sizing. Re-evaluate after a trained checkpoint is
  available, with per-class validation and a resolution/model-size decision.
- Evidence is retained under ignored `artifacts/deepstream/` as
  `small-960-{shadow,report}-2026-08-23.*` (SHA-256 shadow:
  `af634779170297a9f46db96f87aae14a070c7102418359d5b213b9aaf1e7d765`,
  report: `cccaa65624f900f7784ad8e9e1f5ab807b383bb1c029cfd8a0d2091d56132454`).

### 2026-08-23 — Balanced two-class training subset (no training run)

- Audited `yolo-drone-person-v1`: its training split has 5,296 drone and
  21,309 person instances (4.02:1), even though source image counts are close.
  The validation split remains 864 drone and 2,470 person instances and must
  not be resampled for the primary comparison.
- Added `tools/build_balanced_yolo_subset.py` and created the deterministic,
  train-only `/home/idcs/Desktop/project/train/yolo-drone-person-balanced-v1`
  subset with seed `20260823`. It keeps all 5,296 drone instances and 54
  negative images, then selects 1,844 of 5,000 person-only images for exactly
  7,944 person instances (1.5:1).
- All 1,881 validation images are retained. Images and labels in the subset
  are hardlinks to the source; it contains neither `.npy` nor `.cache` files.
  The apparent 1.6 GiB directory size is hardlink accounting, not duplicated
  image storage. The reproducibility report is `balance_report.json` in the
  subset root.

Next model experiment:

- Start from a YOLO26n two-class checkpoint and 1280x720 source capture with
  a 640-square inference tensor. Keep 960-small as a compatibility-only
  checkpoint and defer 1080p inference: it increases cost after the measured
  960-small path already missed 60 FPS. Compare 736/768 only if per-class
  drone recall at 640 is insufficient.

### 2026-08-23 — PC training hold; Jetson-only execution

- The PC power-supply surge is **not fixed**. Do not run PC-side GPU training,
  TensorRT conversion, or inference benchmarks until the operator explicitly
  confirms that the power supply has been repaired and the PC is safe to use.
- Requested one-epoch comparison work is to run on the Jetson instead:
  YOLO26s at nominal 720 (the model stride will round this to 736) and YOLO26n
  at 1080, followed by native Jetson TensorRT FP16 engine benchmarks.

### 2026-08-23/24 — Jetson one-epoch smoke run interruption

- Copied and SHA-256 verified the cache-free balanced archive to the Jetson,
  then extracted 9,075 images and 9,075 labels under
  `/home/idcs/Desktop/project/train/yolo-drone-person-balanced-v1`.
- The first YOLO26s nominal-720 run trained at stride-aligned 736 with batch 3
  for all 2,398 iterations, but its SSH-attached validation lost the connection
  at 71%; no checkpoint was written. A detached retry was started with the
  same data/settings, followed by queued YOLO26n nominal-1080 (actual 1088)
  and detached export/FP16 TensorRT benchmark stages.
- During the retry validation, Jetson remained responsive to ICMP and accepted
  TCP/22 connections, but `sshd` stopped replying with an SSH banner. This is
  recorded as an SSH/OS stall or resource-exhaustion symptom, **not** a proven
  power fault. Results are pending a local-console recovery/reboot and artifact
  inspection; do not report either model as benchmarked.

### 2026-08-24 — One-epoch two-class TensorRT throughput smoke results

- After the Jetson recovered, added `tools/train_yolo_epoch_smoke.py` for this
  constrained test only. Ultralytics always performs final-epoch validation,
  even when `val=False`; this wrapper bypasses that unstable validation/final
  evaluation path but retains normal optimizer, EMA, and checkpoint saving.
  It is not an accuracy-evaluation training workflow.
- Both models trained for exactly one epoch on the balanced corpus (2,398
  iterations, batch 3) and saved `last.pt` checkpoints: YOLO26s nominal-720
  uses a 736-square tensor and took 13m47s; YOLO26n nominal-1080 uses a
  1088-square tensor and took 15m00s.
- Native Jetson TensorRT 10.16.2 fixed-shape FP16, CUDA-graph, 10-second
  benchmarks passed:

| Checkpoint | Tensor | Engine | Throughput | GPU mean | GPU p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO26s smoke | 736x736 | 21 MiB | 152.539 QPS | 6.550 ms | 6.564 ms |
| YOLO26n smoke | 1088x1088 | 7.2 MiB | 136.658 QPS | 7.311 ms | 7.319 ms |

- Both have native-engine headroom above 60 FPS. These results do **not**
  establish detection accuracy: checkpoint training was one epoch and final
  validation was deliberately bypassed. The benchmark log and artifacts stay
  on the Jetson under
  `/home/idcs/Desktop/project/IDCS/artifacts/training/`.

### 2026-08-24 — First trained-head DeepStream development replay

- Added fixed-shape, two-class DeepStream development profiles for the smoke
  engines: `nvinfer_yolo26s_736_drone_person_smoke.txt` and
  `nvinfer_yolo26n_1088_drone_person_smoke.txt`. Both are explicitly
  shadow-only and reference their Jetson-local generated engines.
- Preflight passed for YOLO26s/736: DeepStream elements, parser, NvSORT
  dependencies, and TensorRT engine deserialization all succeeded.
- Ran the 4K, 60-FPS PTS-paced replay (`two.mp4`) through decoder, YOLO26s/736
  nvinfer, NvSORT, stage probes, and the control-disabled shadow adapter.
  All 1,840 frames matched through decode/infer/metadata by the single-source
  FIFO correlation; 1,840 schema-valid DetectionMsg lines were written, with
  no ZMQ or control output.

| Metric | YOLO26s/736 + NvSORT |
| --- | ---: |
| Steady pipeline FPS | 61.020 |
| Whole-run pipeline FPS | 58.431 |
| Decode-to-infer-input p95 | 25.708 ms |
| Infer/metadata p95 | 9.365 ms |
| Metadata frames / messages | 1,840 / 1,840 |
| Boxes / tracker IDs | 18 / 2 |

- The steady-state 60-FPS runtime gate passes narrowly with the full tracker
  path. The one-epoch model emitted only 18 boxes on this replay, so this is a
  DeepStream compatibility and timing result only, not an accuracy or tracking
  quality acceptance. Shadow schema validation found zero invalid boxes and no
  target/control fields. Jetson artifact SHA-256 values are shadow
  `d7c93598dc5c5b024e2372cdfd172ca0ec6c3fbb4475563ce2c3363cd85d0c2a`
  and report
  `8271ab8903be38d66b17cd28a2eb4c06bb8d724caa9fcf55380bb0199249a7d0`.

### 2026-08-24 — Bounded live IMX219 DeepStream verification

- Reconfirmed raw Argus capture from sensor 0, mode 4: IMX219 delivers native
  `1280x720` NVMM `NV12` at 59.999999 FPS.
- Extended `verify_pipeline.py` with `--live-argus` and a mandatory bounded
  `--duration-s` option for live use. It uses `nvarguscamerasrc` directly,
  preserves the same nvinfer/NvSORT/stage-probe/shadow path, and still never
  opens ZMQ or enables control. Live reports explicitly identify their
  same-host Argus PTS mode rather than claiming replay timestamps.
- The 10-second YOLO26s/736 + NvSORT live run passed: 540 metadata/shadow
  frames, 1280x720 source metadata, 60.993 steady pipeline FPS, source FPS
  57.808 including startup/stop boundaries, and infer/metadata p95 11.020 ms.
  Stage FIFO correlation matched 540 infer inputs to 540 metadata buffers; the
  final capture buffer was intentionally stopped at the duration boundary.
- Shadow schema parsing passed with zero invalid boxes and no target/control
  fields. No objects were emitted because this is the one-epoch smoke
  checkpoint; this verifies camera-to-DeepStream runtime plumbing, not detector
  accuracy. Jetson SHA-256: shadow
  `a7cc0fd53b86eca9537a3ef742e13e03b63ab741e5d1d881fe81fb5fef0e3e55`,
  report `d53464d3ef6ee48ed9448c39e6ca7d43080b1c8fe5422d3bdfdef5aca08218a5`.

### 2026-08-24 — GPU OSD + NVMM H.264 return-path verification

- Extended the isolated verifier with `--gpu-osd` and `--return-h264`. It
  attaches detector/tracker labels and a control-disabled status line as
  `NvDsDisplayMeta`; `nvdsosd process-mode=1` renders them on the GPU. The
  pipeline remains NVMM `NV12` through `nvv4l2h264enc`, with no OpenCV frame
  copy, CPU BGR appsrc, ZMQ socket, controller, or gimbal actuation.
- Verified the actual Jetson DeepStream 9.1 plugin contracts before the run:
  `nvdsosd` accepts NVMM `NV12`/`RGBA` and defaults to GPU mode, while
  `nvv4l2h264enc` accepts NVMM `NV12`. The verifier counts H.264 buffers after
  `h264parse` and fails a requested return path that emits none.
- Bounded 10-second IMX219 mode-4 `1280x720/60` run with YOLO26s/736 + NvSORT
  passed: 539 schema-valid metadata/shadow frames and exactly 539 post-parse
  H.264 buffers; steady pipeline FPS was 60.708. Inference/metadata p95 was
  11.069 ms and source PTS FPS was 57.590 across the bounded start/stop window.
  The startup-inclusive 51.291 FPS is not the steady operating rate. Jetson
  artifact SHA-256 values are shadow
  `4f98455c62fb76e44468908d65892f6cd805bd61c20d7a70bb99571745334347` and
  report `551326a05153cb3ec9c6b81e46148f226e9ac51cc2507cf4329e092f0d5c37c3`.
- A separate eight-second Jetson-loopback RTP test used the IDCS return
  contract (`rtph264pay pt=97` → UDP 127.0.0.1 → RTP depay → hardware decode).
  It emitted 418 H.264 access units and decoded 413 before the bounded
  shutdown boundary, with 60.913 steady pipeline FPS. Loopback report SHA-256:
  `cc407a6e22a91b5fbb59a5d661c176b9db336ed8d1ba3348e2262c06378669cd`.
- The one-epoch smoke checkpoint emitted zero objects in this scene, so the
  status overlay and full GPU OSD/encoder path are verified, but visible box
  styling still needs a scene containing detections. This does not alter the
  existing control-disabled, runtime-only qualification of the checkpoint.

### 2026-08-24 — Control-free DeepStream header/shadow transport

- Added an explicit bounded `HeaderCorrelator` and `ShadowTransport` for the
  migration runtime. The only sockets it can create are PC-header PULL and
  DetectionMsg PUB; it has no ControlCmd, controller, gimbal, or actuation
  dependency. Missing headers withhold publication rather than fabricating a
  frame ID or source timestamp.
- Live no-header verification passed: 239 DeepStream metadata frames and 238
  hardware-encoded H.264 buffers were produced, while all 239 potential
  DetectionMsg records were withheld and zero identities were published.
- A local synthetic CamState/PUB-SUB test passed with the live camera pipeline:
  190 matched records were published (188 observed by the subscriber) and
  retained supplied frame IDs/source timestamps from `2/1032` through
  `240/4840`. Fifty queued headers were explicitly dropped under the bounded
  latest-only policy and 109 frames were withheld before/after available
  headers; the report exposes both counts rather than disguising correlation
  loss. Steady pipeline FPS remained 61.244.

### 2026-08-24 — PC-contract RTP ingress verification

- Added bounded verifier support for the PC uplink contract: UDP RTP/H.264
  payload type 96 → jitter buffer → depay/parse → `nvv4l2decoder` → DeepStream.
  This remains separate from controller activation and supports the same GPU
  OSD/NVMM H.264 return tail.
- Local Jetson sender/receiver verification passed using a 1280x720/60 Argus
  sender: 294 decoded/inferred/encoded frames, 62.419 steady pipeline FPS,
  infer/metadata p95 11.898 ms. This proves the live RTP ingress topology
  rather than only Argus-direct capture; it does not substitute for a PC
  end-to-end test while the PC power supply remains unsafe.

### 2026-08-24 — Unified control-free DeepStream live path

- Ran the full bounded Jetson migration path in one process: RTP/H.264 payload
  96 ingress, hardware decode, YOLO26s/736, NvSORT, GPU `nvdsosd`, NVMM H.264
  encoding, PC-header PULL correlation, and DetectionMsg PUB. No control socket
  or controller was opened.
- The local contract-level test processed and encoded 294 frames at 62.463
  steady FPS (infer/metadata p95 11.844 ms). It published 234 matched
  DetectionMsg records; 60 frames without an available header were withheld and
  66 queued headers were explicitly discarded under the bounded latest-only
  policy. This proves the composed Jetson runtime topology while retaining
  truthful correlation accounting.

### 2026-08-24 — GPU OSD encoded visual qualification

- Added `--return-h264-file` to preserve the actual post-OSD NVMM hardware
  encoder output for local inspection, without an RTP receiver or PC.
- A paced 4K replay with the generic YOLO26n engine, NvSORT, GPU OSD, and the
  encoded-file tail completed all 1,840 frames. It produced 1,840 H.264 access
  units, 1,629 detector objects (COCO class 4), and two tracker IDs. The GPU
  status overlay was extracted after hardware decode and visually confirmed in
  the resulting JPEG. Steady replay rate was 51.313 FPS because this generic
  960 model is below the 60-FPS target; this is an OSD visual qualification,
  not the selected runtime performance model.

### 2026-08-30 — Trained two-class checkpoint replacement

- Replaced the active 736 DeepStream profile's one-epoch smoke engine with the
  supplied trained `best (1).pt`: YOLO26s detection, classes `drone` and
  `person`, native 736 input. The old smoke engine remains intact for rollback.
- Exported FP16 TensorRT on the target Jetson. Ultralytics prefixes its engine
  export with JSON metadata, which TensorRT/nvinfer cannot deserialize; added
  `tools/extract_ultralytics_engine_plan.py` and used the resulting raw plan
  `yolo26s_drone_person_best_1_raw.engine`. TensorRT 10.16.2 and DeepStream
  preflight both successfully deserialized it.
- Bounded live IMX219 1280x720/60 run passed with the trained engine, GPU OSD,
  NvSORT, and H.264 encoder: 648 metadata/shadow frames, 647 encoded buffers,
  60.502 steady FPS, and infer/metadata p95 11.204 ms. The camera scene had no
  detections, which is a scene observation, not a model-quality conclusion.
- PTS-paced replay produced 1,840 schema-valid, control-free messages, 51
  person boxes, and one tracker ID. Its 49.042 steady FPS includes the replay
  decoder/encoder setup and is not the live 720p acceptance measurement.

### 2026-08-30 — CPU-only PC streamer shadow smoke test

- Added PC `--deepstream-shadow` mode. It keeps the RTP/H.264 payload-96
  contract, suppresses the ControlCmd subscription, skips unavailable
  config-sync, and emits exactly one origin-tagged header per frame. SimCamera
  CamState now replaces rather than duplicates its bare header, avoiding false
  non-monotonic correlation drops.
- Added `--cpu-encoder` to force `x264enc`, and a trailing configuration
  override selecting the CPU renderer, simulation source, 1280x720/60 target,
  and no Jetson-pose feedback. This bounds the PC smoke test away from its
  unsafe GPU/power path.
- Bounded PC CPU-renderer/x264 → Jetson trained-DeepStream run passed:
  PC delivered approximately 58 FPS; Jetson processed 481 frames, published
  470 header-correlated DetectionMsg records, had zero non-monotonic headers,
  detected 204 persons with one tracker ID, and produced payload-97 return
  video. Jetson steady pipeline FPS was 60.954; source PTS was 58.031 FPS, so
  CPU PC delivery—not Jetson—is the present end-to-end rate limiter.

### 2026-08-30 — PC CPU pipeline investigation and pacing fix

- Direct stage timing identified the original 58-FPS limit: CPU world rendering
  averaged 15.734 ms/frame and appsrc submission another 1.213 ms, exceeding
  the 16.667-ms 60-FPS budget. CPU profiling attributed about 8.3 ms to target
  sprite warps and 3.6 ms to the decorative ground grid.
- Added `sim.renderer_opts.draw_ground_grid`; the CPU shadow profile disables
  only this decorative grid and preserves target sprites/detection value. Raw
  CPU render capacity improved to 121.01 FPS.
- Replaced relative simulator pacing with an absolute deadline scheduler. The
  old loop reset after each `sleep`, accumulating normal OS wake-up overshoot;
  the PC source now converges to 59.9 FPS standalone. Also corrected appsrc
  EOS shutdown to use the PyGObject signal API.
- Final bounded PC CPU/x264 → trained Jetson run measured 59.069 source-PTS
  FPS, 391 matched metadata publications, zero non-monotonic headers, 173
  person detections, and 62.446 steady Jetson pipeline FPS. Remaining sub-60
  PC delivery is normal CPU/x264 and scheduler variance, not the renderer or
  Jetson inference path.

### 2026-08-30 — Full CPU-fallback PC ↔ Jetson validation

- Ran the trained two-class raw FP16 plan through preflight, then a bounded
  PC CPU-renderer/x264 → Jetson DeepStream RTP test with PC-side DetectionMsg
  subscription and a payload-97 RTP H.264 return receiver. Preflight, parser,
  tracker dependencies, and plan deserialization passed on the Jetson.
- Jetson decoded/inferred/encoded 1,139 frames, emitted 1,129 matched
  control-free DetectionMsg values, detected 471 persons across 457 frames,
  and produced the GPU-OSD H.264 return stream. PTS matching was 1,139/1,139
  with one decoded-buffer startup residual; header accounting recorded zero
  invalid/non-monotonic entries, 10 startup-withheld frames, and 30 bounded
  latest-only overflows.
- The PC received 1,127 valid core-schema DetectionMsg records with strictly
  increasing frame IDs and source timestamps. `target_idx` and smoothed range
  were intentionally absent: they are optional legacy/controller fields and
  remain disabled in the control-free shadow path.
- Throughput result: Jetson steady pipeline rate was 60.240 FPS and inference
  plus metadata p95 was 10.974 ms, but source ingress was 58.480 FPS (the PC
  streamer log converged near 59.5 FPS). Therefore functional validation
  passes, while strict 60-FPS end-to-end acceptance remains blocked only by
  the CPU/x264 fallback; repeat with PC NVENC after the PSU is safe.

### 2026-08-30 — Decoupled simulation and Jetson-owned display

- Added `sim.render_fps` for simulated PC sources. SimCamera stays on its
  thread-affine render thread, produces frames independently, and the sender
  keeps only the freshest rendered frame at each configured RTP slot. Frame
  headers are created only for frames actually sent, preserving one-to-one
  header/video correlation. The DeepStream PC profile requests 120-FPS render
  production and retains a 1280x720/60 RTP contract.
- Added PC UI `--deepstream-shadow`: it displays the Jetson payload-97 video
  without drawing local status, MPC, or detection overlays and does not open a
  ControlCmd subscription. Jetson `nvdsosd` is consequently the single overlay
  authority; the PC still consumes DetectionMsg for health/correlation.
- Bounded CPU-renderer/x264 validation found that this host sustains about
  90-FPS simulation under full network load (not the requested 120 FPS), which
  is nevertheless above the 60-FPS sender cadence. The sender converged to
  about 59.5 FPS and the PC received 1,125 core-schema-valid, monotonically
  ordered DetectionMsg records.
- Jetson decoded/inferred/encoded 1,137 frames with GPU OSD and payload-97
  return enabled. Steady pipeline FPS was 60.312 and inference/metadata p95
  was 11.058 ms; header accounting had zero invalid/non-monotonic entries,
  10 startup-withheld frames, and 29 bounded latest-only overflows. Source
  ingress was 58.569 FPS, confirming that CPU/x264—not simulation or Jetson—
  remains the strict end-to-end 60-FPS blocker.

### 2026-08-30 — DeepStream learned target-selection groundwork

- Added the explicit `jetson.server --deepstream-target-selection` feature
  flag for the control-free DeepStream shadow runtime. It maps DeepStream
  class IDs to IDCS labels, estimates configured known-size range, retains
  NvSORT identities/history, then reuses the trained swarm-policy runtime to
  populate threat annotations, `target_idx`, and `target_track_id`. It never
  opens a controller or control PUB socket; GPU OSD only highlights metadata
  selected by this shadow stage.
- A first live run contained only class-1 `person` detections. `person` is an
  intentionally excluded target class, so zero selections is correct. Loading
  the separate policy TensorRT context unnecessarily reduced the Jetson path
  to about 51 FPS even with no eligible candidates.
- Made learned-runtime creation lazy: person-only frames are mapped and
  explicitly unselected without loading the policy engine. Revalidation
  processed/encoded 965 frames at 60.668 steady Jetson FPS, infer/metadata p95
  11.063 ms, and zero invalid/non-monotonic headers. The PC received 954
  records. A drone-containing stream is still required to validate actual
  learned-policy inference, target lock/hysteresis, and selected-target GPU
  OSD before controller activation.

### 2026-08-30 — Real-drone target-selection qualification (blocked)

- Added `pc.streamer --pace-file` and
  `configs/deepstream_drone_file_validation.yaml` so a PC-hosted real drone
  clip can be decoded sequentially and sent with a 60-FPS RTP/header cadence
  rather than flooding the latest-only transport. The 4K source is CPU
  decode/resize limited on this fallback PC (about 45.7 FPS), so this is a
  selection-functional test rather than a throughput acceptance test.
- Ran `assets/videos/one.mp4`, which visibly contains a large ground drone,
  through the trained DeepStream engine and target selector. The engine emitted
  794 detections, all class `1` / resolved label `person`; no class-`0` drone
  detection was produced. Because `person` is correctly excluded from the
  target policy, selection stayed at zero and the learned swarm policy was not
  loaded.
- Controller activation is blocked pending class-specific detector
  qualification/retraining. Do not invert or remap the labels merely to make
  this clip select: that would make person detections eligible as flight
  targets. The next detector test must establish drone recall and class
  separation on representative held-out drone footage.

### 2026-08-30 — Person-only learned-selection simulation

- Added `configs/deepstream_person_sim_validation.yaml`, an explicitly
  simulation-only override which makes `person` eligible and `drone` excluded.
  It retains the full nested learned-policy settings because IDCS config merge
  replaces nested mappings rather than recursively merging them. It must never
  be supplied to a real target-selection deployment.
- Bounded CPU-simulation → trained DeepStream run produced 961 PC-side
  DetectionMsg records. The learned policy selected a tracked `person` on 258
  messages, emitted learned threat scores on 508 boxes, and used NvSORT IDs
  0–4. No ControlCmd fields or controller transport were present.
- This proves the selector/model metadata wiring, range feature path, and
  target-ID propagation. It is not 60-FPS capable: the separate swarm TensorRT
  engine reduced steady Jetson throughput to 51.459 FPS (infer/metadata p95
  11.099 ms). The policy engine must be consolidated/scheduled before it can
  coexist with the detector at the 60-FPS target.

### 2026-08-30 — Learned-policy scheduling qualification

- Set the trained policy update limit to 10 Hz while preserving per-frame
  NvSORT, cached target selection, metadata, and OSD. The person simulation
  continued to select targets (238 messages) and emit learned scores (493
  boxes), but steady Jetson throughput remained 51.523 FPS. The second
  TensorRT context, rather than per-frame policy request frequency, is the
  dominant contention source.
- Tested the CPU PyTorch checkpoint next, explicitly forcing CPU device and a
  one-thread worker. It removed the CUDA compatibility warning but still
  measured only 49.895–50.006 steady FPS with learned selections active.
  Therefore neither GPU-context sharing by frequency reduction nor a spawned
  CPU worker is viable on the metadata probe's real-time path.
- Keep the 10-Hz bound as a safe semantic limit, but do not enable learned
  policy alongside the 60-FPS detector yet. The required redesign is a
  non-blocking latest-only policy service: feed it compact tracked-feature
  snapshots, let it publish cached selection results independently, and have
  the DeepStream probe consume only the latest result without model/process
  lifecycle work. Validate that architecture before controller activation.

### 2026-08-30 — Latest-only learned target-selection service (validated)

- Implemented `AsyncDeepStreamTargetSelector`: the DeepStream metadata probe
  serializes and non-blockingly submits its newest DetectionMsg snapshot to a
  bounded, separate CPU process. That process owns known-size ranging and the
  learned swarm-policy update, coalesces stale requests, and returns only its
  newest completed annotations and selected NvSORT ID. The probe never waits
  for policy work and only applies a result when its tracker ID still exists in
  the current frame.
- Re-ran the explicit person-only simulation override for 17 seconds through
  PC CPU-renderer/x264, trained DeepStream detector, NvSORT, GPU OSD, and
  payload-97 return video. Jetson processed and encoded 957 frames at
  **60.444 steady FPS**; inference plus metadata p95 was 11.105 ms. This
  restores the 60-FPS Jetson target (the baseline control-free path measured
  about 60.24 FPS) while selection is enabled.
- The service accepted 948 header-correlated snapshots and applied 242 fresh
  results. The PC received 946 DetectionMsg records; selected messages carried
  tracked person IDs 0--4, known-size range, learned threat probabilities,
  engagement rank, and planning fields. No ControlCmd transport or controller
  was enabled. The difference between submitted and applied counts is expected
  latest-only coalescing at the configured 10-Hz policy cadence, not loss of
  detector frames.
- This validates scheduler isolation and metadata integration only. It does
  not unblock real drone engagement: the detector still needs class-specific
  drone qualification before any controller or physical actuator path may use
  selected targets.

### 2026-08-30 — Person-class shadow-controller groundwork

- Added a simulation-only `jetson.deepstream.shadow_controller` sidecar. It
  subscribes to the control-free DeepStream DetectionMsg PUB stream and binds
  a separate `net.zmq_sim_control` endpoint (port 5562). It explicitly rejects
  the production `net.zmq_control` endpoint, never starts a hardware driver,
  and uses PID for the first closed-loop exercise.
- Added `target_selector: preselected` to the shared controller. This makes a
  controller honor the already-selected NvSORT ID from the learned DeepStream
  target-selection service, rather than silently selecting another highest-
  confidence box. A missing selected tracker ID is treated as no target.
- The PC streamer has an explicit `--deepstream-sim-control` opt-in, valid
  only with `--deepstream-shadow` and a simulation source. It subscribes only
  to the dedicated simulation endpoint; the normal DeepStream shadow mode
  remains controller-free.
- Initial bounded coupling confirmed the sidecar consumed 795 correlated
  DetectionMsg records and 130 selected-person records, then emitted bounded
  PID tracking commands.
- Final PC ↔ Jetson ↔ PC simulation validation passed the command-transport
  boundary: DeepStream published 576 correlated metadata messages; the
  sidecar consumed 574, accepted 79 selected tracked persons, and the PC
  SimCamera explicitly received 576 commands on port 5562. The first tracking
  command was bounded to -0.076/+0.076 rad/s. No physical-control endpoint,
  gimbal driver, or ControlCmd production transport was opened.
- This is a functional closed-loop transport test, not a 60-FPS end-to-end
  acceptance result. The safe CPU/x264 PC source delivered 55.9 FPS in this
  shorter run, so Jetson steady processing was 59.0 FPS; prior uncoupled
  measurements remain the Jetson 60-FPS evidence. The next controller task is
  to record pointing-error/settling metrics from SimCamera rather than only
  command delivery.

### 2026-08-30 — DeepStream legacy-video replacement checklist

Before default cutover, complete and accept: production runtime/service and
health checks; source-mode support; PC hardware-encoder 60-FPS validation
after PSU repair; timestamp/schema completion; tracking qualification; drone
detector qualification; target-selection qualification; GPU/PC UI parity;
return-video reconnect/loss behavior; metrics/logging; side-by-side soak;
and reversible rollout before retiring the legacy CPU/OpenCV path. Controller
and physical actuation remain separate safety gates.

Implementation started with `jetson.deepstream.runtime` and
`configs/deepstream_runtime.yaml`: a standalone, checked, control-free RTP
runtime profile. `--check` resolves and validates ports, endpoints, model
profile, return destination, and optional metadata-only selection without
opening any video, control, or gimbal socket.

Operational/UI increment:

- Added a systemd unit template with a non-mutating runtime preflight before
  start, restart-on-failure behavior, and no control/gimbal command path.
- GPU OSD now reads the nvinfer profile's configured label file, displaying
  semantic labels such as `person` and `drone` rather than raw class IDs. It
  remains NVMM/GPU-only and intentionally does not fabricate controller UI.
- Selected-target labels now also surface controller-independent range, learned
  threat level, and engagement rank when present. The status strip includes
  the correlated frame ID and Jetson-local inference-stage time; it does not
  claim cross-host end-to-end latency without a shared clock-domain solution.

### 2026-08-30 — Passive canary acceptance and rollback groundwork

- Added `jetson.deepstream.acceptance`, a machine-readable gate for final
  runtime reports. It requires DeepStream frames, GPU OSD, encoded return
  video, a control-disabled output contract, correlated metadata publication,
  and zero invalid/non-monotonic headers. An optional FPS threshold distinguishes
  functional CPU/x264 canaries from future hardware-encoder acceptance.
- Added a cutover/rollback runbook. It explicitly prevents port ownership by
  both pipelines, preserves the legacy path during canary operation, and makes
  rollback a stop/disable/restore sequence rather than an ad-hoc recovery.

### 2026-08-30 — Standalone runtime passive canary

- Ran the new `jetson.deepstream.runtime` rather than the legacy-server shadow
  dispatcher: PC CPU/x264 RTP → runtime → NvSORT/GPU OSD/FP16 detector →
  payload-97 return video and correlated DetectionMsg PUB. The runtime's own
  checked YAML profile was used.
- The acceptance tool passed: 639 DeepStream frames and 639 encoded return
  buffers, 631 correlated metadata publications, zero invalid/non-monotonic
  headers, and an explicitly control-disabled return-output contract.
- Jetson inference/metadata p95 was 11.110 ms and steady pipeline rate was
  59.429 FPS. PC CPU/x264 source rate was 56.576 FPS; this is a functional
  canary and does not replace the deferred hardware-encoder 60-FPS gate.

### 2026-08-30 — Receiver-side metadata qualification

- Added `pc.metadata_monitor`, a passive latest-only subscriber that records
  message/box/class/selection/tracker counts and detects non-monotonic frame
  IDs or source timestamps at the actual PC receiver.
- A runtime canary captured 438 receiver messages and 210 boxes with four
  tracker identities. It found a mixed raw-ID/semantic-label contract during
  asynchronous selector warm-up; fixed normalization at the DeepStream probe.
  Repeat capture had 438 messages, 210 boxes, only `person` labels, zero
  invalid/non-monotonic fields, and three tracker identities.
- The acceptance tool can now consume that PC report and fails a canary whose
  receiver sees no messages, invalid messages, or non-monotonic identity/time.

### 2026-08-30 — Runtime readiness signal

- Added `--ready-file` to the standalone runtime and pipeline. It is atomically
  created only after the first DeepStream metadata frame and removed in every
  shutdown path, preventing a merely spawned process from being treated as a
  usable video service.
- The systemd unit now requests `/run/idcs/deepstream-video.ready`. A live
  canary observed the file after its first frame, observed removal after exit,
  and passed the passive acceptance gate.

### 2026-08-30 — Person-simulation tracker baseline

- Extended the PC receiver monitor with per-tracker observation counts and
  selected-track-change reporting. It resolves a target ID from the selected
  box when a transient message has `target_idx` before `target_track_id`.
- Standalone runtime person-simulation canary passed passive transport
  acceptance: 605 PC receiver messages, 279 person boxes, 162 selections,
  zero invalid/non-monotonic fields, and three bounded header gaps. NvSORT
  emitted IDs 0--3 with 31/8/151/89 observations and the selected identity
  changed four times.
- This is the measured tracker/selection baseline, not a stability sign-off.
  Define a scene-specific identity-switch/reacquisition budget before claiming
  parity with the legacy dual tracker; real-drone qualification remains blocked
  on the detector data/model gate.

### 2026-08-30 — GPU status-panel parity increment

- The GPU OSD status strip now includes current Jetson pipeline FPS alongside
  correlated frame ID and local inference-stage time. This replaces the
  controller-independent portion of the old PC status display without a CPU
  frame copy or invalid cross-host latency subtraction.

### 2026-08-30 — Live runtime health snapshot

- Added an atomically refreshed, one-Hz `--health-file` with frame count,
  last-frame Jetson monotonic time, and pipeline FPS. It complements the
  first-frame readiness file: health detects a running-but-stalled process.
- A bounded Jetson canary observed 77 flowing frames in the health snapshot,
  then observed both health/readiness files removed on shutdown; passive
  acceptance passed. The systemd unit requests both runtime files.

### 2026-08-30 — Graceful runtime stop and restart safety

- Reconnect testing exposed that SIGTERM was not wired into the GLib main loop:
  a terminated runtime could exit before final report/cleanup. Integrated the
  shared shutdown event into the pipeline loop so SIGTERM follows EOS cleanup.
- Live test started a flowing runtime, sent SIGTERM after first-frame readiness,
  then verified final report generation, passive acceptance, and removal of
  both readiness and health files. This is the required service-stop behavior
  for systemd restart and rollback; stream-restart soak remains a separate
  longer-duration qualification.

### 2026-08-30 — Controlled runtime reconnect qualification

- Kept the PC CPU/x264 sender and PC metadata subscriber alive while running
  two consecutive standalone Jetson runtime instances. Both reached first-frame
  readiness, produced a passing passive acceptance report, and shut down with
  readiness/health cleanup after SIGTERM.
- The uninterrupted PC subscriber received 942 valid messages and 442 boxes;
  frame IDs and source timestamps remained strictly increasing across the
  restart. The deliberate service gap created 423 latest-only frame gaps, which
  is expected loss during a restart and is distinct from reordering/corruption.
- This qualifies bounded restart/reconnect semantics. A longer soak with real
  PC hardware encoding remains deferred with the PSU gate.

### 2026-08-30 — Configured Jetson-local Argus runtime

- Extended the standalone, control-free runtime to support either the existing
  PC-originated RTP/header-correlated source or Jetson-local Argus capture. The
  new complete `configs/deepstream_argus_runtime.yaml` overlay uses IMX219
  sensor 0, mode 4, at 1280x720/60. It publishes DetectionMsg records without
  inventing PC headers; frame identity and source timing are explicitly
  same-host values.
- Bounded live canary passed with Argus → FP16 detector → NvSORT/GPU OSD →
  payload-97 H.264 return: 540 frames, 539 encoded buffers, 540 published
  metadata records, 60.609 steady pipeline FPS, and 538 valid PC receiver
  messages with no invalid/non-monotonic fields. The passive acceptance gate
  passed at 60 FPS. The scene yielded only four person boxes, which validates
  transport/runtime behavior, not drone detector quality.
- Acceptance now distinguishes header-correlated RTP reports from headerless
  local-camera reports, while retaining strict header checks for RTP and strict
  receiver schema/order checks for both modes.

### 2026-09-01 — Trained-checkpoint drone regression diagnosis

- Confirmed that the downloaded 20,312,965-byte `best.pt` and the Jetson's
  60,207,843-byte `yolo26s_drone_person_best_1.pt` contain identical learned
  weights. The size difference is checkpoint stripping (not different model
  weights), so replacing one with the other cannot change inference.
- Compared the two YOLO26s checkpoints on the Jetson. The earlier provisional
  960 checkpoint is the best state from epoch 77 (13,902 optimizer updates,
  validation fitness 0.44631); the later 736 checkpoint is the best state from
  epoch 66 (11,826 updates, fitness 0.44241). Both specify the same two-class
  dataset, Ultralytics 8.4.126, seed, initialization name, and training options;
  material argument differences are `imgsz` 960 versus 736 and batch 2 versus
  4. A completed training run does not make its selected `best.pt` a late-epoch
  model: the deployed later checkpoint is its epoch-66 validation peak.
- Ran a controlled checkpoint-by-inference-size matrix on the unchanged 1,881
  image validation split. Overall mAP50-95 was: old weights at 736 = 0.4478,
  old at 960 = 0.4459, new weights at 736 = 0.4425, and new at 960 = 0.4295.
  Drone-only mAP50-95 was respectively 0.6701, 0.6750, 0.6716, and 0.6587.
  Therefore the 224-pixel inference-size decrease does not explain the observed
  deployment collapse; raising the new weights to 960 does not recover it.
- On the identical CPU-rendered simulator drone frame, direct PyTorch scores
  were old@736 0.1044, old@960 0.4011, new@736 0.0060, and new@960 0.0117.
  This isolates a learned-weight/domain-generalization difference before
  TensorRT, DeepStream, the parser, or the configured 0.30 threshold. It is not
  a confidence-unit conversion such as 0.55 becoming 0.0055.
- The primary validation set is not deployment-representative: every drone
  validation image comes from the sampled Anti-UAV corpus, while the real 4K
  replay contains a much smaller dark drone over an urban background and the
  simulator uses a synthetic billboard. Typical validation drone width at a
  736 tensor is about 44.5 pixels (10th percentile 28.0); the replay drone is
  roughly 15--20 pixels after scaling. The full earlier 960 DeepStream replay
  emitted no drone boxes, and direct low-threshold tests show that both
  checkpoints effectively fail this real-drone domain. The older weights'
  billboard success is real but is not evidence of real-camera readiness.

Decision:

- Treat the later 736 checkpoint as a regression on the simulator probe and
  treat both checkpoints as unqualified for real-drone control. Do not attempt
  to repair this with only a lower runtime threshold or a TensorRT re-export.
  Before retraining, freeze a cross-domain acceptance set containing labelled
  local-camera drone frames, simulator frames across target sizes, and the
  existing Anti-UAV holdout; compare checkpoints at a common inference size
  with per-domain/per-size recall, precision, AP, and fixed-threshold recall.

### 2026-09-01 — Independent Dataset2 drone validation

- Located the independent `dataset2` on the Jetson and validated its untouched
  2,888-image `test` split (2,202 drone and 2,784 person instances). Visual
  spot checks confirmed that class 0 is an unadorned drone and class 1 is a
  person; its bundled README is stale and describes only a People Detection
  source, so the README must not be used as class provenance.
- All four checkpoint-by-size combinations fail the independent drone domain:
  drone mAP50-95 / recall were old@736 0.0148 / 0.0127, old@960 0.0154 /
  0.0149, new@736 0.0135 / 0.0117, and new@960 0.0191 / 0.0172. Person
  mAP50-95 remained about 0.27--0.28, confirming that this is principally a
  drone-domain failure rather than a broken two-class output mapping.
- This qualifies the preceding result: the older 960 weights are stronger on
  the particular CPU billboard probe, but are not meaningfully better on an
  independent real-image drone set. The Anti-UAV-only validation score is the
  misleading metric; its persistent HUD/reticle/text and camera distribution
  are a credible shortcut/domain cue. Both models remain unqualified for
  real-drone use.

### 2026-09-01 — Three-motor RS485 connectivity check

- Performed read-only F1 status and 0x31 encoder queries on the idle Jetson
  serial bus at `/dev/ttyCH341USB0`, 38,400 baud. No enable, speed, position,
  zero, or stop command was issued.
- All configured motor addresses replied with valid status byte `1` and a
  six-byte encoder value: yaw address 1 = 0 counts; pitch-A address 2 = -4;
  pitch-B address 3 = -5. This confirms end-to-end serial connectivity to all
  three motors and the configured address mapping.

### 2026-09-01 — Unloaded controller identification and bounded 3D hardware run

- The initial `0.1 rad/s` unloaded sweep exposed the one-RPM MKS command
  quantisation: pitch did not move at that setting.  The command dither is now
  covered by unit tests, and the subsequent repeatable identification used
  both directions, three repeats, `0.2` and `0.4 rad/s`, 35 Hz sampling, and
  no automatic encoder-zero command.  It recorded 868 samples in
  `logs/controller_sysid_steps_0p2_0p4_20260901.csv` on the Jetson.
- A held-out fit of that data selected the continuous derivative model.  Its
  pitch parameters are `a_u=27.134`, `a_f=26.614`, with validation omega/theta
  RMSE `0.03820 / 0.00731 rad`; yaw is `a_u=30.781`, `a_f=30.497`, with
  `0.02710 / 0.00615 rad`.  The full fitted report is
  `artifacts/gimbal_fit/controller_sysid_steps_0p2_0p4_20260901/fit_report.json`.
  These bounded step data are evidence for the current low-speed plant, not
  yet authority to replace live MPC plant parameters: a persistently exciting
  delay/acceleration identification remains required.
- Fixed two serial-launch safety paths.  The step tuning runner now propagates
  its caller's complete config chain; the live 3D trajectory runner derives
  startup commands from the merged config and explicitly excludes MKS `0x92`
  encoder-zero commands.  Calibration is therefore not an implicit side effect
  of a trajectory run.  The persistent `control.yaml` startup list has not
  been edited in this milestone, so other launchers still need the same audit.
- With the gimbal unloaded and the bus exclusive, ran the six-second 3D spline
  plus one-second hold at a guarded maximum of `0.30 rad/s` and `0.35 rad`
  reference offset.  The service reported nine safe startup commands, the run
  completed with 140 samples, and cleanup stopped all axes.  Encoder-measured
  pointing error was RMS `0.06279 rad`, p95 `0.12074 rad`, maximum `0.12475
  rad`, final `0.00651 rad`; yaw dominates (p95 `0.12357 rad`) while pitch p95
  is `0.02663 rad`.  Artifacts:
  `logs/controller_trajectory_3d_unloaded_20260901.csv` and matching JSON
  manifest on the Jetson.  This qualifies the bounded encoder/PID trajectory
  path only; it does not validate vision-to-target control or loaded dynamics.

### 2026-09-01 — Serial critical-command arbitration investigation

- The current serial service gives a command a `critical` sort key, but this is
  not a real-time stop guarantee.  It accepts at most one REQ message at the
  top of each outer loop, snapshots and sorts the current queue, then performs
  blocking serial commands without polling IPC again.  A stop/F7 that arrives
  after that snapshot waits for the whole current round; it cannot preempt an
  in-flight serial read or a batch.
- At the active 38,400 baud configuration, the normal 20-ms schedule contains
  three encoder requests.  Runtime F6 writes are also individually
  reply-waited because `respond_on_writes: true`, so they do not take the
  nonblocking multi-frame path.  With the configured 7.5-ms timeout and one
  retry, timeouts or framing faults can delay a critical command by multiple
  serial operations.  More seriously, the driver has no absolute receive
  deadline while discarding unexpected bytes, so a noisy stream has no proved
  finite worst-case service time.
- Treat the present priority order as best effort only.  The next controller
  safety milestone is a dedicated emergency lane: bound each transaction with
  an absolute deadline, poll/drain critical IPC between transactions, coalesce
  or discard pending noncritical F6 traffic on estop, send no-reply F7/zero
  speed frames immediately, and publish/record request-to-wire latency.  Set a
  tested acceptance bound before allowing live automated control.

### 2026-09-01 — Emergency-first serial arbitration implemented and validated

- Replaced whole-round blocking with one-transaction-at-a-time arbitration.
  F7, critical zero-speed F6, and F3-disable now occupy an emergency rank above
  ordinary `critical` commands.  When any is pending, queued F6/FD motion and
  F3-enable commands are discarded before transmission.  Configured startup
  order remains stable, but can be interrupted between transactions.
- Added an absolute receive deadline to the MKS driver, including the case of
  a continuous stream of malformed/unexpected bytes.  The service clamps
  client timeout and retry overrides so one non-emergency transaction receives
  at most 20 ms of reply-wait budget.  Emergency writes never wait for replies
  or retry, then publish `SerialEmergencyTiming` with the actual pre-write
  monotonic timestamp and budget result.
- Added an acknowledged `SerialCommandClient`.  The Raspberry Pi manual
  emergency path now sends each F7 over REQ/REP and checks its enqueue ACK;
  ordinary high-rate commands remain latest-only PUB/SUB.  The old update path
  is retained only as a fallback when the acknowledged lane is unavailable.
- Unloaded Jetson validation on `/dev/ttyCH341USB0` at 38,400 baud passed a
  25-ms same-host request-to-wire acceptance target.  With the production
  three-encoder schedule, 300 F7 writes had p99 `2.938 ms`, maximum `3.065 ms`,
  and zero misses.  An adversarial test requested a 10-second timeout and 100
  retries ahead of every emergency; clamping reduced it to two bounded
  attempts, and the acknowledged lane delivered 600 F7 writes with p99
  `21.831 ms`, maximum `23.017 ms`, zero budget misses, and zero status errors.
  Artifact: `logs/serial_emergency_latency_req_acceptance_20260901.json` on the
  Jetson.
- This establishes a measured software acceptance bound on the tested Jetson,
  kernel, USB-RS485 adapter, and unloaded bus.  Linux scheduling, USB transport,
  and PUB/SUB fallback are not certified hard real-time; a safety-rated or
  independently wired physical emergency stop remains necessary for a true
  hardware safety guarantee.

### 2026-09-02 — RS485 baud-rate / timeout characterization

- Read the live 0x47 configuration from all three motors before testing.  Each
  reported UART selector `04` (38,400 baud); the repository's selector-`07`
  / 256,000 template has not been applied to this hardware.  No motor enable,
  motion, zero, or disable command was used in this exercise.
- Characterized F1 status and 0x31 encoder queries at 38,400, 57,600, 115,200,
  and 256,000 baud.  Each point contains 600 single-attempt queries of each
  type (200 samples × 3 addresses), with a 10-ms timeout and no retry.  The
  rates were changed with documented 0x8A UART commands, then all three motors
  were restored and rediscovered at 38,400 baud.

| Baud | F1 failures | F1 p99 | 0x31 failures | 0x31 p99 |
| ---: | ---: | ---: | ---: | ---: |
| 38,400 | 2/600 (0.33%) | 5.13 ms | 5/600 (0.83%) | 6.39 ms |
| 57,600 | 2/600 (0.33%) | 4.27 ms | 1/600 (0.17%) | 5.00 ms |
| 115,200 | 12/600 (2.00%) | 3.30 ms | 16/600 (2.67%) | 3.60 ms |
| 256,000 | 21/600 (3.50%) | 2.92 ms | 22/600 (3.67%) | 3.18 ms |

- The failures were serial response-start timeouts, not malformed successful
  frames.  On this CH341 USB-RS485 link, 57,600 is the only higher rate that
  improves both latency and observed raw failure rate.  Keep the deployment at
  38,400 until a longer 57,600 runtime soak includes scheduled encoders and
  live command traffic; do not choose 115,200 or 256,000 without fixing the
  physical link or adapter reliability.  Artifact on the Jetson:
  `logs/rs485_baud_sweep_20260902.json`.

### 2026-09-02 — Fixed-rate controller boundary (shadow-only groundwork)

- Added `jetson.fixed_rate_controller.FixedRateController`, a small monotonic
  scheduling boundary around the existing controller.  It accepts detections
  with an explicit *local receipt timestamp* and advances at a configured
  cadence.  If delayed, it emits one current command and records skipped
  periods instead of issuing a burst of stale catch-up commands.
- `ControlLoop.update_detection` now accepts that optional local monotonic
  receipt timestamp.  Existing live callers keep the previous behaviour by
  omitting it.  This makes target-age and lost-target behaviour replayable
  without relying on synchronized PC/Jetson wall clocks.
- Added `jetson/tools/shadow_fixed_rate_controller.py`.  It consumes
  latest-only detection/CamState metadata and may bind only an explicit shadow
  ControlCmd endpoint; it rejects `net.zmq_control`, has no serial import, and
  therefore cannot actuate the physical gimbal.  This is the correct first
  parity stage before integrating the fixed-rate path into `jetson/server.py`.
- Added unit coverage for receipt-time forwarding, fixed cadence, delayed-tick
  coalescing, and CamState forwarding.  `58` focused controller tests passed
  in the project venv.  The three shadow files were also syntax/import checked
  in `/home/idcs/Desktop/project/IDCS` on the Jetson; no shadow controller,
  gimbal bridge, or serial I/O service was running afterward.  No live
  controller configuration, gains, serial rate, or hardware state was changed.

### 2026-09-02 — Controller-overhaul inventory and dependency plan

- Recorded `docs/controller_overhaul_plan.md` as the authoritative breakdown
  for the controller redesign.  It distinguishes the existing legacy
  PID/MPC-based `ControlLoop` from the new controller that is still to be
  designed, and assigns an evidence-backed status to sixteen work items.
- Current completed foundations are serial emergency arbitration evidence,
  three-motor connectivity, low-speed unloaded identification/trajectory
  evidence, and the shadow fixed-rate scheduler.  The critical missing work is
  an atomic observation/intent contract, deterministic controller replay,
  operating-range/delay identification, controller specification and
  implementation, shadow parity, and cutover validation.
- The next implementation milestone is schema-first and shadow-only: create
  validated `ControlObservation` and `ControlIntent` contracts and an adapter
  from the existing metadata.  This prevents a new control law from silently
  inheriting frame-coupled timing or unsafe implicit defaults.

### 2026-09-02 — Controller observation/intent contract groundwork

- Added strict immutable `ControlObservation v1` and `ControlIntent v1`
  schemas.  They reject unknown keys and non-finite values; observations carry
  target, gimbal, transport, and safety validity/age independently.  Intents
  bind to an observation sequence and have a local-monotonic expiry, explicit
  shadow/live mode, saturation flags, and a reason.
- Added a shadow-only `ControlObservationAssembler` that derives the currently
  selected target bearing/rate, latest CamState encoder sample, and manual
  authority from existing metadata.  It uses only Jetson-local receipt times;
  missing or over-age inputs become invalid rather than zero-filled.
- Added targeted schema/adapter tests.  `61` controller-focused tests passed
  locally.  The gimbal bridge is intentionally unchanged: no controller emits
  an intent and no hardware path consumes one yet.  The immediate next task is
  trace recording and deterministic replay of this new boundary.

### 2026-09-02 — Controller protocol trace and replay groundwork

- Added `tools/record_control_protocol_trace.py`, a passive fixed-rate JSONL
  recorder for atomic `ControlObservation` snapshots.  It subscribes to legacy
  detection, CamState, and manual-state metadata only; it has no control PUB,
  serial import, or gimbal access.
- Added `jetson.control_replay` and `tools/replay_control_protocol_trace.py`.
  They validate and replay the versioned observation records in recorded order,
  rejecting out-of-order sequence/time records.  The sole current policy is a
  deterministic zero-rate, shadow-mode hold policy: it validates the replay
  boundary without pretending to be a tracking controller.
- Added replay coverage; `62` focused controller tests passed locally.  The
  next increment is to connect the recorder to shadow scheduling health and
  add a real redesigned policy plus golden/parity comparison—still with no
  hardware command authority.

### 2026-09-02 — Jetson controller-protocol smoke run

- Ran the passive recorder for three seconds on Jetson loopback ZMQ endpoints
  with 25 synthetic, schema-valid detection/CamState/manual-state updates.
  It wrote 60 fixed-rate `ControlObservation` records with zero decode errors:
  `logs/control_protocol_smoke_20260902.jsonl`.
- Replayed that file through the deterministic shadow hold policy.  All 60
  records were accepted in order, produced 60 shadow intents, and had zero
  invalid or rejected records; output is
  `logs/control_protocol_smoke_20260902_replay.jsonl`.
- During the publisher interval, 26 observations had fresh target and gimbal
  data and 38 had automatic authority.  The later records correctly became
  invalid/disallowed after publishers stopped, demonstrating that the adapter
  does not retain stale inputs as valid.  This is a synthetic transport smoke
  test only, not live perception, control-law, bridge, or hardware validation.
  No recorder, replay, server, gimbal bridge, or serial service remained
  running afterward.

### 2026-09-02 — Legacy controller evidence retired as acceptance baseline

- The prior PID/MPC, frame-coupled latency, gain, tracking, and unloaded
  trajectory results are now classified as historical context only.  They can
  inform experiment design but must not be represented as current performance
  or used as acceptance thresholds for the controller overhaul.
- New evidence must identify exact code/config/model versions, hardware state,
  monotonic timing boundaries, and recorded artifact, and must pass through the
  new observation → policy → intent path.  Acceptance thresholds will be set
  from that reproducible redesign evidence, not copied from legacy runs.

### 2026-09-02 — Real-endpoint observation trace probe

- Ran the new passive recorder for five seconds at 20 Hz against the configured
  Jetson endpoints: DetectionMsg `:5556`, gimbal CamState `:5558`, and manual
  state `:5559`.  Artifact:
  `logs/control_protocol_live_probe_20260902.jsonl` on Jetson.
- It produced 100 schema-valid *empty/stale* observations, with zero decode
  errors and zero valid target, gimbal, safety, or automatic-authority samples.
  Process inventory confirmed that no server/DeepStream producer, gimbal
  bridge, serial I/O service, or manual-control producer was running.  This is
  a useful fail-safe/endpoint-availability result, but is not perception or
  plant-identification data.
- No serial device was opened and no control command was emitted.  A usable
  real-input trace requires the PC/Jetson perception source plus encoder-state
  and manual-state producers to be deliberately started; plant fitting remains
  deferred until that trace and a bounded excitation trace exist.

### 2026-09-02 — New unloaded chirp response sweep and plant fit

- Ran a new bounded response sweep on the unloaded gimbal, independent of the
  retired legacy evidence.  It used three balanced 0.2-rad/s chirps per axis
  (0.10–0.80 Hz, 10 s each) at 35 Hz encoder sampling.  A temporary
  `controller_sysid_safety.yaml` overlay replaced normal serial startup with
  F6 stop and F3 enable only; it explicitly excluded MKS 0x92 encoder zeroing.
- The sweep completed cleanly with 2,634 valid encoder samples (1,317 yaw,
  1,317 pitch), no blocked limits, dropped sends, malformed/missing/stale
  replies, or settle timeouts.  Mean encoder-reply latency was 28.62 ms
  (20.37–28.99 ms), and mean encoder interval was 28.55 ms.  Raw artifacts:
  `logs/controller_sysid_chirp_unloaded_20260902.csv` and matching JSON
  manifest on Jetson.
- `tools.fit_gimbal_response` compared continuous, discrete, deadband, and
  asymmetric first-order candidates using held-out complete traces.  The
  continuous derivative model won for both axes: yaw `a_u=22.203`,
  `a_f=21.936`, tau `45.59 ms`, validation omega/theta RMSE
  `0.01545/0.00300 rad`; pitch `a_u=21.778`, `a_f=21.318`, tau `46.91 ms`,
  validation RMSE `0.02148/0.00419 rad`.  Fit report:
  `artifacts/gimbal_fit/controller_sysid_chirp_unloaded_20260902/fit_report.json`.
- Both selected delay-grid values were 0 ms.  That means no extra delay was
  identifiable at this test's ~28.6-ms encoder cadence; it does **not** prove
  zero command-to-motion latency.  The fitter also flags one-direction
  metadata coverage.  This is an initial low-amplitude unloaded simulator
  input only—not a live-controller retune or acceptance result.  The sweep
  stopped its child serial service; no bridge or service remains running.

### 2026-09-02 — Independent hardware validation of frozen chirp fit

- Collected a separate unloaded sine sweep, not used to fit the model: two
  12-second, zero-mean 0.2-rad/s trials per axis with 0.10/0.25/0.50/0.80-Hz
  blocks.  The same F6/F3-only safety overlay was used.  Transport was healthy
  (no missing/stale/malformed replies, dropped sends, or settle timeouts), but
  137 samples were position-limit blocked.  Raw data:
  `logs/controller_sysid_sine_validation_unloaded_20260902.csv` on Jetson.
- Added `tools/validate_gimbal_fit.py`, which scores a *frozen* fit against a
  separate sweep with the fitter's quality exclusions retained in its report.
  Its focused test/tool suite passed (21 tests); the Jetson report is
  `artifacts/gimbal_fit/controller_sysid_chirp_unloaded_20260902/sine_validation_report.json`.
- The frozen chirp model predicts yaw well enough for this low-amplitude
  validation: omega RMSE `0.01675 rad/s`, theta RMSE `0.00817 rad` over 1,017
  accepted samples.  Pitch is **not qualified**: its 880 accepted samples give
  omega RMSE `0.02359 rad/s` but theta RMSE `0.21713 rad`, after the validation
  run encountered position-limit blocking.  Do not use the pitch fit for a
  controller/simulator acceptance claim until rerun away from the limit with
  bidirectional coverage and no blocked samples.  No sweep, serial service, or
  bridge remains running.

### 2026-09-02 — Pitch validation limit investigation

- Read the pitch-A authority encoder after the first sine validation: raw
  angle `-1.0086 rad`, which maps through `camstate_pitch_sign=-1` to about
  `+1.009 rad`, effectively the configured `pitch_max_rad=+1.0` limit.  A
  guarded 0.1-rad/s negative recenter produced an encoded `-0.0` command and
  no motion; the MKS low-speed quantization is therefore material here.
- A guarded representable 0.2-rad/s negative step moved pitch safely to about
  `+0.685 rad`.  A subsequent pitch-only sine attempt nevertheless drifted
  back into the upper limit, producing 483 blocked samples and ending near
  `+1.007 rad`.  All transport/settling checks remained healthy and every run
  used the zero-free F6/F3 startup overlay.
- The frozen validator now includes explicit qualification.  The resulting
  pitch report is `qualified: false`, reason
  `not_qualified_limit_blocked`; artifact:
  `artifacts/gimbal_fit/controller_sysid_chirp_unloaded_20260902/pitch_sine_validation_clear_report.json`.
  Do not collect further pitch model data or tune control from this operating
  point.  First resolve pitch command/encoder sign and limit reference, then
  choose a profile whose integrated position stays inside a verified central
  travel interval.

### 2026-09-04 — Shadow rate-policy implementation

- Restored the strict immutable `ControlObservation v1` / `ControlIntent v1`
  schema boundary required by the existing assembler and replay tooling.
- Added `jetson.shadow_rate_policy.ShadowRatePolicy`: a deterministic,
  hardware-free PD plus camera-relative bearing-rate feedforward policy. It
  emits only short-lived `mode="shadow"` intents and imports no ZMQ, serial,
  gimbal, or clock source.
- Invalid/stale safety, manual or emergency authority, invalid target/gimbal
  state, target identity changes, and out-of-order snapshots all emit an
  immediate zero-rate hold and reset limiter state. Tracking output is bounded
  by explicit rate and acceleration limits; a measured outward travel-bound
  command is hard-held at zero.
- Added focused coverage for feedforward convention, authority/loss recovery,
  identity change, rate/acceleration saturation, position bounds, and ordering.
  The observation, replay, fixed-rate, and new policy tests passed: `10 passed`.
  No control publisher, gimbal bridge, serial service, or hardware state was
  changed. This is not a gain-selection, plant-validation, or live-controller
  acceptance result.

### 2026-09-04 — Deterministic shadow-policy replay fixture

- Extended `tools/replay_control_protocol_trace.py` with an explicit
  `--policy shadow-rate` option and fully explicit PD/limit parameters. The
  default remains the zero-command hold policy. Both choices are replay-only;
  the tool never imports a transport or opens a hardware device.
- Added a versioned synthetic JSONL trace and exact golden intent output. It
  exercises acceleration limiting, manual takeover/reset, target identity
  switch/reset, and replay-level out-of-order rejection. The CLI test also
  asserts its summary counts and `physical_control_disabled: true` marker.
- This is reproducibility infrastructure only. It does not make the synthetic
  gains suitable for the Jetson plant, and it does not add any command
  authority to the gimbal bridge.

### 2026-09-04 — Jetson reconnect inventory

- Restored key-only SSH access to `idcs@192.168.0.5` from the development PC.
  The Jetson LAN interface is `192.168.0.5/24`; its Wi-Fi and Docker bridge
  remain separate interfaces. This access change does not alter any controller
  or network-routing service on the Jetson.
- A read-only process inventory found no running gimbal bridge, observation
  assembler, fixed-rate controller, DeepStream, or serial-control process.
  `/dev/ttyTHS1` and `/dev/ttyTHS2` exist but were not opened. Therefore the
  new replay code has no live producer trace to consume yet, and no command
  authority was introduced during reconnect.

### 2026-09-04 — Bounded live shadow-sidecar health check

- With explicit authorization for live testing, ran the existing Jetson
  fixed-rate shadow sidecar for 10 seconds at 50 Hz. It subscribed to the
  configured local metadata (`:5556`) and CamState (`:5558`) endpoints, but
  published only to loopback `tcp://127.0.0.1:5562`; it could not address the
  production control endpoint (`:5557`) or open serial hardware.
- It completed 479 ticks with zero missed periods, zero detections, and zero
  CamState samples. Its final status included `physical_control_disabled:
  true`. The legacy-loop diagnostic output remained zero-rate/target-invalid
  throughout. No gimbal motion, serial ownership, or bridge process occurred.
- The absence of both publishers means this is scheduler and safe-no-input
  evidence only, not a vision/controller tracking test. The next live test
  requires a deliberately started metadata producer and encoder/CamState
  publisher, then passive observation recording before shadow comparison.

### 2026-09-05/06 — Shadow integration and encoder telemetry

- Exported the current training checkpoint to ONNX and built a Jetson-native
  FP16 TensorRT candidate at 736 px. TensorRT build/benchmark passed; this is
  perception integration support, not controller acceptance evidence.
- Added hold-vs-shadow parity comparison and capture qualification tooling.
  The synthetic Jetson input trace had 240 observations, 239 fully valid
  snapshots, 239 tracking intents, one startup safety hold, and no ordering
  rejections. This proves protocol integration only; synthetic CamState and
  manual inputs are not hardware evidence.
- Verified read-only MKS encoder command `0x31` over `/dev/ttyCH341USB0` at
  38,400 baud for addresses 1/2/3. Added `publish_encoder_camstate.py`, which
  uses only those encoder reads and publishes CamState on `:5558`; it neither
  enables, zeroes, nor commands a motor. A 10-second capture contained 477
  valid encoder-backed gimbal observations out of 478.
- The live capture remains unqualified: no selected target and no fresh manual
  state were present, so every intent correctly held with `safety_invalid`.
  The RPi manual endpoint is PULL-only, so the Jetson server now has a
  trace-only manual-state PUB mirror on `:5563`. This changes no control or
  authority path.
- Legacy `ControlLoop` sidecar runs and the inference-server/model work are
  transport/perception smoke tests only. They must not be described as
  redesigned-controller parity or acceptance results. No gimbal bridge or
  redesigned command authority was enabled.

### 2026-09-07 — Hardware-readiness recovery and live fail-safe baseline

- Reconciled the development checkout with its safety tests before touching
  live hardware. Restored MKS speed dithering and representable-rate reporting,
  an absolute RS485 receive deadline, pre-write monotonic timing, serial reply
  timing, and emergency-first arbitration. Emergency F7, critical zero-speed
  F6, and F3-disable writes now bypass reply waits/retries; queued motion/enable
  writes are discarded when an emergency is pending; ordinary overrides are
  clamped to a 20-ms transaction budget. The focused development-host suite
  passed: `25 passed`.
- Restored the committed gimbal-bridge encoder timing path from `c15e413` and
  added a trace-only manual-state PUB mirror at
  `net.zmq_manual_state_trace` (`:5563`). The mirror changes no authority or
  command routing.
- On the Jetson, confirmed that the encoder-only publisher retained exclusive
  ownership of `/dev/ttyCH341USB0` at 38,400 baud. The available deployed
  controller and serial-timing tests passed: `57 passed`. No second process
  opened the adapter.
- Diagnosed the inference server as stalled before pipeline startup: the
  `shadow_yolo26s_best_current_736.yaml` overlay selected `source: sim`, which
  required an absent PC sync peer and repeatedly restarted the required sync
  round. A first restart also exposed that service PATH omitted the installed
  `/usr/local/cuda/bin/nvcc`.
- Relaunched with explicit CUDA PATH, `--source-override webcam`, and
  `--config-sync-timeout=0`. The CSI camera enumerated, the 1280x720/60 sensor
  mode fed the configured 1920x1080/30 processing path, TensorRT loaded, and
  endpoints `:5555`, `:5556`, `:5557`, `:5559`, and `:5563` bound. Logs show
  the inference/control loop advancing at approximately 29 FPS with zero-rate
  hold commands.
- Recorded passive shadow-only artifacts
  `logs/control_protocol_hardware_preflight_20260907.jsonl` (470 observations)
  and `logs/control_protocol_hardware_live_20260907.jsonl` (483 observations).
  The live trace had 482 valid encoder-backed observations, zero decode errors,
  and `physical_control_disabled: true`.
- The live trace is intentionally **not qualified**: no selectable target was
  visible (`target_valid=0`) and no fresh Raspberry Pi safety/manual state
  reached the server (`safety_valid=0`, `auto_allowed=0`). All 483 shadow
  intents correctly held with `safety_invalid`.

Safety boundary and next operator prerequisites:

1. Restore key access to `192.168.0.3`, start/verify the real Pi manual-state
   producer, and exercise normal, manual-takeover, and emergency transitions
   while recording through `:5563`.
2. Place a supported person/drone target in view and rerun the passive
   three-input trace until target, encoder, and safety validity satisfy the
   capture qualifier.
3. Resolve the documented pitch command/encoder sign and central travel
   reference before further pitch excitation. Do not run a gimbal bridge,
   serial service, baud soak, or trajectory concurrently with the encoder-only
   publisher.
4. Run shadow parity and set pass/fail thresholds from the qualified trace
   before granting the redesigned controller physical command authority.

No gimbal bridge or serial command service was started, no motor enable/zero/
motion command was issued, and no redesigned intent was connected to hardware.

### 2026-09-08 - Raspberry Pi recovery and unloaded pitch-sign probe

- Replaced only the stale development-host entries for `192.168.0.3` and
  accepted replacement ED25519 host fingerprint
  `SHA256:e37LTimbmQfL6mHSAQUumSIaLn2h8U4k09xSlPNjmA0`. Installed the
  development public key (fingerprint
  `SHA256:ZHEIDRd3w0m5uwYKzlmMgjOeMwNmpuOHXmXB5YfeGQw`) and verified
  passwordless access to `idcs@192.168.0.3` (`idcs-pi`).
- Created a Pi-local `.venv` with system site packages and installed only the
  missing declared runtime dependencies, `pydantic` and `pyzmq`. Fixed
  `rpi.runtime_control --config-sync-timeout=0` to implement the documented
  local-config bypass. The focused development test passed (`3 passed`), and
  the isolated Pi regression case passed. This avoided synchronizing the
  Jetson's older GPIO map over the Pi panel map.
- A bounded eight-second Pi hardware smoke run read stable PCF8591 values near
  `(120, 127)`, resolved the intended GPIO layout, and published normal state
  with `active=false`, `emergency=false`, and command input enabled. The
  real producer now runs as `idcs-rpi-runtime-control.service`.
- Passive artifact
  `logs/control_protocol_hardware_manual_baseline_20260908.jsonl` contains
  480 observations with zero decode errors and
  `physical_control_disabled: true`; 478 samples had fresh Pi safety state
  and automatic authority. The capture remains unqualified only because no
  supported target was visible.
- A software-only Pi-to-Jetson transition probe exercised normal, manual,
  normal, emergency, and recovery states. The Jetson server log recorded
  `auto -> manual -> auto` plus emergency entry/release. Because the real
  20-Hz Pi feed was concurrently authoritative, the passive transition trace
  did not retain those short states and is diagnostic evidence only.
- With the gimbal unloaded, stopped encoder publisher PID 2297387 and confirmed
  exclusive access before one direct address-2 probe. A `-0.2 rad/s`
  command for 0.5 s changed raw encoder angle from `-0.000767 rad`
  (count -2) to `+0.053306 rad` (count 139), so raw encoder response is
  opposite the commanded sign. The motor reported stopped after an additional
  explicit F6 zero. This probes motor A only; it does not validate the complete
  dual-motor pitch-axis convention.
- Restored encoder-only telemetry as `idcs-encoder-camstate.service`; it is
  again the sole owner of `/dev/ttyCH341USB0`. The inference server and Pi
  producer remain active. No serial command service or gimbal bridge remains
  running, and redesigned physical command authority remains disabled.

### 2026-09-08 - Timed-F6 system identification and plant verification

- The local MKS RS485 v1.0.9 manual identifies timed F6 speed commands and
  heartbeat command 0x98. Hardware query 0x40 reported calibrated firmware
  v1.0.8 on all three motors: address 1 is S57D RS485 and addresses 2/3 are
  S42D RS485. Timed F6 is supported; heartbeat protection was added after this
  firmware, so no persistent 0x98 configuration was written.
- A one-shot 1 RPM yaw probe with a 200 ms F6 runtime acknowledged in 7.16 ms,
  began decelerating near 200 ms, and reported stopped at 229.2 ms. Three
  300 ms commands refreshed at 100 ms intervals extended the stop to 514 ms,
  confirming that a newer timed F6 replaces/extends the active timer.
- Repeated 300/100 ms timed-F6 chirp and sine captures were transport-clean but
  showed materially noisier velocity than legacy F6. They are retained as
  diagnostic artifacts and their fitted model was rejected for control use.
- The accepted training capture
  `logs/controller_sysid_step_timed_unloaded_20260908.csv` uses balanced
  +/- one-shot 0.5 s steps at nominal 0.2/0.4 rad/s (1/3 RPM quantized), two
  repeats per direction and axis. All 432 nonzero payloads contain runtime
  `00000032`. It recorded 1,296 valid encoder samples with zero limits,
  drops, missing/malformed/stale replies, or settle timeouts.
- Independent interpolation capture
  `logs/controller_sysid_step_timed_unloaded_20260908_validation.csv` uses
  balanced +/- 0.7 s steps at nominal 0.3 rad/s (2 RPM quantized), two repeats
  per direction and axis. All 300 nonzero payloads contain runtime
  `00000046`. It recorded 704 valid samples with zero limits or transport
  failures. Net displacement was below 0.00154 rad in both captures.
- Automatic yaw discrete-model selection was rejected after external
  validation. The frozen externally selected continuous-derivative report is
  `artifacts/gimbal_fit/controller_sysid_step_timed_unloaded_20260908/fit_report_external_selected.json`.
  Yaw: a_u=28.398995, a_f=28.980305, bias=-0.002962, tau=34.51 ms,
  DC gain=0.97994. Pitch: a_u=25.492311, a_f=26.233458, bias=-0.005512,
  tau=38.12 ms, DC gain=0.97175.
- Independent 2 RPM validation is qualified for transport and limits. Yaw
  omega/angle RMSE is 0.01545 rad/s and 0.00433 rad; pitch is 0.02181 rad/s
  and 0.00517 rad. Both beat the prior legacy model on the same capture.
  Live control configuration was intentionally not changed.
- Reconciled the development-host acquisition/fitting tools with the exact
  Jetson-side versions used for the captures. The focused suite passes 22
  tests plus 9 subtests, and development-host validation reproduces
  `step_validation_external_selected_report.json` byte-for-byte.
- Final direct status checks reported all three motors stopped before and after
  explicit F6-zero plus F7 cleanup. `idcs-encoder-camstate.service` is active
  and is the sole owner of `/dev/ttyCH341USB0`.

### 2026-09-08 - Passive three-input shadow capture and qualification hardening

- Recorded a 30-second, 50-Hz passive trace from live selected-detection,
  encoder CamState, and real Pi manual-state endpoints. It contained 1,439
  observations with zero decode errors and retained
  `physical_control_disabled: true`; 1,438 gimbal and 1,436 automatic-safety
  snapshots were valid, but no supported target was selected.
- Found that `validate_control_capture.py --require-auto` incorrectly used
  only the automatic-authority count and could qualify a targetless capture.
  It now evaluates the per-observation intersection of target, gimbal, safety,
  and automatic authority. Added explicit complete/tracking-ready counts and
  a regression case for targetless automatic-authority input.
- Extended the passive recorder with a final scheduler-health record and added
  an opt-in qualification gate for missing summaries, decode errors, and
  missed periods. The focused observation/policy/replay/scheduler suite passed
  14 tests.
- A fresh 20-second capture,
  `logs/control_protocol_hardware_three_input_scheduler_20260908.jsonl`,
  recorded 963 observations, zero decode errors, zero missed periods, 0.78-ms
  mean deadline lateness, and 3.65-ms maximum lateness. Encoder and automatic
  safety were fresh for 962 observations. SHA-256 is
  `5af53575319a88d086ebf2e400327410c51ba1626f370aad63f7e76702ef5cd5`.
- Qualification now correctly fails only because target validity is zero. No
  parity comparison or physical authority is permitted until a real supported
  target is visible for a qualifying fraction of the trace. The encoder
  publisher remained the sole serial owner; no bridge or serial command
  service was started and no motion command was emitted.

### 2026-09-09 - Structural DeepStream and perception V2 migration

- Added a controlled verification policy and versioned synthetic perception
  source. Tracker, selector, controller, scheduling, and transport tests now
  use schema-valid guaranteed detections/tracks instead of depending on a
  learned detector recognizing rendered targets. Commit: `fefd944`.
- Added a passive DeepStream migration foundation, a reproducible gimbal plant
  analysis workbench, and reproducible training/simulation tools. These remain
  control-free development infrastructure. Commits: `685d7f1`, `07f6155`,
  and `582a0e1`.
- Replaced mutable cross-module configuration merging with immutable recursive
  configuration bundles, duplicate-key rejection, source hashes, and a resolved
  digest. Commit: `7219b62`.
- Introduced strict `PerceptionSnapshotV2` contracts separating raw detections,
  tracker identities, selector assessments, and selection decisions. Added a
  deterministic synthetic scenario covering presence, absence, occlusion,
  identity change, delay, duplication, drops, staleness, and out-of-order
  delivery. Commits: `bae4d4a` and `ea07f9a`.
- Separated the shared DeepStream pipeline from its verification CLI and made
  the runtime config-only check avoid socket or GStreamer construction.
  DeepStream metadata now enters the V2 boundary before any legacy adaptation.
  Commits: `ca5a088`, `fec264b`, and `85a80a0`.
- Migrated the latest-only asynchronous selector to exchange V2 snapshots.
  Decisions explicitly retain their evaluated source frame and identify the
  later frame where they are applied; results are dropped when the NvSORT
  identity is no longer present. Commit: `c695cdf`.
- Removed the DeepStream selector's mutable `DetectionMsg` API. Class
  normalization, known-size ranging, planner input, assessments, and selection
  now remain immutable. The swarm planner exposes a V2 method and contains the
  remaining legacy conversion needed by the independently migrating
  controller. Non-finite legacy diagnostics are translated to absent optional
  V2 fields. Commit: `b0ae6ea`.
- The final focused V2/ranging/config suite passed 35 tests. The complete suite
  at `b0ae6ea` plus the journal-only working change passed 267 tests and had
  four failures. All four were reproduced unchanged against pristine
  pre-migration `HEAD`: two legacy controller rate-limit/lead tests and two
  swarm-planner expectation tests. They are tracked baseline defects, not V2
  regressions.
- `jetson.deepstream.runtime --check` and the verification CLI help path passed
  without constructing sockets, starting GStreamer, loading a camera, or
  granting control authority. No hardware or service state was changed during
  this structural work.

Next structural boundary:

1. Replace the swarm planner V2 adapter's internal `DetectionMsg` materialization
   with immutable planner observations and assessment results.
2. Preserve the legacy controller method as a narrow adapter until the
   controller consumes the new observation protocol.
3. Verify parity with versioned synthetic tracks before any live canary or
   hardware test.

### 2026-09-09 - Immutable planner observation boundary

- Added immutable `PlannerFrameObservation` and `PlannerTrackObservation`
  inputs plus immutable decision/assessment results. The V2 planner path no
  longer imports or materializes `DetectionMsg` or legacy `Box` schemas.
- Both the V2 snapshot method and the legacy controller-facing method now
  delegate to one shared planner implementation. Mutable annotations are
  confined to private working objects and cannot escape the planner boundary.
- Added direct parity coverage using the same versioned synthetic track and
  range assessment against separate immutable and legacy planner instances.
  Their decision and selected diagnostics match exactly.
- Focused planner/perception/protocol tests passed. The complete suite passed
  268 tests with only the same four previously reproduced baseline failures.
  No live transport, camera, model inference, service, serial port, or motor
  was used. Commit: `899bc45`.

Next structural boundary:

1. Move the controller's target-selection input onto immutable planner or
   perception observations while retaining legacy publication at the network
   edge.
2. Add deterministic controller-adapter parity before removing any remaining
   legacy selection mutation.

### 2026-09-09 - V2 display/simulation boundary verification

- Confirmed that the new V2 structure is display/simulation-ready through the
  explicit `detection_msg_from_snapshot` compatibility adapter. DeepStream
  keeps V2 snapshots internally, then emits the existing `DetectionMsg` shape
  at the external transport boundary consumed by `pc.ui` and the simulator.
- The PC simulator's planner-evaluation feedback remains deliberately
  `DetectionMsg`-shaped; there is not yet a V2-native UI or simulator transport.
- Focused display/simulation/shadow acceptance tests passed: 32 passed, 3
  subtests passed, 1 existing GI deprecation warning. No camera, GStreamer
  stream, socket, serial port, motor, or control service was started.
- Readiness status: suitable for a controlled synthetic display/simulation
  canary via the adapter; not yet an end-to-end V2-native display interface.

### 2026-09-13 - Controller observation V2 ingress

- Extended `ControlObservationAssembler` with an immutable
  `update_perception_snapshot()` input. It reads the validated V2 selection and
  track geometry directly and does not mutate the source snapshot.
- Added deterministic parity coverage against the equivalent legacy
  `DetectionMsg` target. Target identity, class, confidence, and bearing error
  match; V2 correctly reports no velocity when the snapshot has no velocity
  field.
- Focused V2/control-observation tests passed: 21 passed. The full suite passed
  269 tests with the same four pre-existing baseline failures; collection also
  requires `PYTHONPATH=.` for the repository's `tools` package.
- This is an ingress boundary only. The live `ControlLoop` and server still
  consume legacy `DetectionMsg`; no control, transport, serial, or hardware
  path was changed.

### 2026-09-13 - Immutable ControlLoop ingress

- Added `ControlLoop.update_control_observation()` as a V2-compatible ingress.
  It consumes the validated immutable `ControlObservation` target directly,
  reconstructs internal pixel coordinates from signed bearing error, and does
  not mutate the observation.
- Added a dry unit test covering the ingress and track identity preservation.
  Focused observation tests passed 5 tests; observation plus controller tests
  passed 52 tests with the same two known controller baseline failures.
- Legacy `update_detection()` remains the network compatibility path. No
  publisher, serial, hardware, or live control service was changed.

### 2026-09-13 - Complete perception V2 pipeline transition

- Audited the preceding controller-ingress work against
  `docs/verification_strategy.md`. The immutable observation assembler is a
  valid V2 boundary; the `ControlLoop` bridge is retained only for the
  simulation-only compatibility sidecar and is not treated as the redesigned
  observation-to-intent controller.
- Made `common.perception` a pure V2 contract/JSON module. All conversion to
  mutable `Box`/`DetectionMsg` now lives in the explicitly named
  `common.perception_compat` and `jetson.deepstream.shadow_compat` modules.
- DeepStream metadata now normalizes directly into V2 objects without
  materializing a legacy box. The pipeline, GPU OSD, async selector, and target
  selection remain V2 through their complete in-process path.
- Added `net.zmq_perception_v2` on port 5564. The runtime publishes lossless
  `PerceptionSnapshotV2` there and independently projects the same snapshot to
  the existing `net.zmq_results` legacy display endpoint. Publication counters
  and passive acceptance require both paths.
- Migrated the simulation-only shadow controller ingress from `DetectionMsg`
  to V2 snapshots via immutable `ControlObservation`, preserving source frame,
  source time, and clock-domain provenance. The existing PC UI and SimCamera
  feedback remain behind the explicit legacy display adapter.
- Migrated both passive control trace recorders, the trace analyzer, and the
  older fixed-rate shadow utility to the V2 snapshot endpoint. The analyzer
  reads nested V2 frame provenance and compares timestamps only within matching
  clock domains.
- Changed the fixed-rate scheduler boundary from `DetectionMsg` to atomic
  `ControlObservation`. The simulation sidecar now handles selected and
  no-selection snapshots and advances at configured `control.loop_hz` rather
  than its former polling-loop rate.
- Added structural tests forbidding legacy perception imports in the shared
  pipeline and metadata adapter, a lossless V2 JSON round trip, dual-output
  transport coverage, provenance checks, and a deterministic
  V2-to-simulation-command test.
- The final focused V2 pipeline suite passed 63 tests, including the transport,
  trace timing, fixed-rate observation, and V2 simulation command boundaries.
  The complete suite passed 282
  tests with the same four previously documented legacy baseline failures and
  12 passing subtests. Runtime and simulation-sidecar `--check` paths
  passed without opening sockets, video, serial, or hardware.

Resulting boundary:

1. The replacement DeepStream perception pipeline is V2-native end to end.
2. In tracked runtime code, `DetectionMsg` is confined to named compatibility
   adapters/outputs, legacy display consumers, and the separate
   `jetson.server` rollback implementation. Controller and trace consumers use
   only the V2 endpoint.
3. Physical controller redesign/cutover remains governed by
   `docs/controller_overhaul_plan.md`; this transition grants no hardware
   command authority.

### 2026-09-13 - V2-native host video pipeline

- Migrated `pc.streamer`, `pc.ui`, `pc.metadata_monitor`, and SimCamera
  planner feedback from the legacy display schema to strict
  `PerceptionSnapshotV2` on `net.zmq_perception_v2`.
- Replaced host startup config synchronization with one immutable recursive
  local load and recorded source/digest provenance. Added non-mutating
  `--check` modes and bounded `--duration-s` runtime options.
- Corrected simulator/header ingress to emit exactly one correlation header
  for every encoded frame. Simulated `CamState` is now the frame header rather
  than an additional message.
- Removed implicit subscriptions to the production control endpoint from both
  streamer and UI. Optional command/debug inputs require explicit CLI
  endpoints and reject `net.zmq_control`.
- Made legacy `net.zmq_results` publication opt-in with
  `deepstream.legacy_display_output`; the passive runtime and acceptance gate
  now require V2 publication by default. GPU OSD and RTP97 return video remain
  mandatory.
- Retained the qualified CPU sprite renderer for the PC 720p60 detector
  validation profile. OpenGL remains available for visual-only simulation,
  but its current scene did not register with the trained model and therefore
  cannot serve as the controlled detector canary.
- Focused deterministic checks passed 47 tests plus 3 subtests. All streamer,
  UI, and DeepStream `--check` paths resolved the expected 720p60, ports 5555,
  5564, 5000, and 5002 without opening sockets. The complete suite passed 283
  tests and 12 subtests with the same four documented baseline failures (two
  legacy controller and two swarm-planner expectations).

Live validation result:

- Deployed commit `d94afc7` as branch `v2-video-d94afc7` in the isolated clean
  Jetson worktree `/home/idcs/Desktop/project/IDCS-v2-video-d94afc7`. The dirty
  legacy/hardware checkout remained unchanged.
- The first OpenGL run proved transport and performance (2,992 V2 snapshots,
  zero invalid/non-monotonic headers, 59.829 steady Jetson FPS, and 3,004
  encoded return buffers) but correctly failed the detector-specific goal:
  the OpenGL 3D person mesh produced no model registration.
- A dynamic CPU-sprite run restored the qualified target and produced 765
  person objects, five NvSORT identities, and 321 applied selections. Running
  rendering and display simultaneously reduced host throughput, so the
  validation profile now freezes one qualified synthetic scene frame while
  keeping unique headers and the complete RTP/inference/tracking/selection/UI
  pipeline live at 60 Hz. This mode is scoped to the canary profile.
- The final frozen-target run delivered approximately 59.6 host FPS and
  61.153 steady Jetson pipeline FPS. DeepStream processed 767 frames, detected
  344 person objects, retained one NvSORT identity, applied 213 selections,
  published 754 native V2 snapshots, and encoded 766 RTP97 H.264 buffers. It
  published zero legacy records and constructed no control path.
- The PC V2 receiver accepted 753 snapshots with zero invalid records, zero
  non-monotonic frame IDs, and zero non-monotonic source timestamps. It saw
  331 tracked-person observations on one identity and 213 selections.
- The on-screen V2 UI used NVDEC, decoded 645 return-video frames, consumed 507
  V2 metadata records, and ended with one displayed tracked object. An X11
  `Detections` window was present throughout the bounded check. The formal
  passive-video acceptance evaluator returned zero failures and zero warnings
  at the 55-FPS floor.

The full simulator -> RTP96 -> DeepStream detector -> NvSORT -> V2 selector ->
V2 PUB -> GPU OSD/RTP97 -> NVDEC host UI path is therefore accepted for
control-free display operation. Physical controller/hardware authority remains
out of scope and disabled.

### 2026-09-14 - Varied rendered-simulator detector qualification

- Replaced reliance on a single frozen canary with a deterministic 1,350-frame
  qualification replay. Each class has nine positive cases spanning three
  distances, three lateral positions, and three background arrangements; each
  case lasts 45 frames and is preceded by a 30-frame blank negative control.
  Expected boxes are derived directly from target-versus-blank simulator
  renders, not hand-entered coordinates.
- Added paced file replay to `pc.streamer` and a strict analyzer that accepts
  both raw detector shadow records and authoritative `PerceptionSnapshotV2`.
  It reports per-case IoU/recall, class confusion, blank false positives,
  coverage, invalid messages, and non-monotonic frame IDs. Detector-only
  qualification disables selection and never creates control or hardware paths.
- The first pass exposed a deployment-lineage error: the nvinfer profile still
  loaded the older August 30 `yolo26s_drone_person_best_1_raw.engine`, not the
  requested `small_736.engine`. Its 0/405 rendered-drone result is retained as
  diagnostic evidence but is invalid as a qualification of `small_736`.
  SHA-256 verification showed that the training run's `weights/best.pt`
  exactly matches packaged `yolo26s_dataset2_e100_736.pt`, and that the Jetson
  `small_736.engine` exactly matches `yolo26s_dataset2_e100_736_raw.engine`.
- The corrected raw `small_736` pass processed all 1,350 frames at 60.150
  steady FPS. It detected people in eight of nine distinct billboard views
  (360/405 frames, 88.9% recall) and drones in five of nine views (225/405
  frames, 55.6% recall), with zero detections in all 540 blank frames and no
  cross-class confusion. All three 8 m drone views and two of three 5 m views
  passed; the three very-near/high-in-frame views and right-side 5 m view did
  not. The sweep uses CPU-rendered camera-facing PNG billboards for both
  classes; OpenGL separately substitutes `person.obj` and `drone.stl` meshes.
- The corrected networked V2/NvSORT/GPU-OSD/RTP-return pass received all 18
  positive cases, published 1,320 native V2 snapshots with zero invalid
  headers, zero non-monotonic drops, and zero legacy records, ran at 60.916
  steady pipeline FPS, and encoded 1,335 return-video buffers. NvSORT emitted
  106 person and six drone tracked observations; the deliberately
  discontinuous blank/teleport transitions make this a reacquisition stress
  result, not a raw-model recall measurement. Tracker continuity remains a
  separate smooth-motion qualification target.
- The persistent 60 Hz display canary no longer freezes the arbitrary first
  frame of the simulator's default moving scene. Its config now names the
  exact person billboard, pose, and background from a passing `small_736` plus
  NvSORT sweep case. After resetting frame-header correlation, a five-second
  live probe received 299/299 valid snapshots with the same person track and
  an applied selection in every snapshot.
- The analyzer unit tests passed 2/2. The complete repository suite passed 285
  tests and 12 subtests with the same four documented legacy baseline failures
  (two controller expectations and two swarm-planner expectations).

Qualification decision: the video transport and V2 publication contracts pass.
The correct `small_736` model demonstrably recognizes both billboard classes,
but does not pass the default 80% aggregate recall gate for the tested drone
views. Tracker continuity must be measured separately with a smooth-motion
ground-truth replay rather than this detector variation sweep.

Follow-up inference-boundary diagnosis:

- PyTorch and ONNX agree on the exact H.264 near-center drone frame at 0.713
  and 0.783 confidence respectively. Direct execution of the stripped
  TensorRT engine on an explicitly normalized, black-letterboxed RGB tensor
  also produces class 0 at 0.398, above the 0.30 nvinfer threshold. The same
  frame is absent only through the nvinfer video-input path. The remaining
  discrepancy is therefore in DeepStream preprocessing/input integration,
  not the dataset checkpoint, ONNX graph, TensorRT engine output, custom
  parser layout, or billboard renderer.
- Black instead of Ultralytics-gray letterbox padding reduces that case's
  checkpoint confidence from 0.783 to 0.396 but does not push it below the
  configured gate. A channel-swap experiment also does not reproduce the full
  DeepStream case pattern.
- Disabling aspect preservation is rejected: it improves raw DeepStream drone
  recall to 360/405 (eight of nine views) but collapses person recall to 0/405
  because 16:9 content is vertically stretched into the square network input.
  Production remains aspect preserving pending exact nvinfer tensor capture
  or an embedded/prevalidated preprocessing implementation.
- Updated the no-argument DeepStream preflight to validate `small_736.engine`
  instead of silently checking the obsolete `best_1` engine.

### 2026-09-14 - Plant-model qualification gate for controller redesign

The controller work is now explicitly gated in this order:

1. qualify a saved plant model on an independent hardware capture;
2. search and validate a basic PID baseline in offline simulation;
3. verify or replace the Kalman/feedforward estimator against the same
   scenarios; and
4. add estimator/feedforward only after the raw PID baseline is preserved for
   an A/B comparison.

Plant acquisition and tooling corrections:

- Reclassified the earlier unloaded capture as low-range evidence only.  Its
  archived nonzero F6 payloads contain only speed and acceleration bytes, so
  the previous journal statement that they contained a `00000032` run timer
  was incorrect.  The MKS SERVO42/57D RS485 V1.0.9 manual, page 76, confirms
  that timed F6 mode appends a four-byte big-endian runtime in 10 ms units.
- Added manual-backed timed F6 sweep commands with a shorter refresh interval,
  while retaining ordinary three-byte F6 for the final zero command.  A 300 ms
  canary emitted `00010A0000001E` and completed with no limits, missing replies,
  or dropped commands before the full sweeps were allowed.
- Found that acquisition had labeled samples with ZMQ publication/receipt time
  rather than the actual serial boundary.  The serial service now reports both
  speed-command and encoder-query wire monotonic timestamps plus encoder reply
  time.  The corrected canary measured about 6 ms wire-to-reply latency and no
  missing speed-wire timestamps.
- Recollected a bidirectional training sweep at encoded rates 0.209, 0.419,
  and 0.524 rad/s (1,620 samples) and a separate validation sweep at 0.314 and
  0.524 rad/s (848 samples).  Both completed with zero limit blocks, dropped
  queries, missing replies, or missing speed-wire timestamps.
- Fixed the deterministic group split so every repeated command magnitude is
  represented in both internal partitions.  The old sorted split could place
  every high-rate group in the holdout set and silently fit only low-rate data.
- Replaced the former transport-only fit acceptance with explicit independent
  accuracy gates: at least 200 samples per axis, at least 0.45 rad/s command
  coverage in fit and validation data, omega RMSE at most 0.05 rad/s, theta
  RMSE at most 0.01 rad, and direction bias at most 0.02 rad/s.
- Made frozen-fit validation use the exact selected discrete coefficients.
  Previously a selected 6 ms yaw discrete model was evaluated by an unstable
  continuous Euler step.  Also made the discrete position transition honor the
  acquisition definition: measured omega is a backward encoder difference, so
  `theta[k] = theta[k-1] + dt*omega[k]`.

Qualification result:

- Both axes selected a discrete first-order asymmetric rate model with zero
  resolved delay on the 5 ms search grid.  The unresolved sub-sample delay is
  bounded by the acquisition cadence; it is not a claim of zero physical
  latency.
- On the untouched validation sweep, yaw achieved 0.02413 rad/s omega RMSE,
  0.00520 rad theta RMSE, and 0.00362 rad/s worst direction bias.  Pitch
  achieved 0.03275 rad/s omega RMSE, 0.00614 rad theta RMSE, and 0.00328 rad/s
  worst direction bias.  Both covered 0.524 rad/s and passed every gate.
- The qualified evidence is
  `artifacts/gimbal_fit/controller_sysid_pid_range_wire_20260914/fit_report.json`
  plus `independent_validation_report.json`, sourced from the corresponding
  `controller_sysid_pid_range_wire_{train,validation}_20260914` logs.
- Focused fitting, validation, sweep-safety, and serial-timing tests passed 36
  tests plus nine subtests; the final fit/validation subset passed 14 tests plus
  two subtests.

Decision: the saved unloaded plant is qualified for bounded offline PID design
over the tested command range.  It is not yet a loaded-model or hardware-live
controller qualification.  PID gain search may proceed; Kalman/feedforward
work remains blocked until a raw PID simulation baseline is recorded.

### 2026-09-14 - Raw PID and LOS Kalman/feedforward offline qualification

Raw PID baseline:

- Added `tools/offline_pid_sim.py`, which refuses an unqualified or mismatched
  fit/validation pair and converts the selected asymmetric discrete model to a
  stable continuous equivalent for exact 50 Hz propagation.  The simulation
  applies the production 0.5 rad/s rate cap, 3.5 rad/s² slew cap, derivative on
  measured gimbal rate, and conditional integral anti-windup.
- Searched 462 gain tuples per axis on positive/negative 0.10/0.25 rad steps
  and a reversal trajectory, then evaluated the winner on unseen 0.15/-0.20
  rad steps, sine motion, and piecewise motion.  Selection never used the
  holdout scores.
- Selected yaw `Kp=8, Ki=0, Kd=0.1` and pitch `Kp=6, Ki=0, Kd=0`.  Unseen
  steps settled within 0.66 s yaw and 0.68 s pitch, with effectively zero
  overshoot and final error below 0.00015 rad.  Held-out moving RMS was
  0.0145/0.0235 rad for yaw sine/piecewise and 0.0179/0.0290 rad for pitch.
- Both axes passed explicit holdout gates: step final error <=0.005 rad,
  overshoot <=0.01 rad, settle <=1.0 s, moving RMS <=0.03 rad, and moving
  maximum error <=0.06 rad.  The versioned report, every scenario trace, gain
  table, and plots are under
  `artifacts/controller_sim/pid_baseline_wire_20260914/`.

Estimator audit and rebuild:

- Rejected the earlier estimator benchmark as controller-design evidence.  It
  used the hard-coded synthetic plant `omega_dot=-0.2*omega+0.6*u`, not either
  qualified axis.  In addition, native V2 observations currently carry no
  bearing rate, so the existing external-rate feedforward path cannot operate
  on the V2 pipeline.
- Added `jetson.los_kalman.py`: a timestamp-aware two-state absolute target-LOS
  Kalman filter with irregular-time process covariance, innovation gating,
  Joseph covariance update, non-monotonic timestamp rejection, gap and target
  identity reset, query-time prediction, and bounded recovery after two
  consecutive gated measurements.  The latter rejects isolated spikes but
  prevents a real maneuver from locking the filter to an obsolete trajectory.
- Added `tools/offline_los_estimator_sim.py`.  It compares the frozen raw PID
  with Kalman position/rate feedforward using identical deterministic 30 Hz
  measurements, 50 ms delivery latency, 3 mrad noise, 10% dropout, and the
  qualified plant.  Estimator process noise and feedforward gain are selected
  on separate sine, piecewise, and ramp/hold trajectories before the untouched
  holdout is evaluated.
- Selected yaw acceleration spectral density `0.001` and pitch `0.005`, with
  feedforward gain `0.5` on both axes.  Held-out mean RMS error improved 11.6%
  on yaw and 18.2% on pitch versus raw PID.  No scenario regressed over 10%,
  command variation stayed within 1.5x baseline, innovation rejection stayed
  below 25%, and measured estimator update/predict p95 remained below the 1 ms
  gate.  Both axes passed.
- Integrated the rebuilt estimator as an opt-in, still shadow-only mode of
  `ShadowRatePolicy`.  The default compatibility path is unchanged.  The new
  path reconstructs absolute target bearing from camera error and timestamp-
  aligned gimbal pose, deduplicates repeated source frames, predicts to the
  current controller tick, applies selected gimbal-rate damping plus absolute
  LOS rate feedforward, and atomically resets both axes on track/time changes.
- Estimator convergence, spike/reacquisition, ordering, identity reset,
  deterministic A/B, qualification, and policy integration tests pass.  The
  validation report/traces/plots are under
  `artifacts/controller_sim/los_kalman_feedforward_wire_20260914/`.

Decision: the unloaded offline chain now has three accepted gates—plant, raw
PID, and PID plus LOS Kalman/feedforward.  The estimator is not enabled in the
production configuration and no live command authority was added.  Next gate
is deterministic policy replay from V2 observations with these frozen values,
followed by shadow parity and only then bounded hardware verification.

### 2026-09-15 - Frozen controller profile and native-V2 replay gate

- Added `jetson/qualified_controller_profile.py` as the single loader from the
  qualified LOS-estimator report into `ShadowRatePolicyConfig`.  It requires
  the overall and both per-axis qualifications, validates the recorded 50 Hz
  controller/30 Hz vision cadence, preserves the selected PID, Kalman, and
  feedforward values, and rejects nonzero integral gains because the current
  shadow policy intentionally has no integral state.
- Regenerated
  `artifacts/controller_sim/los_kalman_feedforward_wire_20260914/` with the
  controller cadence recorded in the report.  The result remained yaw
  `q=0.001`, pitch `q=0.005`, feedforward gain `0.5` on both axes, and qualified
  holdout improvements of 11.6% yaw and 18.2% pitch.
- Extended `tools/replay_control_protocol_trace.py` with the explicit
  `--qualified-controller-report` option.  It is valid only with the
  non-actuating `shadow-rate` policy, loads all controller values from the
  passing artifact, and emits the resolved artifact path plus SHA-256 in the
  replay summary for provenance.  The existing explicit-gain replay mode is
  unchanged and its golden test remains exact.
- Added a six-frame native-V2 fixture with varying target error, gimbal pose,
  gimbal rate, measurement age, and complete source-frame provenance.  The
  target intentionally contains no `bearing_rate_rad_s`, exercising the new
  internal LOS estimator rather than the legacy external-rate input.  Two
  independent replays matched the same fixed six-intent golden output exactly;
  all records were accepted, outputs remained bounded by rate/acceleration
  limits, and physical control stayed disabled.
- Focused loader, replay, policy, Kalman, and estimator coverage passed 18
  tests.  The legacy replay fixture still matches byte-for-byte.

Decision: deterministic V2 replay with the frozen qualified controller is now
accepted.  The next controllable gate is time-aligned shadow parity against a
running simulated V2 observation stream, before any command-producing hardware
test.  The Jetson encoder-only publisher was found stopped after a serial write
timeout; no serial or gimbal command service was left active during this gate.

Live fixed-rate shadow qualification:

- Extended the passive `record_control_protocol_trace.py` path to accept the
  same qualified report, require its recorded 50 Hz cadence, and store the
  resolved report path/SHA-256 in trace metadata and the final summary.  It now
  reports tracking, hold, and limited-intent counts while retaining no command
  publisher, serial import, or physical authority.
- Added `publish_control_shadow_fixture.py`, a bounded three-socket source that
  publishes a guaranteed selected native-V2 target moving in both image axes
  at 60 Hz, time-varying synthetic gimbal pose/rate, and an explicit safe
  manual-authority state.  This deliberately isolates controller behavior from
  detector/model effectiveness; V2 observations contain no external target
  bearing rate.
- Added an independent trace validator.  It reloads the qualified artifact into
  a fresh policy, reproduces every recorded intent, checks exact equality,
  source provenance on every tracking decision, target-error variation,
  controller bounds, scheduler health, report hash, and the explicit
  physical-control-disabled marker.
- The preserved 3.5 s bounded socket/scheduler run recorded 169 observations
  and 169 intents.  All 169 independently replayed intents matched exactly;
  149 were tracking decisions and all 149 carried complete V2 source
  provenance.  The
  remaining 20 were correct target-invalid holds after the bounded publisher
  stopped.  There were zero decode errors, zero missed 50 Hz periods, 2.314 ms
  maximum deadline lateness, 0.723 rad yaw-error span, 0.222 rad pitch-error
  span, and no external bearing-rate observations.  Both command axes remained
  at or below the frozen 0.5 rad/s limit.  The validator returned qualified.

Decision: the redesigned qualified observation-to-intent path now passes its
first live fixed-rate shadow gate with a controlled moving target.  This is
self-parity of the redesign, not yet the item-13 legacy-versus-redesign parity
comparison and not hardware qualification.  The next gate is to preserve the
same evidence from a real selected V2 stream plus read-only encoder and real
manual state, then evaluate legacy/redesign decisions from identical snapshots.

### 2026-09-16 - Persistent moving-simulator V2 tracking display

- Added `configs/deepstream_pc_moving_tracking.yaml`, a control-free 720p60
  CPU-sprite profile.  A person billboard follows a bounded 0.25 m/s path near
  the previously qualified `[2, -6]` view.  `freeze_frame` is disabled, no
  simulator-control endpoint is configured, and the physical serial path is
  absent.
- After the host/Jetson package upgrade, the September 14 DeepStream process
  remained alive but its health timestamp was stale.  Restarted only the
  passive runtime from the isolated `IDCS-v2-video-5f80885` worktree.  It
  loaded the `small_736` TensorRT engine, NvSORT, target selection, GPU OSD,
  native V2 publication, and RTP97 return video successfully.
- A bounded 15 s moving-target canary delivered 849 valid V2 snapshots, 818
  person tracker observations, one stable NvSORT identity, and 773 applied
  selections.  There were zero invalid records, zero nonmonotonic source or
  frame timestamps, and zero selected-track changes.  The tracked box moved
  from normalized x about 0.325 to 0.275 during the sample, confirming actual
  image-plane motion rather than a repeated frame.  Host NVENC streaming held
  about 59.6 FPS.
- Updated the launch environment to use the active Mutter Xwayland authority
  created by the upgraded desktop session.  The host UI then opened on the
  desktop with NVDEC and consumed both return video and V2 metadata.  During
  the persistent run it reported one object, one track, selected ID 0, and
  continuously increasing decoded/metadata counters.
- A separate five-second live audit of the persistent run received 298 V2
  snapshots and 293 tracker observations on the same selected identity, with
  zero invalid records, frame gaps, nonmonotonic timestamps, or selection
  changes.

Decision: the simulator -> RTP96 -> small_736 -> NvSORT -> V2 selection -> GPU
OSD/RTP97 -> host NVDEC UI path is running persistently with a genuinely moving
target and stable tracking.  Host streamer/UI and the Jetson runtime are
control-free; no gimbal, serial, controller, or hardware authority was started.

### 2026-09-16 - Qualified gray-box simulation camera integration

- Replaced the simulator camera's ideal-only rate integration with an opt-in
  `qualified_gray_box` path while preserving `ideal` as the compatibility
  default.  The stateful plant applies fitted asymmetric positive/negative
  gains, disturbance, variable integration intervals, and command delay, and
  reports realized pose/rate rather than echoing the requested rate.
- Extracted the plant realization and frozen-fit loader from
  `tools/offline_pid_sim.py` into `common/gimbal/gray_box.py`, so offline PID,
  estimator, and live camera simulation now use one implementation.  Runtime
  loading fails closed unless the independent validation report qualifies both
  axes, names the supported selected model, and references the supplied fit.
  External `CamState` updates reset the plant state and delay history; tilt
  saturation also prevents simulated outward velocity from accumulating at a
  limit.
- Enabled the model in `configs/deepstream_pc_moving_tracking.yaml` using the
  independently accepted September 14 fit and validation artifacts.  The
  streamer logs resolved plant provenance at startup and publishes the plant's
  realized rates in simulated camera headers.  Plant state advances only when
  an explicit simulator-control socket is attached; without one, the passive
  video profile holds camera pose instead of interpreting socket absence as a
  zero-rate motor command and accumulating the fitted zero-command bias.  No
  `--sim-control-sub` is configured in this persistent display profile, so it
  remains control-free.
- Added deterministic coverage for directional gain, delay, realized state,
  external-pose reset, and repository artifact qualification.  The focused
  camera/offline PID set passed 30 tests plus 3 subtests; downstream estimator,
  replay, and trace-validation coverage passed 7 tests.  The full repository
  run passed 321 tests and 12 subtests; four unrelated existing controller and
  swarm-planner expectation failures remained in untouched files.
- A controlled 60 Hz step using the real qualified artifacts distinguished the
  plant from the ideal integrator on the first frame: for commands of yaw
  `+0.5` and pitch `-0.3` rad/s, the qualified camera realized `+0.4699` and
  `-0.1310` rad/s versus immediate ideal rates of `+0.5` and `-0.3`.  After one
  second it reached `+0.5038` and `-0.2966` rad/s, then decayed under zero
  command to the fitted near-zero bias.  Evidence is in
  `artifacts/deepstream/graybox_camera_20260916/plant_runtime_validation_report.json`.
- The Jetson working checkout was found stale and heavily dirty; its runtime
  lacked the V2 pipeline module and bound legacy result port 5556.  It was not
  modified.  The host-tested `common`, `jetson`, and `configs` trees were copied
  to an isolated `/tmp/idcs_v2_overlay`, verified with Python safe-path mode,
  and launched from there while continuing to use the Jetson checkout only for
  existing TensorRT assets.  The resulting runtime owns ports 5555 and 5564,
  loaded the `small_736` engine, and restored native V2 metadata to the UI.
- The persistent host streamer is running at about 59.6 FPS with logged
  qualified-fit provenance.  A separate 10 s audit received 597 consecutive
  V2 snapshots: all 597 carried person track 0 and the same selection, with
  zero invalid records, frame gaps, nonmonotonic frame/time values, or target
  changes.  The box moved across normalized spans of about 0.088 in x and
  0.030 in y.  The raw audit and report are preserved under
  `artifacts/deepstream/graybox_camera_20260916/`.
- Extended passive observation exposed the fitted pitch bias accumulating when
  no simulator actuator was attached, eventually moving the target out of the
  field of view.  The streamer now advances plant state only when an explicit
  `--sim-control-sub` exists; a passive display holds its pose.  This preserves
  the qualified disturbance model for controller experiments without treating
  an absent command transport as a continuous zero-rate motor command.
- The restart also confirmed that header-correlation generations must be
  ordered: starting a fresh correlator on an old streamer and then resetting
  the streamer frame counter correctly causes subsequent headers to be rejected
  as nonmonotonic.  The accepted sequence is to keep/start the desired streamer
  generation and then start a fresh DeepStream correlator.  With that ordering
  and passive pose hold, the final 5 s audit received 298 snapshots, all with
  selected person track 0, and again had zero gaps, invalid records,
  nonmonotonic values, or selection changes.  The final report is
  `artifacts/deepstream/graybox_camera_20260916/final_pose_hold_audit_report.json`.

Decision: the live simulation camera now uses the independently qualified
gray-box hardware plant and the full moving-target detection/tracking/UI path is
healthy.  Dynamic plant response has been verified with a deterministic local
step; the persistent video run remains passive.  The next controller gate can
attach only an explicit non-production simulator endpoint and evaluate the
qualified PID against this same plant before any hardware command authority is
introduced.

### 2026-09-16 - V2 closed-loop moving-target simulation qualification

- Added `tools/run_sim_tracking_controller.py`, a host-only V2 controller
  sidecar that consumes native `PerceptionSnapshotV2` and the simulator's
  realized `CamState`, builds the canonical `ControlObservation`, and runs the
  frozen qualified PID plus LOS Kalman/feedforward policy at its qualified
  50 Hz cadence.  It adapts the resulting `ControlIntent` to `ControlCmd` only
  for the simulator.  The tool imports no serial/gimbal driver, requires an
  explicit `--enable-sim-control`, rejects non-loopback command/state endpoints,
  and refuses the production `net.zmq_control` endpoint.
- Extended `pc.streamer` with an explicit loopback-only simulator CamState PUB
  and matching loopback-only simulator command SUB.  These endpoints are legal
  only for `source: sim` and must be distinct.  Passive runs retain pose-hold;
  the qualified gray-box plant advances only when this explicit simulator
  command path is attached.
- Added unit coverage for the loopback safety gate and V2 observation/intent to
  simulator-command adaptation.  The focused plant, camera, observation,
  qualified-profile, policy, and new sidecar set passed 43 tests plus 3
  parameterized subtests.  Both runtime entry points also passed configuration
  checks using the selected fit, independent validation report, and frozen
  controller report.
- Restarted in generation-safe order: stopped the old Jetson correlator, stopped
  the passive streamer, started the simulator controller and controlled
  streamer, then launched a fresh isolated Jetson V2 runtime.  This avoided
  carrying old frame-correlation state across a streamer frame-ID reset.  The
  existing host UI reconnected without restart.
- The first bounded 45 s run deliberately included startup and established the
  command sign: yaw pose moved 0.329 rad, pitch moved 0.026 rad, and mean bearing
  error fell from 0.299 rad over the first 50 valid samples to 0.058 rad over
  the last 50.  Its target-invalid holds are dominated by the interval before
  the fresh detector became ready, so it is preserved as startup evidence and
  not used as the steady-state acceptance result.
- A second controlled 30 s run began only after video, detector, V2 publication,
  and UI were stable.  It produced 1,429 tracking commands out of 1,430 total,
  with one initial hold, zero command drops, and zero missed control periods.
  It received 1,784 V2 snapshots and 1,785 realized camera states.  The moving
  target remained selected as track 0 while the gray-box camera moved through
  0.221 rad yaw and 0.051 rad pitch.  Mean bearing-error norm remained bounded
  and improved from 0.0543 to 0.0514 rad despite continued target motion.
  Evidence is under
  `artifacts/deepstream/graybox_closed_loop_20260916/`.
- After bounded acceptance, launched the same controller persistently against
  loopback ports 5571/5572.  Its first live five-second status interval reported
  238 tracking commands out of 239 with zero drops.  The host streamer remained
  near 59.5 FPS, and the UI continued to report one object, one stable track,
  and selected track 0.  Hardware control remained disabled throughout.
- Work was interrupted by an unrelated SSH transport fault after the host
  OpenSSH upgrade.  Packet capture showed TCP setup and the client banner
  arriving, but server SSH packets marked DSCP EF (`0xb8`) were not acknowledged.
  Setting `IPQoS none` restored reliable access; no simulation, controller, or
  serial process caused the network failure.

Decision: the V2 video/detection/tracking/UI pipeline now drives the qualified
controller against the independently qualified gray-box plant, and the
simulated camera visibly follows the moving selected target.  The accepted
path is isolated from production control and hardware serial.  Further
controller/estimator changes should be compared against the preserved bounded
trace before any hardware authority is introduced.

### 2026-09-16 - Simulator baseline separated from hardware tuning

- Visual review rejected the preceding hardware-profile controller run despite
  its short bounded report.  The longer 438 s result confirmed the concern:
  mean bearing-error norm increased from 0.0276 rad over its first 50 valid
  samples to 0.0460 rad over its last 50.  The prior section's decision is
  therefore superseded.  Its reports and short trace are retained only as
  rejected evidence under
  `artifacts/deepstream/graybox_closed_loop_20260916/rejected_hardware_profile/`.
- Found an end-to-end camera contract error.  `configs/control.yaml` describes
  the real camera as 135 by 73 degrees, while `SimCamera` rendered at a fixed
  60-degree vertical FOV (91.49 degrees horizontal at 1280 by 720).  A
  14-pixel horizontal error was consequently interpreted as 0.053 rad instead
  of about 0.023 rad, inflating the controller response by roughly 2.35 times.
- Added `configs/control_sim.yaml` as an explicit simulator-only camera and
  controller profile.  `sim.camera.fov_y_deg` is now consumed by the renderer,
  and the simulator controller derives matching horizontal FOV and focal
  lengths from that same value and the active frame aspect.  Startup evidence
  reports 91.4928 by 60 degrees and `fx = fy = 623.538 px`.  The real camera
  configuration remains unchanged.
- Replaced the simulator tool's hardware-qualified PID/Kalman/feedforward
  loader with a conservative simulator baseline: bounded proportional feedback
  at 50 Hz, gains of 3.0 per axis, yaw/pitch rate limits of 0.30/0.20 rad/s,
  and acceleration limits of 1.0/0.8 rad/s squared.  It loads no hardware
  controller report, no LOS Kalman parameters, no feedforward gains, and no
  real-gimbal position limits.  The tool reports
  `hardware_controller_tuning_loaded: false` and retains the loopback-only,
  no-serial safety boundary.
- Added explicit end-to-end simulator gates for acquisition, steady-state
  centering, target retention, command drops, saturation, duration, and actual
  camera movement.  Acquisition is measured separately from steady state so a
  large initial target offset cannot be hidden or incorrectly charged to the
  post-acquisition tracking distribution.  Focused camera/plant/controller
  coverage passed 44 tests plus 3 parameterized subtests.
- The final unchanged-controller 45 s acceptance run acquired and held a
  22-pixel p95 window in 0.91 s.  It issued 2,173 tracking commands out of
  2,176 (99.86 percent), with zero command drops and zero missed periods.
  After the declared five-second acquisition window, tracking error measured
  6.45 px RMS and 9.26 px p95, below the 14/22 px gates.  Rate limiting occurred
  on 1.70 percent of commands, below the five-percent gate, while the camera
  moved through 0.142 rad yaw and 0.174 rad pitch.  The last 50-sample angular
  error averaged 0.00551 rad.  The report qualified with no failures and is
  preserved under `graybox_closed_loop_20260916/sim_baseline/` with its trace.
- Launched the accepted baseline persistently after the bounded run.  Its first
  ten seconds delivered 482 tracking commands out of 483 with zero drops; the
  UI continued to show one person, stable track 0, and an active selection,
  while the streamer held approximately 59.6 FPS.

Decision: the simulator is an integration environment for system operation,
video transport, V2 detection/tracking, UI, and baseline closed-loop behavior.
Its controller settings are independent of real-hardware tuning.  The
gray-box rate model may provide plausible actuator dynamics, but simulator
results must not qualify real PID or estimator gains; those require separate
hardware traces and acceptance.

### 2026-09-16 - Restore the existing simulator/hardware-in-loop selector

- Revisited the earlier architecture after confirming that the mode already
  existed as `sim.use_jetson_cam_state`. It is now the authoritative selector
  instead of adding a competing command-line controller mode. `false` means
  the stable simulated-motion substitute; `true` means hardware-in-loop, where
  the simulated camera follows physical encoder `CamState` and the separately
  authorized tuned controller is responsible for mount motion.
- Added a pure `common.sim_mode` resolver with strict boolean validation and
  explicit `stable_substitute`/`hardware_in_loop` provenance. Streamer
  `--check` now reports both the resolved mode and whether it can move the
  physical mount.
- Removed the legacy stale-CamState fallback from hardware-in-loop behavior.
  Missing or stale encoder telemetry now holds the last physical pose; it can
  no longer silently switch to simulated ControlCmd integration. The streamer
  rejects a simulator command endpoint whenever
  `sim.use_jetson_cam_state: true`, and the baseline simulator controller
  refuses to start in that mode.
- Config-only verification exercised both states without opening video,
  sockets, serial, or motor authority. Stable mode reported
  `moves_physical_mount: false`; hardware-in-loop reported true. Both mixed
  mode checks failed closed with the expected diagnostics. The focused suite
  passed 48 tests plus 3 parameterized subtests.
- The V2 limitation remains explicit: DeepStream perception publishes V2, but
  the live `ControlIntent` to gimbal bridge is still non-actuating and marked
  partial in `docs/controller_overhaul_plan.md`. Therefore the
  hardware-in-loop configuration contract is restored, but live V2 mount
  motion is not yet declared operational and was not started during this work.
- Updated `docs/verification_strategy.md` so detection/camera fidelity and
  motion substitution have separate evidence rules. The simulated camera must
  be measured against real captures for projection, scale, frame/codec path,
  latency, blur/noise/exposure, and occlusion. Real labeled replay remains
  mandatory for detector conclusions. Simulation may exercise an already
  tuned controller in hardware-in-loop, but may never tune or qualify its gains.

Decision: continue using the accepted stable substitute for ordinary simulated
operation. Rebuild the V2 live intent/actuation bridge before re-enabling the
existing hardware-in-loop mode, then validate it with command authority
disabled before any bounded unloaded motion.

### 2026-09-16 - Native OpenGL 3D pipeline qualified on V2

- Added `configs/deepstream_pc_moving_tracking_opengl.yaml` as the explicit
  GPU-rendered counterpart to the CPU moving-target profile. It remains in
  `stable_substitute` mode, keeps simulator control/CamState on loopback, and
  explicitly leaves `sim.use_jetson_cam_state: false`; it cannot command the
  physical mount.
- Confirmed the renderer contract directly. In native mesh mode, `person`
  resolves to `assets/meshes/person.obj` and `drone` resolves to
  `assets/meshes/drone.stl`. A deterministic three-frame capture reported
  `OpenGLRenderer`, cached `person.obj`, and an EGL context whose vendor and
  renderer were `NVIDIA Corporation` and `NVIDIA GeForce GTX 1080 Ti`. The
  retained montage contains the moving shaded 3D person and GPU-rendered
  building, ground, sky, and shadows; no billboard override is active in the
  qualified profile.
- The first full-path attempt correctly rejected the old rendering behavior:
  H.264/RTP and Jetson inference sustained about 59/57 FPS, but the small dark
  mesh produced no reliable target. Daylight procedural lighting restored
  contrast, then deterministic captures exposed two geometry bugs. The mesh
  loader used `trimesh.rezero()` despite promising recentering, placing the
  mesh minimum rather than its centre at the origin, and target transforms
  multiplied by requested height without accounting for native mesh extent.
  Mesh bounds are now centred explicitly. Person targets are uniformly scaled
  from vertical extent and drone targets from horizontal extent, preserving
  model proportions while honoring their semantic size axis.
- The controlled 3D validation target remains a moving `person.obj`, but is
  deliberately placed and sized above DeepStream's 16-pixel minimum object
  dimension across its path. This isolates V2 video/detection/tracking/UI and
  simulated-motion operation from an avoidable synthetic-scene disturbance;
  detector thresholds and controller gains were not changed.
- Focused OpenGL and simulator regression coverage passed 42 tests plus 3
  parameterized subtests. The live host streamer held approximately 59.4 FPS,
  Jetson DeepStream held approximately 57.8 FPS, and the UI displayed one
  detected object, stable NvSORT track 0, and active selection.
- The final unchanged-controller 45 s acceptance run acquired the 22-pixel
  window in 1.31 s and issued 2,145 tracking commands out of 2,187 total
  (98.08 percent). It dropped zero commands and missed zero control periods.
  After warmup, tracking error was 9.80 px RMS and 13.17 px p95, below the
  14/22 px gates. Rate limiting was 2.15 percent, and the simulated camera
  moved through 0.385 rad yaw and 0.192 rad pitch. The report qualified with
  no failures.
- Accepted evidence is under
  `artifacts/deepstream/opengl_mesh_v2_20260916/`: the full acceptance report,
  control trace, and native-mesh montage.

Decision: the host GPU 3D renderer is operational through the complete V2
pipeline—native mesh render, NVENC H.264/RTP, Jetson small_736 inference,
NvSORT tracking, V2 metadata, UI display, and stable simulated camera motion.
This qualifies controlled system integration only; real labeled replay remains
the authority for real-world detector accuracy, and simulator results do not
qualify physical-mount controller tuning.

### 2026-09-16 - Return video reduced to 30 FPS and GPU OSD smearing removed

- Added an independently resolved `video.active_return_profile` to the
  immutable V2 configuration path and selected `720p30`: 1280x720, 30 FPS,
  and 7000 kbit/s. The post-OSD return branch alone is rate-limited; simulator
  input, inference, tracking, and V2 metadata remain on their approximately
  60 FPS path.
- Replaced hard-coded DeepStream return dimensions/rate/bitrate with validated
  runtime arguments. Live health now reports inference and post-OSD return
  rates separately, preventing a configured rate from being mistaken for a
  measured one.
- Reduced the PC return jitter buffer from 120 ms to a configured 20 ms and
  the downstream leaky queue from five frames to one. The display therefore
  consumes the newest available frame rather than accumulating visual-only
  latency. Accepted both historical `pc.monotonic` and canonical
  `pc_monotonic` provenance so the UI end-to-end latency readout works again.
- Direct decoded-frame sampling proved the observed trails were present before
  the X11/OpenCV display stage and affected only OSD text and rectangles. The
  GPU-mode `nvdsosd` element had been fed tracker NV12 surfaces directly. The
  return path now converts NVMM to RGBA before GPU OSD, then converts to NV12
  only for the hardware encoder. Five one-second-spaced direct decoded frames
  and a final live UI capture showed clean moving labels and boxes with no
  retained glyphs, broken edges, or red trails.
- The final live health sample measured the post-OSD return at approximately
  30 FPS while DeepStream inference remained approximately 60 FPS. The
  simulator streamer and loopback-only stable controller stayed running;
  physical motor/serial authority remained disabled throughout.
- Focused V2 runtime and DeepStream pipeline coverage passed 21 tests. Both
  updated processes reached readiness, the UI continued to show the moving 3D
  person, NvSORT track 0, and active selection, and the final on-screen status
  reported a finite end-to-end latency.
- A live follow-up exposed intermittent black flashes after the return-rate
  reduction. The PC UI still derived its 25 ms pull timeout from the 60 FPS
  input profile, shorter than the 30 FPS return period, and explicitly cleared
  the retained frame on each timeout. It now resolves `active_return_profile`
  independently (50 ms pull timeout for `720p30`), retains the newest decoded
  frame between arrivals, and draws local UI state on a fresh copy. The
  expanded focused suite passed 25 tests. Eight live window samples across
  several return periods all retained the scene: mean luminance stayed between
  141.968 and 143.316 with only 2.10-2.15 percent black pixels, so no sampled
  frame was a black fallback.

Decision: retain 720p30 as the visual-only return profile with 20 ms jitter and
newest-frame queuing. Preserve the roughly 60 FPS inference/tracking path and
the RGBA input contract for GPU-mode OSD; simulator display settings remain
independent of any real-mount tuning.

### 2026-09-16 - Native OpenGL drone target qualified in the V2 simulator

- Added `configs/deepstream_pc_moving_drone_opengl.yaml`, loaded after the
  qualified OpenGL profile, to replace only the scene target list with a
  moving 1.2 m native `assets/meshes/drone.stl`. Added the separate
  simulation-only `configs/deepstream_drone_sim_validation.yaml` so drone
  selection can be exercised without weakening the real-target policy or
  enabling a physical control endpoint.
- A pre-test lineage audit found that the live Jetson runtime resolved the
  relative nvinfer profile against its stale repository checkout instead of
  the active V2 overlay. It was therefore still loading the obsolete
  `yolo26s_drone_person_best_1_raw.engine`. Runtime asset resolution now follows
  the active `<root>/configs` tree. The corrected live log loaded
  `/tmp/idcs_v2_overlay/configs/deepstream/nvinfer_yolo26s_736_drone_person_smoke.txt`
  and the distinct dataset2 100-epoch
  `yolo26s_dataset2_e100_736_raw.engine` (SHA-256
  `c9ea7dfcbf8b05002a584cc3b02dd751f922b2a42ecc2e6ef8309e8a12fa9f73`).
- Passive visual verification showed the shaded 3D drone mesh, classified it
  as `drone` at 0.72 confidence, assigned NvSORT track 0, and applied the
  simulation-only rank-1 target selection. The UI return remained clean at
  30 FPS with GPU OSD active.
- The unchanged stable-substitute controller then completed a 58.33 s bounded
  run. It acquired the drone in 2.06 s, issued 2,799 tracking commands out of
  2,821 (99.22 percent), dropped zero commands, and missed zero periods.
  Steady tracking error was 8.91 px RMS and 11.96 px p95, below the 14/22 px
  gates. Rate limiting was 3.12 percent, and the simulated camera moved through
  0.371 rad yaw and 0.352 rad pitch. The simulation-integration acceptance
  report qualified with no failures.
- After the runtime path correction, live DeepStream and return rates measured
  58.74 and 29.76 FPS respectively with one drone, one stable track, and an
  applied selection. Focused runtime/pipeline/UI coverage passed 27 tests.
  Evidence is retained under
  `artifacts/deepstream/opengl_drone_v2_20260916/`.
- The bounded controller was stopped after report finalization. The drone
  streamer, control-free Jetson detector, and UI remain live; all simulated
  motion endpoints are loopback-only and physical motor/serial authority was
  disabled throughout.

Decision: the native drone mesh passes controlled V2 system-integration and
stable simulated-camera tracking. This does not qualify real-world drone
detector accuracy or any physical-mount controller tuning; those remain bound
to representative labeled captures and hardware evidence respectively.

### 2026-09-16 - Stable simulator idle drift isolated

- A persistent drone-tracking launch began with no valid selected target while
  the simulated camera was already displaced. Although the controller emitted
  only zero-rate `target_invalid` commands, pitch continued downward.
- The controller was stopped immediately. Its trace proved zero requested yaw
  and pitch rates while CamState retained a small negative rate. The
  stable-substitute stack was still inheriting the identified hardware
  gray-box plant, whose fitted disturbance term makes zero input a nonzero
  steady-rate condition.
- `configs/control_sim.yaml` now explicitly overrides `sim.plant_model.mode`
  to `ideal`. This keeps ordinary simulated-camera motion deterministic and
  command-following, as required by the simulation/real-control separation.
  Hardware-in-loop profiles must opt into the fitted plant independently.
- Focused simulator coverage passed 32 tests (plus three subtests). After the
  streamer reset and control-free Jetson runtime restart, V2 metadata resumed
  with one drone, one NvSORT track, and selected track 0.
- A bounded 30.03 s closed-loop rerun passed every simulation gate: 0.95 s
  acquisition, 98.90 percent tracking commands, zero command drops and missed
  periods, 9.05 px steady RMS error, 12.20 px steady p95 error, and 2.34
  percent rate limiting. Persistent loopback-only drone tracking was then
  enabled; live status continued to report `tracking`, selected track 0, and
  zero command drops.

Decision: zero command must be an idle equilibrium for the stable simulator.
Do not use the hardware gray-box disturbance model in visual pipeline and
system-operation simulation. The corrected drone simulation stack is approved
to remain active for V2 video-pipeline evaluation only.

### 2026-09-16 - Operational HUD restored on the V2 host display

- Audited the live V2 return against the legacy operator-overlay inventory.
  DeepStream already supplied GPU detector/tracker boxes, selected-target
  colour, labels, and pipeline health, while the host supplied only a compact
  footer. Heading/elevation, aim cues, assessment details, controller state,
  and laser status had not crossed the V2 migration boundary.
- Added a V2-native host HUD that consumes only `PerceptionSnapshotV2`,
  `CamState`, and `ControlCmd`; it does not materialize legacy `DetectionMsg`.
  The operational inventory now includes the camera-centre reticle, heading
  tape, elevation scale, track histories, person cross marks, selected-target
  vector/reticle, range dimension and value, threat/rank cues, controller mode
  and rate commands, laser state/geometry when supplied, telemetry freshness,
  and the existing frame/object/track/selection/latency footer.
- MPC cost-term bars are excluded from the operational HUD. They now require
  the separate explicit `--mpc-overlay` flag in addition to a control socket;
  subscribing to controller state alone cannot enable them.
- A deterministic two-target fixture, guaranteed selection, range/threat/rank
  assessment, CamState, controller command, and laser geometry verified the
  exact rendered inventory and asserted that no MPC element was present. The
  focused HUD/DeepStream suite passed 30 tests.
- Live OpenGL drone validation used loopback CamState and controller telemetry.
  The log repeatedly reported reticle, attitude, tracks/history, selection,
  range, threat, controller, laser-status, and freshness elements with
  `mpc_terms=off`; the UI remained near 30 FPS with one object, one NvSORT
  track, and selected track 0. The simulator honestly reports `laser n/a`
  because its baseline controller publishes no laser geometry. A final visual
  capture is stored as
  `artifacts/deepstream/opengl_drone_v2_20260916/v2_hud_live.png`.

Decision: the V2 display owns operational overlays on the host using typed V2
telemetry. GPU OSD remains responsible for detector/tracker annotations. MPC
term visualization stays an explicit diagnostic, never part of the default
operator display.

### 2026-09-16 - HUD overlap, repetition, and tape-motion audit

- The attitude tapes were not limited by OpenCV or the 30 FPS return. Their
  tick positions were fixed relative to the screen while only the numeric
  labels changed with CamState, which inherently produced stepped motion.
  Heading and elevation ticks are now anchored to fixed world-angle multiples
  and projected from the fractional live yaw/pitch value every UI frame. Two
  deterministic sub-step tests prove that a 0.25 degree pose change translates
  every shared tick continuously and uniformly rather than relabeling a fixed
  slot. Tape lines use OpenCV fixed-point subpixel coordinates with
  anti-aliasing, while current bearing/elevation readouts retain one decimal
  place. The remaining temporal limit is the intentional approximately 30 FPS
  return/display cadence, not a five-degree UI quantizer.
- Removed repeated range, threat, and rank text from the host HUD because the
  GPU target label already owns those facts. The host retains only distinct
  visual semantics: threat-coloured aim reticle, range-dimension mark, and aim
  vector. The separate rank badge was removed.
- Removed the repeated frame number from the bottom footer and named its FPS
  explicitly as return/display FPS. The GPU health banner remains the source
  for inference frame, inference latency, and pipeline FPS; the footer now
  owns objects, tracks, selection, end-to-end latency, and return FPS.
- Removed command age from the controller line because the freshness line
  already reports CamState and command ages. Made the controller panel width
  stable so changing signed rate text cannot leave clipped or residual glyphs.
- Expanded the host authority label from `SIM` to `SIM-ONLY`. This disambiguates
  the active loopback camera controller from the Jetson banner's intentionally
  disabled physical-control path.
- The final live frame has separate non-overlapping health, attitude, target,
  control/freshness, and return-status regions. The focused suite passes 32
  tests, the live inventory remains complete with `mpc_terms=off`, and drone
  track 0 remains selected under loopback-only control.

Decision: tape stepping was an implementation defect, not a UI limitation.
Keep world-anchored tape geometry and single ownership for each textual fact;
use host overlays only for cues that add information beyond the GPU label.

### 2026-09-16 - Laser cue redesignated as parallax indication

- Confirmed that the existing laser fields describe projected image-plane
  geometry only. They do not represent an emitter command, physical output,
  interlock state, or hit confirmation.
- Replaced the operational HUD states `laser ON`, `laser ADJUST`, and
  `laser n/a` with `parallax ALIGNED`, `parallax OFFSET`, and
  `parallax n/a` so the display states exactly what the calculation proves.
- Replaced the solid dot and beam-like line with a diamond aim marker and a
  compensation arrow. Existing wire-field names remain unchanged for schema
  compatibility, but the V2 UI inventory now reports `parallax_status` and
  `parallax_cue`.
- The focused HUD suite passes five tests; the broader V2 HUD/DeepStream
  regression selection passes 28 tests. The live host UI was reloaded on the
  existing 720p30 simulation stream and reports `parallax_status`, one drone,
  one NvSORT track, selected track 0, and `mpc_terms=off` at about 31 FPS.

Decision: present the projection only as a parallax-compensation cue. Do not
imply firing, emitter state, or realistic terminal capability in the UI.

### 2026-09-16 - Default parallax projection and size-consistent drone ranging

- Activated the parallax projection by default in the loopback-only V2
  simulator controller. The current `laser_*` wire names remain for
  compatibility, but they carry only the image-plane parallax cue.
- The projection now loads the mount geometry from configuration. The source
  `laser.offset_m` value `{x: 0.0, y: -0.4, z: 0.0}` becomes
  `[0.0, 0.4, 0.0]` in the internal CV frame; the configured forward direction
  is projected with the simulator camera intrinsics. The control tolerance is
  20 px.
- Selected V2 `known_size:width` assessments supply projection depth. Before a
  valid selection is available, the cue uses the explicit 10 m configured
  fallback and labels that source `config_default`; it never presents the
  fallback as a measured range.
- Restored the native drone mesh to its predetermined ranging width of 0.35 m,
  matching `camera.known_size_ranging.class_sizes_m.drone`. Corrected the
  simulator-only Jetson intrinsics from the real camera's 135-by-73 degree FOV
  to the OpenGL camera's 91.4928445-by-60 degree FOV. Real-camera configuration
  remains unchanged.
- Kept the physical mesh scale fixed and moved only the controlled validation
  path from about 4 m to 2.5-2.9 m depth so the trained detector receives a
  reliably observable target footprint. The target remains moving and range
  continues to vary.
- The combined target-selection, controller, and HUD suite passes 24 tests. A
  final 20 s live sample contained 1,192 V2 snapshots and 968 commands: track
  present 95.39 percent, selection 91.78 percent, tracking commands 91.22
  percent, parallax active 100 percent, and selected known-size range on 91.22
  percent. Estimated range varied from 1.93 to 2.45 m; this remains a detector
  box/known-size estimate rather than simulator ground truth. The live HUD ran
  near 30-35 FPS with one drone, one NvSORT track, selection, range, and the
  parallax cue present.
- Rebuilt the approved temporary Jetson V2 overlay after the prior `/tmp`
  overlay disappeared, and relaunched control-free DeepStream runtime PID
  1076140. The temporary deployment remains ephemeral across cleanup/reboot.

### 2026-09-16 - Parallax point made the controller aim reference

- Corrected the control semantics after operator clarification: the projected
  parallax point is not an independent overlay. `control_sim.yaml` now selects
  `aim_mode: laser_point`, and the bounded simulator policy measures target
  error from the projected aim point rather than the optical centre.
- `ControlCmd.err_uv`, `err_rad`, and the policy observation now share the same
  parallax-relative reference. The target is expected to remain offset from
  camera centre while converging to the diamond aim marker; `parallax ALIGNED`
  means the target-to-marker error is within the configured 20 px tolerance.
- In the final live 20 s trace, 969 commands were observed: parallax active
  100 percent, tracking 98.76 percent, alignment 96.24 percent of tracking
  commands, aim-error RMS 13.38 px, and p95 19.59 px. The target was 117.62 px
  from optical centre on average while the projected aim point was 117.41 px
  from centre, directly confirming off-centre target placement and aim-point
  alignment. Known-size range varied from 1.92 to 2.39 m.

Decision: parallax is both the default UI indication and the simulator
controller's aim reference. Keep rendered target scale equal to the configured
known-size assumption; improve detector/ranging calibration separately rather
than falsifying mesh size.

### 2026-09-16 - Repository-wide V2 structural cutover

- Replaced the partial controller ingress with complete immutable target
  geometry. `ControlTargetObservation` now carries target centre, aim
  reference, pixel error, bearing error, range/provenance, parallax state, and
  alignment. Valid observations cannot omit geometry.
- Added pure `common.aiming` and made both simulator and production control
  use it. The simulator no longer applies a second parallax correction after
  assembly, and the production controller no longer reconstructs image pixels
  from bearing.
- Added `jetson.control_runtime`, a fixed-rate V2 production controller that
  consumes snapshots, CamState, and manual authority. It owns metadata sockets
  only, requires `--enable-control-publish`, and emits zero rate when authority
  is absent or stale. The serial service remains the only serial owner.
- Promoted the stable simulator controller to
  `jetson.sim_control_runtime`. It retains loopback-only endpoint enforcement,
  separate baseline gains, explicit simulation acceptance, and the rule that
  simulator results cannot tune physical hardware.
- Replaced the dual legacy/V2 metadata publisher with V2-only
  `SnapshotTransport`; removed the legacy result endpoint, JSONL projection,
  rollback switch, and compatibility adapters. Renamed the metadata adapter
  to state its production role.
- Removed the monolithic server, CPU YOLO engine, standalone legacy tracker,
  duplicate controller sidecars, mutable detection schema and serializers,
  and their obsolete tests. The RPi return-video consumer now reads V2
  snapshots for frame and latency status.
- Reworked launch ownership: `run_jetson.sh` starts passive video only;
  `run_jetson_with_gimbal.sh` explicitly starts video, V2 controller, bridge,
  and serial service as separate processes. Added a persistent
  `idcs-v2-controller.service` definition without enabling it.
- Closed two controller safety gaps exposed by the migration: post-solver MPC
  output is clamped to configured rate limits, and target-loss predictive
  output is acceleration-limited. Predictive overlay/compatibility code was
  then removed from the V2 controller pending the separately planned estimator
  rebuild.
- Updated replay fixtures to the complete V2 geometry contract and retained
  deterministic policy parity. Focused gates passed: 19 observation/simulator
  tests, 14 snapshot transport/runtime tests, 59 controller regressions before
  compatibility removal, 36 V2 controller/MPC tests after removal, 28 launch
  and selection tests, and 19 upgraded replay/planner/capture tests.
- Removed the RPi manual runtime's startup configuration handshake with the
  deleted monolithic server. RPi manual control and return-video now load the
  same explicit immutable local bundle as the V2 runtimes; the unused
  `net.config_sync` endpoint was removed.
- The post-removal full suite passed 265 tests and 12 subtests. The only warning
  is the existing PyGObject `GLib.unix_signal_add_full` deprecation.
- A first 20 s live OpenGL run exercised the new module and exposed normal
  detector/selection variation: 97.32 percent tracking and 14.19 px steady RMS
  narrowly missed the 98 percent and 14 px gates. No threshold or tuning was
  changed. A longer 30 s confirmation passed every gate with 1,787 V2
  snapshots, 1,456 commands, 98.76 percent tracking, 0.31 s acquisition,
  13.45 px steady RMS, 19.69 px steady p95, zero command drops, zero missed
  periods, and zero rate-limited commands. The verified V2 simulator runtime
  was then restored as the UI's long-running loopback controller.

Decision: the branch now has one production perception schema, one passive
video runtime, one production fixed-rate controller runtime, and one explicit
simulator baseline runtime. Legacy behavior is available through git history,
not through parallel in-tree launch or transport paths.

### 2026-09-21 - Checkout-independent DeepStream artifact resolution

- Removed the legacy checkout prefix from every tracked nvinfer profile.
  Engine, label, and custom-parser entries are now repository-relative.
- The passive runtime materializes those entries into a temporary nvinfer
  profile rooted at the active immutable config tree. The generated profile
  remains alive for the complete DeepStream process and is removed on exit.
- This prevents a persistent isolated V2 deployment from silently loading
  parser or label artifacts from the dirty legacy Jetson checkout while still
  allowing target-specific TensorRT plans to remain outside git.
- Added a focused path-materialization regression. The DeepStream-focused set
  passed 33 tests; the complete repository passed 266 tests and 12 subtests.
  The only warning remains the existing PyGObject signal API deprecation.

Decision: deployment location is no longer part of the nvinfer source
contract. Persistent V2 and legacy checkouts may coexist without sharing
runtime code artifacts.

### 2026-09-21 - Persistent Jetson V2 deployment staged; GPU gate held

- Preserved the Jetson's dirty legacy checkout and trained artifacts without
  modification. Created the isolated persistent V2 worktree
  `/home/idcs/Desktop/project/IDCS-v2-runtime` at commit `c40d998` from a
  verified 4.8 MiB thin bundle based on shared commit `5f80885`.
- Linked only ignored model/video/training artifacts into the V2 tree and
  built its YOLO26 parser locally. Source, labels, parser, and configuration
  otherwise come from the V2 worktree.
- Preflight passed file presence, parser build, all required GStreamer
  elements, and NvMultiObjectTracker dependencies. It intentionally stopped
  before launch because CUDA could not open the Jetson GPU; no DeepStream,
  controller, serial, or motor process was started.
- The failure is platform-level rather than model-specific. `nvidia-smi` and
  `trtexec` both report no CUDA device, `nvpmodel` cannot find the GPU devfreq
  table, and the kernel repeatedly reports `invalid mem
  acr_falcon2_sysmem_desc` followed by `ACR bootstrap failed`. The device is
  running L4T R39.2.0 after a September 18 boot.
- Improved preflight so GPU-runtime loss is reported separately from TensorRT
  engine incompatibility. Deployment symlinks and the native parser build
  product are now ignored explicitly. Focused validation passed 10 tests; the
  complete repository passed 268 tests and 12 subtests with only the existing
  PyGObject deprecation warning.

Decision: keep the passive video runtime stopped until CUDA itself passes.
After GPU recovery, rerun preflight, then a bounded video-only canary before
starting the persistent passive pipeline. Do not bypass the gate by swapping
engines or enabling control.

### 2026-09-21 - GPU recovery and single-owner runtime enforcement

- Audited the Jetson before reboot: no DeepStream, TensorRT, pytest, simulator,
  or controller workload remained active. The prior ACR failure was therefore
  not caused by abandoned test processes. Only normal platform daemons were
  present.
- Rebooting the Jetson recovered NVGPU initialization. `nvidia-smi` identified
  the Orin with CUDA 13.2, the GPU devfreq table returned, the ACR error did not
  recur, and the trained 736 TensorRT engine passed preflight deserialization.
  The prior failure was a transient bad boot/driver state.
- Found a separate four-day-old host streamer that continued incrementing its
  render counter but emitted no UDP packets. A five-datagram synthetic probe
  proved the LAN path and firewall were healthy. The stale process was stopped
  once and replaced by one named user service; real RTP payload type 96 then
  arrived at the Jetson.
- The controlled 30 s passive-video canary passed repository acceptance with
  zero failures or warnings: 1,709 frames, 59.11 source FPS, 60.20 steady
  pipeline FPS, 28.81 return FPS, 1,694 V2 snapshots, active detector/NvSORT,
  and zero non-monotonic publications.
- Added `tools/runtime_process_guard.py`. It identifies exact Python `-m`
  module owners from `/proc` and rejects launch when an owner already exists;
  shell text and grep commands cannot create false matches. Added named systemd
  definitions for passive DeepStream and the host simulator streamer, UI, and
  controller. Unit identity supplies the second single-instance boundary.
- Live guard verification correctly blocked duplicate streamer and UI starts
  and allowed the absent controller. Unit syntax passed on the host target.
  The full repository passed 272 tests and 12 subtests; the existing PyGObject
  deprecation remains the only warning.
- A clean 30 s simulator-controller qualification was deliberately run only
  after stopping and verifying removal of the previous controller owner. It
  failed acceptance (81.43 percent tracking, 16.96 px steady RMS, 24.73 px
  steady p95), so no persistent controller was restarted. Video, detection,
  NvSORT, and UI remain active; serial and physical control remain absent.

Decision: every runtime launch must pass both an exact-module owner audit and
named-service ownership. Never layer a test or replacement process over an
existing owner. Keep the simulator controller disabled until a fresh bounded
qualification passes all gates.

### 2026-09-21 - Persistent V2 services and restart-safe video lifecycle

- Installed and enabled the tracked `idcs-deepstream-video.service` from the
  isolated Jetson V2 worktree. A delayed audit found one runtime owner, zero
  service restarts, fresh health data, and unique ownership of UDP 5000 and
  TCP 5555/5564.
- Replaced the host's transient simulation streamer and UI jobs with the
  tracked persistent user units. Each transition stopped the named owner,
  verified that its exact module and port were absent, and only then started
  the persistent unit. The simulator-controller unit is installed but remains
  disabled and inactive because its bounded qualification failed.
- Found a lifecycle defect when the host streamer restarted independently of
  DeepStream: its frame ID returned to one, so the Jetson's still-running
  monotonic header correlator rejected every new header and withheld all V2
  snapshots. `pc.streamer` now gives each process a Unix-microsecond source-ID
  epoch plus a sequential local count, while retaining a separate sent-frame
  counter for rate reporting. A live independent streamer restart resumed V2
  metadata without restarting the Jetson; the UI observed detections, NvSORT
  tracks, and selection from the new epoch.
- Removed the UI unit's stop-propagating `Requires=` edge while retaining
  startup ordering. The UI can now survive or recover independently from an
  uplink transition instead of being left stopped by a dependency job.
- Hardened `GstReturnVideo.release()` to wait for the hardware pipeline's NULL
  transition and made report persistence non-fatal. The persistent report now
  uses the repository log directory rather than `/tmp`. A live patched UI
  cycle exited with status zero, wrote a valid report, released UDP 5002, then
  restarted as exactly one owner and resumed V2 metadata.
- The report failure exposed 12,807,454,537 bytes of closed, untracked stale
  live-test traces in `/tmp`, including an 11.18 GB cutover trace. After exact
  path and open-handle checks, only those four temporary traces were removed;
  `/tmp` usage fell from 81 percent to 2 percent. Source, model, accepted
  reports, and the preserved dirty Jetson checkout were untouched.
- Focused restart/transport/UI tests passed 24 cases. The complete repository
  passed 278 tests and 12 subtests; the existing PyGObject deprecation remains
  the only warning.

Decision: the passive V2 video deployment is persistent and restart-safe on
both machines. Keep the simulator controller, serial, and physical actuation
disabled until their independent acceptance gates pass. Continue to audit
exact module owners, named services, and required ports before every launch.

### 2026-09-21 - Stale configuration housekeeping

- Removed the unreferenced `dev_validation_file.yaml` duplicate and obsolete
  `shadow_yolo26s_best_current_736.yaml` legacy profile. Retained the frozen
  DeepStream PC-shadow canary, detector sweep, and target validation profiles
  because they still serve bounded verification workflows.
- Removed configuration with no active V2 consumer: the legacy `yolo`
  detector/search/tracker tree, orphaned `camera.argus` settings, null manual
  libcamera exposure overrides, unused logging/performance knobs, empty HDMI
  connector overrides, and superseded network aliases/placeholders.
- Moved the only still-authoritative perception data, class labels, to
  `perception.class_labels`. The DeepStream target selector now consumes that
  key directly. The return runtime now requires `net.return_ip`; a stale
  `net.pc_ip` can no longer silently become the destination.
- Kept `common/config_sync.py` despite its historical name because current
  hardware and tool modules use its YAML loading/merge helpers. Renaming that
  active shared utility is a separate refactor, not dead-config removal.
- All PC streamer, UI, and stable simulator-controller check modes accepted
  the cleaned configuration. Focused checks passed 47 cases, the explicit
  old-key regression passed with the housekeeping/runtime set, and the full
  repository passed 282 tests and 12 subtests. The existing PyGObject
  deprecation remains the only warning.

Decision: V2 runtime configuration is the sole active contract. Keep explicit
machine endpoints and verification profiles, but reject compatibility aliases
and remove settings only reachable from orphaned legacy modules. No live
service was restarted for this source-only cleanup; coordinated Jetson
deployment remains required before switching its class-label key.

### 2026-09-21 - V2 controller recovery and fail-closed actuation boundary

- Confirmed the simulator controller had no target-loss recovery: the base
  policy emitted a zero-rate hold, leaving a displaced simulated camera unable
  to deliberately return to a reacquisition pose. Added a simulator-only
  bounded home-recovery state after a configurable loss delay. It uses neither
  the hardware controller artifact nor physical endpoints, retains
  `target_ok=false`, honors safety holds, and resets immediately on reacquisition.
- A controlled 45 s live drone run exercised recovery twice and reacquired in
  4.11 s with zero command drops and zero missed periods. It did not qualify:
  target availability was 95.43 percent, steady RMS was 16.75 px, steady p95
  was 24.75 px, and rate limiting was 6.72 percent. The failed report and trace
  are preserved under `artifacts/deepstream/sim_home_recovery_20260921/`.
  This separates working recovery behavior from remaining detector/selection
  intermittency and baseline tracking error; the service remains disabled.
- Replaced the production controller runtime's legacy `ControlLoop`/MPC path
  with the frozen qualified PID plus LOS Kalman/feedforward policy. The runtime
  consumes only V2 snapshots, encoder CamState, and real manual state; emits
  explicit short-lived live `ControlIntent`; imports no serial code; records
  health, reports, and optional atomic observation/intent traces; and uses
  timestamp-derived observation/intent sequence epochs across restarts.
- Converted the source gimbal bridge from legacy `ControlCmd` ingestion to a
  fail-closed live-intent gate. It rejects shadow authority, expired/future or
  out-of-order intent/observation sequences, non-finite rates, and motion under
  a safety-hold reason. A local 100 ms watchdog emits zero rates, while every
  accepted motor-rate write uses the manual-backed timed F6 format so firmware
  also expires motion if the bridge process disappears.
- Removed automatic motor enable and encoder-zero commands from serial-service
  startup. Bridge startup calibration and encoder zeroing now default off and
  require tracked configuration plus separate command-line acknowledgements;
  live rate actuation has its own acknowledgement. Read-only bridge startup
  suppresses parameter writes, motor enable, shutdown disable, and motion.
- No controller, gimbal bridge, serial service, or physical motor process was
  started. Focused simulator, policy, replay, bridge, serial timing, emergency,
  and restart tests passed. The complete repository passed 299 tests and 12
  subtests; the existing PyGObject deprecation remains the only warning.

Decision: source implementation of the V2 intent path and fail-closed bridge
is ready for deployment-independent review, not hardware authority. Next,
deploy only the controller runtime to the isolated Jetson V2 tree with the
bridge absent, capture real selected-target/encoder/manual shadow evidence,
then perform parity. Timed-command hardware canaries follow only after those
gates; simulator recovery must separately pass its integration acceptance.

### 2026-09-21 - Isolated Jetson controller candidate and hold canary

- After explicit authorization, transferred a 35 KiB bounded Git bundle for
  commit `92a3f86` to Jetson with matching SHA-256 and created the detached
  `/home/idcs/Desktop/project/IDCS-v2-controller-candidate` worktree. The
  active DeepStream worktree remained at `db1fdfb` and was not modified or
  restarted. Both temporary bundle files were removed after the worktree was
  established; the commit and worktree retain the content.
- Candidate check mode resolved the frozen qualified controller report and
  live-intent contract without serial access. Thirty-two focused tests passed
  natively on Jetson, and the controller unit verified; only unrelated vendor
  unit warnings about obsolete syslog output were reported.
- A preflight confirmed no controller, bridge, or serial-service owner and no
  listeners on 5557/5559. A five-second controller-only canary then consumed
  298 real V2 snapshots and emitted 233 unconsumed zero-rate intents, all for
  `safety_invalid`, with zero decode errors and zero missed periods. No bridge
  or serial process existed, and both ports were free again afterward.
- The initial conventional-name probe found no `/dev/ttyUSB*` or
  `/dev/ttyACM*`, but a follow-up exact-name audit confirmed the adapter at
  `/dev/ttyCH341USB0` (CH341 `1a86:7523`, `root:dialout`, user `idcs` in
  `dialout`, and no process owner). The tracked gimbal serial path was corrected
  from `/dev/ttyUSB0`. The reachable RPi at `192.168.0.3` had no running
  manual-state process. No encoder or manual state was fabricated, and no
  hardware process was started during this Jetson check.
- Added a hardware-free same-snapshot parity comparator. It feeds each atomic
  observation to the legacy controller and qualified V2 policy, records rate
  deltas and safety-decision mismatches, and applies explicit pass/fail
  thresholds. Focused comparator/bridge coverage passed eight tests. After the
  parity additions, the complete host repository passed 300 tests and 12
  subtests; the existing PyGObject deprecation remains the only warning.

Decision: isolated deployment and fail-safe hold behavior pass. Restore the
RPi manual-state source before the real shadow/parity gate. Do not install the
controller service or enable bridge actuation yet.

### 2026-09-21 - RPi manual-state environment and isolated canary

- A broader RPi audit found `rpi/runtime_control.py` and its launcher in
  `/home/idcs/Desktop/project/repo`; no runtime process, service, listener, or
  session lock existed. The checkout has pre-existing uncommitted changes in
  `configs/system.yaml` and `rpi/runtime_control.py`, which were preserved.
- System Python had the hardware modules (`smbus` and `RPi.GPIO`) but lacked
  the declared Pydantic 2 and pyzmq dependencies. Created the isolated
  system-site-aware `/home/idcs/Desktop/project/.venv` and installed only
  Pydantic 2.13.5 and pyzmq 27.2.0; no repository or system-Python package was
  changed.
- After confirming no runtime process, I2C/GPIO owner, session lock, or
  loopback listener, ran a six-second manual-state canary connected only to
  unused `tcp://127.0.0.1:15559`. Real ADC and GPIO initialization succeeded;
  the observed state was `active=false`, `emergency=false`,
  `control_cmd_enabled=true`, with joystick sample `(123,163)`. Timeout caused
  an orderly shutdown, GPIO cleanup, and session-lock removal. No controller,
  serial bridge, or motor path was present.

Decision: the RPi manual source is runnable, but remains stopped until the
coordinated three-input shadow capture. The next deployment must first bring
the latest host commits into the isolated Jetson candidate; actuation stays
disabled.

### 2026-09-21 - Real three-input V2 shadow capture and parity

- After explicit authorization, transferred commits `2b6e9b5`, `0d2f8fe`,
  and `2ef6f38` by hash-matched incremental Git bundle into only the detached
  Jetson controller candidate. The active DeepStream worktree remained at
  `db1fdfb`, running and untouched. Candidate check mode and 35 focused tests
  passed before hardware access.
- The first fail-closed attempt exposed a stale baud setting: the service
  opened `/dev/ttyCH341USB0` at 256,000 baud and every address timed out. The
  controller never started and all owners/ports were released. Prior measured
  evidence showed the three motors were restored to UART selector `04`
  (38,400 baud), not selector `07`. Commit `a241e0c` restored 38,400 across the
  deployment config, motor parameter template, serial library/service, and
  gimbal launch/tool defaults; it also added regression tests that pin the
  device, baud, and Byte14 selector. The full host suite passed 302 tests and
  12 subtests.
- A five-second encoder-only probe at 38,400 baud produced 89 valid real
  CamState messages. The first full bridge startup then received valid status
  from addresses 1 and 2 but lost address 3 at the ZeroMQ startup boundary,
  while the serial service logged no wire failure. Commit `19b3349` replaced
  the one-shot gate with three bounded attempts that resend F1 only to missing
  axes and still fail closed if any axis never responds. Eight focused tests
  and the complete 304-test plus 12-subtest host suite passed; native Jetson
  focused tests also passed. On the next run, address 3 replied on attempt two.
- The successful 15.03-second capture consumed 893 live V2 perception
  snapshots, 724 real encoder CamState updates, and 300 real RPi manual-state
  updates. It emitted and recorded 733 intents with zero invalid messages and
  zero missed periods: two startup `safety_invalid` holds followed by 731
  `tracking` decisions. All 733 intent sequences in the trace are unique and
  strictly monotonic. The manual input remained `active=false`,
  `emergency=false`, `control_cmd_enabled=true`.
- Bridge actuation, calibration, and encoder-zero acknowledgements were all
  absent. Although the controller produced 731 nonzero shadow intents, the
  bridge forwarded none; encoder yaw and pitch spans were both exactly zero
  across the trace. The serial service was the sole CH341 owner at 38,400 baud
  and performed only configured zero-speed startup stops plus status/encoder
  queries. All Jetson and RPi processes, locks, device owners, and ports were
  clean afterward.
- Offline same-snapshot legacy/V2 parity qualified all 733 observations with
  zero invalid records, zero safety-decision mismatches, p95 rate delta
  `0.3206947 rad/s` against the `0.5 rad/s` limit, and maximum single-sample
  delta `0.9724594 rad/s`. Evidence is under ignored candidate directory
  `logs/v2_controller_shadow_19b3349_ch341_3/`.
- Two bridge `intent_out_of_order` warnings appeared at shutdown even though
  the persisted trace has no duplicate or regressed sequence. Encoder-IMU
  horizon alignment also failed initialization with I2C remote-I/O error.
  Neither affected this non-actuating capture, but both remain explicit gates
  before enabling live bridge authority.

Decision: the real three-input shadow and parity milestone passes. Do not feed
this tracking stream into an actuating bridge: it contains nonzero commands.
Next, resolve the two remaining transport/sensor findings, then use a dedicated
zero-only intent source for the timed-command/watchdog canary with calibration
and encoder zero still disabled.

### 2026-09-21 - Shutdown warning diagnosis and encoder-IMU disable

- The two `intent_out_of_order` bridge warnings from the qualified shadow run
  were deterministic shutdown duplicates, not reordered tracking traffic. The
  controller constructed one zero-rate `controller_shutdown` intent and sent
  that identical sequence three times for stop redundancy. The bridge accepted
  the first copy and correctly rejected copies two and three as duplicate
  sequences. Shutdown still sends three zero-rate intents, but each now has a
  unique consecutive sequence while retaining the same observation sequence.
- Encoder-mode IMU horizon alignment is now explicitly opt-in through
  `gimbal.encoder_imu_horizon_enabled`. It defaults to and is deployed as
  `false`, so encoder CamState performs no IMU construction, initialization,
  or I2C access. Device-sourced CamState remains available through the separate
  `gimbal.camstate_source: devices` mode.
- Added regression coverage for both shutdown sequence epochs and the tracked
  fail-closed IMU setting. Python compilation and 14 focused controller,
  deployment-config, and bridge tests passed. The complete repository passed
  306 tests and 12 subtests; the existing PyGObject signal API deprecation is
  the only warning. No controller, bridge, serial service, or hardware-facing
  process was started for this validation.

Decision: the prior bridge warnings are explained and removed at their source,
and the unavailable encoder-horizon IMU path is disabled without weakening
encoder telemetry. Hardware authority remains disabled; the next hardware gate
is still the dedicated zero-only timed-command/watchdog canary.

### 2026-09-21 - Shutdown delivery acknowledgement and readiness gate

- Completed the shutdown fix beyond sequence de-duplication. The bridge now
  marks a zero-rate intent stopped only after its serial update is successfully
  published. A successful shutdown zero therefore suppresses an unnecessary
  later watchdog zero; a dropped accepted zero leaves the watchdog armed.
- Corrected the same acknowledgement ordering in rejection and watchdog paths.
  `watchdog_stop_required` no longer clears its own state before the serial
  zero is handed off, so publication failure is retried rather than silently
  treated as stopped. Successfully delivered moving intents remain watchdog
  protected.
- Controller traces now retain all three uniquely sequenced shutdown intents.
  Bridge rejection logs include intent and observation sequence numbers, and
  successfully forwarded controller-shutdown intents are logged by sequence.
  Offline parity readers ignore the new non-observation trace record by design.
- Added regressions for retry-until-success watchdog behavior and suppression
  of an extra watchdog stop after successful zero delivery. Sixteen focused
  tests passed, followed by the complete 308-test and 12-subtest suite; the
  unrelated PyGObject deprecation remains the only warning. No controller,
  bridge, serial service, or motor-facing process was started.

Readiness decision: the controller, intent protocol, and bridge safety logic
are source- and shadow-ready for the dedicated zero-only timed-command/watchdog
hardware canary. They are not yet approved for nonzero live tracking authority:
the zero-only canary, watchdog timing evidence under encoder bus load, and
limit/fault behavior remain hardware gates. Simulator home recovery is separate
and does not qualify physical lost-target return motion.

### 2026-09-21 - Timed-command canaries and bounded live tracking trial

- The first zero-only canaries exposed a priority error rather than a serial
  bandwidth limit. At 50, 20, and 10 Hz, every all-zero intent was forwarded as
  critical traffic; the serial arbiter repeatedly preempted encoder work and
  produced retry storms, especially on pitch-B. A read-only post-canary probe
  had no warnings, isolating continuous critical zero traffic as the cause.
- Commit `f6f1967` separates motion and emergency semantics. Moving batches use
  high priority and can be coalesced/acknowledged normally; full all-zero stops
  remain critical. Repeated zero intents still advance freshness and sequence
  state but are not republished after the bridge has confirmed a stop. The
  corrected 50 Hz canary processed 103 intents with no ordering rejection, no
  continuous RS485 warning storm, and only one recoverable startup retry.
- Deterministic uncoupled motion canaries then verified reversal on yaw and
  pitch-A. At `+/-0.2 rad/s`, yaw spanned `0.1599 rad` and primary pitch spanned
  `0.1603 rad`, with no RS485 warnings, bridge rejections, or dropped updates.
  Pitch-B reported no encoder movement and produced command-health warnings.
  The `+/-0.1 rad/s` canary also exposed an integer-motor-RPM deadband: at the
  current ratio, that requested rate rounds below one RPM and becomes zero.
- An eight-second target-driven live trial used the real V2 perception stream,
  real encoder CamState, and real RPi manual state. The controller processed 477
  perception snapshots and 380 gimbal states, received 160 manual states, and
  emitted 390 intents with zero invalid messages or missed periods. Decision
  reasons were 346 `tracking`, 41 `position_limit_hold`, and three startup
  `safety_invalid`; RPi state remained manual-inactive, non-emergency, and
  command-enabled throughout.
- Authority was deliberately bounded by a temporary derived config limiting
  both axes to `0.2 rad/s`; tracked configuration was not changed. Yaw and
  pitch-A moved, while pitch-B again remained at zero counts. Pitch divergence
  crossed the configured warning threshold and reached approximately
  `1.014 rad`; the controller ultimately entered `position_limit_hold` rather
  than continuing motion. Shutdown was forwarded once and its two redundant
  copies were suppressed; one recoverable post-shutdown address-3 encoder retry
  was observed.
- This was a live transport/controller/safety and motor-path trial, not a true
  visual closed-loop qualification. The selected target came from the
  independent simulator video, so physical gimbal movement could not move the
  target in that image. The controller therefore chased an unaffected target
  until the physical pitch limit correctly held it. A valid visual-tracking
  trial requires either the physical camera coupled to the mount or a harness
  whose rendered camera pose follows the measured real encoders.
- After the trial, the controller, bridge, and serial service were stopped;
  trial ports were free, `/dev/ttyCH341USB0` had no owner, the RPi lock was
  absent, and temporary host/Jetson/RPi trial files were removed. The host and
  isolated Jetson candidate were both clean at `f6f1967`; the active DeepStream
  runtime remained untouched at its separately qualified revision.

Readiness decision: the V2 live data path, controller loop, bounded command
delivery, shutdown arbitration, yaw actuation, and pitch-A actuation have live
evidence. The controller is not approved for coupled or production tracking:
pitch-B must be repaired and encoder-verified, fine-rate command quantization
must be addressed, and visual feedback must be coupled to the commanded mount
before tracking efficacy can be measured. Do not infer hardware tuning quality
from the independent simulator camera.

### 2026-09-21 - Higher command-rate bus budget and 120/60 candidate

- Confirmed the active DeepStream inference profile uses `interval=0` on a
  60 fps source, so "twice detection rate" means a 120 Hz controller/command
  target. The currently qualified profile is 50 Hz control with a synthetic
  30 Hz vision scenario; changing its cadence without requalification would
  invalidate its recorded evidence.
- Made the offline LOS estimator qualification cadence explicit through
  `--controller-hz` and `--vision-hz`. A new 120 Hz control / 60 Hz vision run
  against the same qualified plant and PID sources passed every gate. The
  selected yaw estimator remained `q=0.001`, feedforward `0.5`, and improved
  held-out mean RMS by 19.4%; pitch selected `q=0.001`, feedforward `0.5`, and
  improved held-out mean RMS by 21.7%. Evidence is in
  `artifacts/controller_sim/los_kalman_feedforward_120hz_20260921/`.
- Reduced each firmware encoder query from 50 Hz to 10 Hz and marked encoder
  and five-second status polls low priority. Motor firmware maintains position
  internally; these reads now serve limit, state, divergence, and command-health
  supervision without consuming most of the half-duplex bus. Cached CamState
  publication remains independent of physical query cadence.
- The existing UART cannot physically carry three timed F6 frames at 120 Hz.
  Each timed command is 11 serial bytes, so three axes require 39,600 bit/s at
  8N1 before acknowledgements, encoder reads, scheduling margin, or retries;
  the deployed bus is 38,400 baud with write replies enabled. Activating the
  120 Hz report would therefore saturate the service and was intentionally not
  done. Earlier measured baud sweeps also showed that 115,200 and 256,000 had
  worse query failure rates on the present CH341/physical link; 57,600 was the
  only improved candidate but still lacks sufficient margin for 120 Hz with
  three acknowledged timed writes.
- Focused cadence/config tests passed, followed by the complete 313-test and
  12-subtest suite; the unrelated PyGObject deprecation remains the only
  warning. No motor-facing process was started for this offline gate.

Decision: the controller/estimator is qualified at the requested 120/60
cadence, and sensor polling no longer dominates the bus. Keep the active
controller on its prior qualified report until transport capacity is raised.
Achieving a real 120 Hz three-axis command rate requires either a reliable
higher-baud physical link or a verified grouped pitch command that reduces each
tick to two frames; the latter cannot be qualified while pitch-B has no encoder
response.

Jetson no-motion verification:

- Deployed commit `51edf9b` only to the isolated controller candidate; the
  active DeepStream runtime remained on its separate qualified tree and was not
  restarted. Native focused tests passed 9/9 with the existing project Python.
- After confirming no controller, bridge, serial service, trial port, or CH341
  owner, ran the serial service for seven seconds. Startup issued only its
  configured zero-speed stops and status reads. Each of addresses 1, 2, and 3
  returned 63 encoder samples, approximately 9 Hz after startup overhead and
  consistent with the 10 Hz schedule. There were zero warnings or errors.
- The service terminated on the bounded timeout. Ports 5570-5572 were free,
  `/dev/ttyCH341USB0` had no owner, and no hardware-facing process remained.
  Ignored evidence is under
  `logs/serial_poll_10hz_51edf9b_20260921/` in the isolated candidate.

### 2026-09-23 - Measured 50 Hz simulator-driven tracking

- Started the loopback-only stable-substitute simulator controller alongside
  the existing OpenGL streamer, live DeepStream detection/tracking stream, and
  return-video UI. Preflight confirmed `hardware_control_disabled=true`; no
  physical controller, gimbal bridge, serial service, or CH341 owner was
  present. The UI restored control-status and parallax overlays while retaining
  the detection/tracking display.
- The first observation exposed scheduler drift: although configured for
  50 Hz, the runtime delivered about 47 commands/s because every tick assigned
  its next deadline from the slightly late wake-up time. The 1-2 ms polling
  overhead therefore accumulated indefinitely.
- Replaced the drifting relative deadline with an absolute cadence. Late ticks
  execute once using current data, count and skip whole overdue periods, and
  preserve the original phase; they never replay a burst of stale commands.
  Added focused coverage for small repeated wake-up delays, multi-period skips,
  and invalid periods.
- After restart, the service delivered 251, 501, 751, 1001, 1251, and 1501
  commands at successive five-second reports through 30.006 seconds: measured
  cadence was effectively 50.0 Hz. Command drops remained zero, decisions were
  predominantly `tracking`, and simulated yaw/pitch pose changed continuously.
- Fourteen focused scheduler/simulator tests passed, followed by the complete
  316-test and 12-subtest suite. The unrelated PyGObject deprecation remains
  the only warning. The corrected simulation controller was left active; the
  physical motor path remained absent.

Decision: 50 Hz simulator-driven detection, tracking, camera motion, and UI are
running with measured cadence rather than config-only intent. This validates
the simulator integration surface only and does not tune or qualify the real
gimbal controller.

### 2026-09-24 - Encoder-coupled simulator tracking

- Corrected the HIL topology after initially running the stable simulated
  actuator: the host renders the moving drone, the production V2 controller
  and serial bridge actuate the unloaded physical gimbal, and measured Jetson
  `CamState` drives the rendered camera. Each motor-facing trial was bounded
  to 20 seconds and `0.2 rad/s`; startup calibration and encoder zero remained
  disabled. Exact process, port, and `/dev/ttyCH341USB0` ownership checks ran
  before every start.
- The first two attempts failed closed. One began before the RPi safety
  publisher was valid and emitted only `safety_invalid`; the next had valid
  safety but emitted `target_invalid` because the simulator applied absolute
  encoder angles. The physical mount had stopped around pan `-0.543 rad` and
  pitch `+1.014 rad`, placing the rendered target outside the new view.
- HIL now requires and applies the gimbal bridge's startup `home_pan` and
  `home_tilt`, using wrapped relative yaw and relative pitch. Missing or stale
  home-referenced state holds the last rendered pose instead of falling back
  to an absolute or simulated actuator. Focused tests cover home subtraction,
  yaw wrapping, and missing-reference refusal.
- A subsequent live run acquired the drone and moved physical yaw from
  approximately `-0.543` to `-1.372 rad`, proving that real encoder feedback
  changed the simulator view. It also exposed a separate geometry contract
  bug: the controller loaded the network config's 1920x1080 active profile
  while snapshots described the actual 1280x720 stream. Its aim reference was
  therefore `(960, ~890)` and it steered the target toward the wrong point.
- Snapshot frame dimensions are now authoritative at the shared aiming
  boundary. Camera intrinsics, principal point, deadband, parallax projection,
  and laser tolerance are scaled from configured calibration coordinates into
  the snapshot frame before target error is computed. Regression coverage
  verifies that a 1920x1080 controller profile produces a `(640, 360)` camera
  center for a 1280x720 snapshot without changing angular geometry.
- The corrected bounded run processed 1,191 snapshots, 907 gimbal states, 400
  valid manual states, and 936 intents at 50 Hz with zero invalid messages or
  missed periods. The parallax aim x coordinate was `640`, target x moved from
  about `505` to oscillate close to aim (`631`, `662`, `667` in the last valid
  samples), and the yaw encoder moved from `-1.372` to `-1.799 rad`. This is
  direct closed-loop evidence that physical yaw tracks the simulated drone.
- Pitch remained deliberately held at zero command: pitch-A reports about
  `+1.014 rad`, already outside the configured `+1.0 rad` hard limit, while
  pitch-B still reports around zero and triggers the known divergence warning.
  The controller continued yaw correction but labeled valid-target decisions
  `position_limit_hold`; no limit was widened and no faulty-axis condition was
  hidden. Detection remained intermittent (190 valid-target ticks and 744
  `target_invalid` ticks), so detector/model efficacy remains a separate
  limitation from the now-proven HIL motion coupling.

Decision: HIL yaw tracking and encoder-to-render feedback are operational with
correct snapshot geometry. Do not qualify pitch or coupled hardware until the
pitch-B encoder/control chain is repaired and the physical pitch position is
returned inside its configured range. Repeated HIL restarts re-latch the
current physical pose as simulator home and therefore must not be used as a
substitute for a deliberate physical homing procedure.

### 2026-09-24 - Encoder-anchored low-latency HIL rendering

- The encoder-coupled renderer originally applied a zero-order hold to the
  approximately 10 Hz encoder polls. Although `CamState` was published at
  50 Hz and OpenGL rendered at 60 Hz, five or six consecutive frames reused
  each measured pose. This imposed roughly 100-150 ms of visible motion delay
  and stepping, with occasional delay near 200 ms, and is not sustainable for
  simulator-video evaluation.
- The MKS protocol distinguishes cumulative encoder coordinates (`0x31`), raw
  cumulative encoder coordinates (`0x35`), and received pulse count (`0x33`).
  The pulse count does not represent the serial speed commands used here. The
  firmware also supports interval-based unsolicited parameter reports, but
  enabling three asynchronous encoder streams on the shared 38,400-baud
  half-duplex bus would contend with acknowledged multi-axis rate commands and
  could introduce frame collisions. It was therefore not selected as the
  primary latency remedy.
- Added a render-only predicted pose in `CamState`. The bridge integrates the
  exact rate accepted for serial publication after configured rate limiting
  and firmware integer-RPM quantization, then re-anchors each axis whenever a
  raw encoder count arrives. Both raw counts and the prediction age/correction
  are published for diagnostics. A zero command stops prediction immediately.
- The production controller still consumes only measured `pan`, `tilt`, and
  measured rates. Position limits, divergence handling, and all safety/fault
  decisions therefore remain encoder-authoritative. Only the host renderer
  prefers the predicted pose; missing either predicted axis falls back to the
  measured pair. This explicitly assumes no motor step loss between encoder
  anchors while retaining bounded correction and fault visibility.
- The first bounded trial exposed that prediction used the requested rate
  before applying the temporary bridge's `0.2 rad/s` cap. Prediction now uses
  the bounded and quantized camera-frame rate, matching the bytes sent to the
  firmware. Regression tests cover integration, re-anchoring, immediate stop,
  correction statistics, complete-pair fallback, and rate quantization.
- In the corrected 20.03-second hardware trial, the 50 Hz controller processed
  902 gimbal states, 1,189 snapshots, and emitted 931 intents with zero invalid
  messages or missed periods. Mean absolute encoder reconciliation was
  0.00147 rad (0.084 deg) for pan and 0.00015 rad (0.009 deg) for pitch; maxima
  were 0.01915 rad (1.10 deg) and 0.00038 rad (0.022 deg), respectively. Later
  heartbeat samples returned to zero correction. The pitch divergence fault
  remained visible and pitch remained inhibited.
- The predicted pose is published on the next 50 Hz bridge cycle and consumed
  by a 60 Hz renderer. Excluding the upstream image/detection/controller path,
  command-to-render-pose latency is therefore nominally about 10-20 ms and
  bounded near 37 ms by one publication interval plus one render interval,
  rather than waiting for the next 100 ms encoder poll. This is a cadence-based
  bound, not a synchronized end-to-end latency measurement.

Decision: retain raw encoder coordinates as control and safety authority, but
use command-integrated, encoder-anchored pose for HIL image generation. The
measured mean correction is small enough to support the no-step-loss assumption
for unloaded, properly tuned operation. Keep the correction telemetry and fall
back to measured pose when prediction is incomplete; a future excessive
correction threshold can invalidate prediction without affecting motor safety.

### 2026-09-24 - Serial execution-feedback diagnosis and rework plan

- Audited the serial documentation and prior evidence. The existing record
  already covers exclusive bus ownership, periodic polling, latest-wins F6
  coalescing, stale rejection, emergency-first arbitration, absolute receive
  deadlines, the acknowledged emergency lane, the measured 25 ms
  request-to-wire gate, 38,400-baud characterization, wire timestamps, timed
  F6 commands, and encoder-anchored render prediction. Those behaviors remain
  requirements, not candidates for removal.
- Diagnosed the `0.01915 rad` pan correction from the latest HIL trial. Of 931
  controller intents, 814 were `target_invalid`; their critical zero-speed
  transitions caused seven logged emergency-preemption events that discarded
  12 queued motion/enable commands. The bridge had already integrated some of
  those commands after successful ZeroMQ publication even though the service
  never wrote them to RS485.
- The maximum error is approximately 50 encoder counts, equivalent to about
  92 ms at the trial's quantized 2 RPM rate. It matches one missing command
  window and later returned to zero, so it is not evidence of persistent motor
  step loss. The `0.00038 rad` pitch maximum is one encoder count. Firmware
  acceleration remains a possible source of smaller transition residuals.
- Added `docs/serial_io_execution_feedback_plan.md`. It defines command
  lifecycle events with terminal `wire_sent`, `superseded`, `preempted`,
  `stale`, `write_failed`, and `wire_uncertain` outcomes; a recoverable
  per-address actuation snapshot; boot epochs and monotonic event sequences;
  intent/update correlation; timed-command expiry; bridge fallback semantics;
  phased rollout; and deterministic, saturation, and bounded-hardware gates.
- Updated the IPC and scheduling documents to state explicitly that PUB success
  and queue ACK are admission facts, not actuator-execution facts.

Decision: preserve emergency preemption and move render prediction from
publication-driven rates to wire-execution-driven rates. No controller or
safety decision may consume the prediction. Implement lifecycle accounting in
shadow first, prove complete command disposition and unchanged emergency
latency, then enable it for HIL rendering behind an explicit config mode.

### 2026-09-24 - Serial execution feedback implemented in shadow

- Added `SerialCommandEventV1` terminal outcomes for every admitted command:
  `wire_sent`, `superseded`, `preempted`, `stale`, `write_failed`,
  `wire_uncertain`, and service-shutdown `cancelled`. Events carry boot epoch,
  monotonic sequence, `update_id`/`cmd_id`, raw payload, execution/write times,
  reply confirmation, related replacement/emergency ID, and cumulative
  admission accounting. Queue coalescing and emergency discard now report the
  affected commands instead of exposing only aggregate log counters.
- Added `SerialActuationStateV1` after F6 outcomes and on a 50 ms heartbeat.
  It records the latest raw F6 state per address, timed-command expiry,
  definite versus uncertain wire outcome, active state, and lifecycle sequence.
  Event publication is non-blocking so telemetry cannot delay emergency writes;
  sequence gaps plus snapshots provide loss detection and recovery.
- Preserved the prior pre-write `last_tx_monotonic_ns` used by emergency and
  plant evidence, and added `last_tx_complete_monotonic_ns`. A failure before
  completion is `write_failed`; a reply/transaction failure after completion
  is `wire_uncertain`. Active uncertain timed writes keep render prediction
  degraded until expiry or replacement plus fresh encoder anchors.
- Reworked the encoder-anchored predictor around timestamped per-axis command
  histories. It applies delayed wire events at their actual timestamps,
  integrates across command changes, and automatically stops at the firmware
  runtime deadline. The bridge keeps bounded pending command correlation,
  ignores known dropped commands, applies pitch only from the configured
  authority motor, detects event gaps/service restarts, and falls back to the
  measured pose pair until a fresh snapshot and both encoder anchors recover.
- Added `tools/serial_execution_monitor.py` to record lifecycle/snapshot traces
  and report outcomes, sequence gaps, duplicate terminal IDs, accounting
  completeness, and same-host delivery latency. Heartbeat logs now include
  wire-feedback health/gaps and separate publication/wire correction metrics.
- Persistent control config enables lifecycle events and snapshots but retains
  `render_prediction.source: publication`; the wire predictor runs in shadow.
  Thus this milestone changes observability and offline behavior only, not the
  selected HIL rendered pose.
- Deterministic coverage includes latest-wins replacement, emergency
  preemption, definite/uncertain writes, timed expiry, duplicate/gap handling,
  snapshot recovery, and 100 alternating motion/critical-stop cycles with 200
  of 200 admitted commands reaching terminal outcomes and no preempted motion
  entering an actuation snapshot. The complete host suite passed 342 tests and
  12 subtests; the existing PyGObject deprecation remains the only warning.

Decision: offline implementation and regression qualification pass. Keep
publication rendering selected until the bounded unloaded shadow canary proves
complete command accounting, no sequence gaps, unchanged emergency latency,
and improved wire-predictor encoder reconciliation. No motor-facing process
was started for this milestone.

Performance status and pending evidence:

- No runtime performance increase is claimed yet. The selected renderer is
  still the publication-driven predictor, so deployed frame cadence and
  command-to-render behavior are intentionally unchanged by this commit.
- Relative to the original 10 Hz encoder-only zero-order hold, wire-execution
  prediction should retain the large latency reduction. Earlier serial timing
  measured approximately 6 ms from wire write through reply; adding at most
  one 20 ms bridge publication interval and one 16.7 ms 60 Hz render interval
  gives a provisional approximately 6-43 ms wire-to-render envelope instead
  of the observed 100-150 ms encoder wait. This is a component cadence bound,
  not a synchronized end-to-end measurement.
- Relative to the current optimistic publication predictor, wire execution is
  expected to be several milliseconds later because it waits for serial
  execution feedback. Its benefit is eliminating motion from commands that
  were superseded, preempted, stale, or never written. The expected reduction
  of the prior approximately 50-count correction remains unverified on
  hardware.
- The bounded shadow canary must report event-delivery p95/p99/max, admitted
  versus terminal accounting, sequence gaps, emergency request-to-wire
  latency, publication-versus-wire encoder corrections, controller cadence,
  and CPU/message overhead. Only those measurements can justify switching
  `render_prediction.source` to `wire_execution` or claiming a net performance
  improvement.

### 2026-09-24 - Bounded serial-execution hardware qualification

- Ran the Phase-4 serial-execution cases on the unloaded, uncoupled gimbal at
  38,400 baud. Preflight found no controller, bridge, serial-service, or CH341
  owner. The existing passive DeepStream runtime and host HIL display remained
  active and were not restarted. A complete temporary gimbal mapping capped
  both axes at `0.2 rad/s`, kept IMU, calibration, and encoder zero disabled,
  and set `parameter_file: null` so the test did not rewrite motor parameters.
- The zero-only canary completed 217 of 217 admitted commands with zero
  pending, failed, uncertain, stale, preempted, or superseded outcomes. It had
  no sequence gaps or duplicate terminal IDs. Event/snapshot delivery p99 was
  `2.381 ms` and maximum was `2.483 ms`; all ports and the TTY were released.
- Hardware startup exposed that the status wait consumed new
  `SerialCommandEventV1` records as though they were `SerialReplyData`, then
  aborted on their absent parsed status. The bridge now filters by reply type
  and treats an explicit zero/missing status as pending for the existing
  three-attempt retry rather than weakening the final abort gate. Host commits
  `b1ff01e` and `cf1d452`; isolated candidate commits `7c55513` and `0f61038`.
- The emergency benchmark also exposed a missing IPC client export and a
  compatibility mismatch: `SerialEmergencyTiming` carried an authoritative
  wire timestamp but omitted the `status` field the benchmark required.
  Restored a timeout-recovering acknowledged `SerialCommandClient` and emitted
  `status: complete` only after the emergency write timestamp exists. Host
  commits `acc3822` and `cc88a41`; isolated candidate commits `bdc9e24` and
  `b4ba4df`.
- The consolidated motion canary sent 279 constant/reversing and 295 rapid
  alternating intents at an absolute 50 Hz cadence with zero missed periods.
  Nonzero intents used the production-authorized `tracking` reason and zero
  transitions used `target_invalid`; the bridge policy itself was not relaxed.
  Constant yaw spanned 1,361 encoder counts (`0.52194 rad`) and alternating yaw
  spanned 155 counts (`0.05944 rad`). Pitch was commanded zero and varied by at
  most one encoder count.
- Serial accounting closed at 1,777 admitted, 1,777 terminal, and zero pending:
  1,578 `wire_sent`, 190 `superseded`, and 9 `preempted`, with no stale,
  cancelled, failed, or uncertain outcomes. The recorder joined after the first
  11 startup events but its final snapshot reconciled the complete accounting;
  it observed zero sequence gaps and zero duplicate terminals. Delivery mean
  was `1.333 ms`, p95 `2.308 ms`, p99 `2.437 ms`, and maximum `8.737 ms`.
- Twenty three-axis emergency trials produced 60 complete timing records with
  zero budget misses and zero status errors. Same-host request-to-wire latency
  was median `1.516 ms`, p95 `6.954 ms`, p99 `24.465 ms`, and maximum
  `24.675 ms`. The existing `<25 ms` gate passes, but the maximum has only
  `0.325 ms` margin and should not be described as comfortably qualified.
- The selected publication predictor and shadow wire predictor reconciled
  almost identically. Final aggregate pan mean absolute correction was
  `0.00772 rad` for publication versus `0.00770 rad` for wire execution; both
  reached `0.02021 rad` (approximately 53 encoder counts). The constant-yaw
  capture reported publication p99/max `0.02021 rad`; rapid alternation reported
  p99 `0.01760 rad` and max `0.01798 rad`. Because preempted and superseded
  commands were excluded correctly yet the correction remained, the dominant
  residual is consistent with unmodelled acceleration/encoder sampling rather
  than publication-versus-wire execution ambiguity.
- One runtime snapshot measured approximately 10.0 percent CPU and 53.7 MiB RSS
  for the serial service, 9.1 percent and 54.4 MiB for the bridge, and 7.9
  percent and 53.9 MiB for the instrumentation monitor. These are absolute
  canary footprints, not an isolated before/after telemetry-overhead result.
  Three encoder reads needed their configured first retry and recovered; no
  write failure or uncertain write occurred.
- Evidence is retained in the isolated candidate under
  `logs/serial_execution_hw_bdc9e24_20260924_final/motion/`. The complete host
  suite passed 345 tests and 12 subtests; the existing PyGObject deprecation is
  the only warning. Automatic cleanup left no motor-facing process, TTY owner,
  or trial-port listener.

Decision: the wire-execution lifecycle path passes bounded hardware correctness
and observability qualification, including real preemption and emergency
timing. It does not demonstrate a runtime speed increase or lower encoder
reconciliation than the publication predictor. Keep
`render_prediction.source: publication`. Before selection can change, measure
wire-event-to-`CamState` p99 directly, isolate telemetry CPU overhead against a
matched baseline, classify the approximately 53-count acceleration/sampling
residual, repeat the emergency gate with more margin, and run the separate full
moving-target controller/HIL case. The known pitch-B divergence remains outside
this yaw-only canary and still blocks production coupled tracking.

### 2026-09-24 - Encoder-coupled simulated-camera tracking rerun

- Reconfirmed the intended HIL topology after the user clarified that an
  all-software camera was not the requested validation. The host rendered the
  moving native drone from measured gimbal `CamState`; Jetson small_736 and
  NvSORT produced V2 perception; the production 50 Hz controller drove the
  unloaded real yaw motor; and the resulting encoder motion moved the rendered
  view. The stable-substitute simulator controller was not used.
- Retained the persistent HIL streamer and UI and the active DeepStream runtime.
  The bounded motor-facing side used candidate `ced485d`, real RPi manual/safety
  state, a `0.2 rad/s` yaw cap, an explicit zero pitch transport cap, IMU
  disabled, and both startup calibration and encoder zero disabled. The pitch
  lock is required because pitch-A still reports about `+1.014 rad` while
  pitch-B reports approximately zero.
- The first orchestration attempt never opened the serial device because stdin
  was accidentally disabled for the RPi startup script. A second attempt opened
  only the serial service and failed before controller startup because the
  configuration loader replaces whole top-level mappings and the minimal
  `gimbal` overlay omitted required motor addresses. It executed only configured
  stop/status/encoder traffic, closed 232 of 232 admitted serial commands, and
  released the TTY. The accepted rerun used a full current control snapshot,
  SHA-256 `f94b10ab6d4f2fffc8e90c378114bdc580a6992364a6b8c595f5e3638f99d544`,
  differing from tracked `configs/control.yaml` only at the yaw and pitch rate
  caps.
- The final 30.03-second run processed 1,786 V2 snapshots, 1,354 real gimbal
  states, 599 valid RPi states, and 1,407 intents with zero invalid messages and
  zero missed periods. It produced 242 target-valid `position_limit_hold`
  decisions, 1,160 `target_invalid` holds, and five startup `safety_invalid`
  holds. Pitch intents remained zero, pitch varied by one encoder count
  (`0.0003835 rad`), and yaw moved through `0.43258 rad`, from `-2.52301` to
  `-2.92338 rad`.
- Horizontal visual error closed across the real encoder-coupled motion. Mean
  absolute x error fell from `95.23 px` over the first 25 valid samples to
  `8.95 px` over the last 25; the final valid sample was `9.57 px` from the
  `x=640` aim coordinate and the minimum was `0.217 px`. The detector produced
  41 valid bursts and reacquired after 40 intervening losses, including a
  longest loss of 261 controller ticks (about 5.22 seconds).
- Drone retention remains inadequate for full tracking qualification: only
  242 of 1,407 controller ticks (17.20 percent) carried a valid target. The
  locked pitch axis also leaves the parallax vertical aim unresolved. The
  detected drone stayed at approximately `y=258-274 px`, while the range-based
  parallax aim was `y=540-576 px`; vertical error averaged about `300 px`.
  Therefore the scalar two-axis error is not an acceptance metric for this
  deliberately yaw-only safety case.
- Serial accounting closed at 2,002 admitted and 2,002 terminal commands:
  1,863 `wire_sent`, 114 `superseded`, and 25 `preempted`, with zero stale,
  cancelled, failed, or uncertain outcomes. Three first-attempt yaw encoder
  reads timed out and recovered on retry. Wire feedback remained healthy with
  zero event gaps. Final DeepStream health remained about `59.56 FPS` inference
  and `30 FPS` return; the HIL streamer and operational UI remained active.
- Raw and derived evidence is retained in the isolated candidate under
  `logs/hil_tracking_ced485d_20260924_run7/`, including the controller report,
  trace, bridge/serial logs, and `tracking-analysis.json`. Automatic cleanup
  left no controller, bridge, serial service, RPi runtime, session lock, trial
  port listener, or CH341 owner.

Decision: the required hardware-motion-to-simulated-camera feedback topology
and closed-loop yaw correction are validated. Full hardware visual tracking is
not yet qualified. Repair and encoder-verify pitch-B before enabling coupled
parallax tracking, and separately improve or replace the 3D drone validation
target so detector retention no longer dominates the test. A controlled
high-retention synthetic target may qualify the feedback topology, but it must
not be presented as evidence of real-world drone detector accuracy.

### 2026-09-24 - Pitch-B firmware encoder recalibration

- Distinguished the bridge's IMU-based startup positioning routine from the
  motor firmware's encoder self-calibration. With IMU disabled, only the MKS
  manual's address-specific `0x80` encoder calibration was relevant. The manual
  requires an unloaded motor and states that the driver resets automatically
  after calibration; the user had confirmed that the motors were uncoupled and
  authorized the operation.
- Pre-calibration read-only evidence showed all three motors stopped and
  reachable. Pitch-B at address 3 reported the calibrated firmware flag
  (`0x40` data `11 01 00 08`) but its cumulative encoder remained exactly zero,
  while pitch-A reported `-2643` counts and yaw reported `7622` counts. No
  controller, bridge, serial service, trial-port listener, or CH341 owner was
  present.
- Sent `0x80 0x00` only to address 3. The immediate reply was status `0`,
  calibration in progress. The driver stopped answering during the operation,
  then restarted after approximately nine seconds with calibration flag `1`
  and stopped status. Its first encoder transaction immediately after restart
  timed out twice; after a five-second settling interval, three consecutive
  encoder reads on every axis succeeded.
- A bounded pitch-B-only motion check enabled address 3, commanded `+0.2 rad/s`
  for two seconds with an automatic stop, then applied the symmetric reverse
  pulse. The encoder moved from `0` to `-555` counts (`-0.21284 rad`) and
  returned to `-6` counts (`-0.00230 rad`). All three reads at each endpoint
  agreed, and the motor reported stopped after each pulse. This restores direct
  evidence that pitch-B motion and encoder feedback are functional.
- Final checks retained calibration flag `1`, address 3, 38,400-baud selector,
  response mode, and the expected operating parameters. Cleanup left the motor
  stopped with no hardware-facing process, TTY owner, or trial-port listener.
  Evidence is retained under
  `logs/pitch_b_encoder_calibration_c2991c1_20260924/` in the isolated candidate.

Decision: the prior pitch-B symptom is no longer a demonstrated dead motor or
dead encoder. The calibration cycle or its driver reset restored measurable
bidirectional encoder response. Do not yet remove the coupled-pitch gate: the
uncoupled axes still have different position origins (pitch-A approximately
`-2643` counts versus pitch-B `-6`), so bridge divergence remains expected until
both axes are mechanically aligned and given a deliberate common reference.

### 2026-09-24 - Post-calibration two-axis encoder-coupled tracking

- Ran two bounded 45-second moving-drone HIL trials after pitch-B
  recalibration. The host OpenGL renderer consumed measured encoder `CamState`,
  Jetson DeepStream/small_736/NvSORT supplied V2 target snapshots, the 50 Hz V2
  controller emitted live intents, and the real unloaded yaw and mirrored pitch
  motors moved the simulated camera. The software-only simulator controller was
  not used. IMU, startup calibration, and startup encoder zero remained
  disabled; transport rates were capped at `0.2 rad/s` on both axes.
- The first full-pitch run used a temporary pitch-A maximum of `1.3 rad`. It
  retained a target for 2,118 of 2,187 ticks (96.84 percent), but reached the
  ceiling and spent 2,050 ticks in `position_limit_hold`. Mean norm error over
  the first and last 50 valid samples was `274.11 px` and `90.63 px`; after the
  five-second warm-up it remained `110.64 px` RMS and `133.33 px` p95. This run
  confirms paired pitch response but is not a tracking-performance result
  because the artificial position ceiling dominated it.
- Repeated with a bounded `1.95 rad` temporary pitch-A maximum, config SHA-256
  `d12866f5e7cb129131316e1544a14192b8c047bada5116f8d5c9106c48e8b2c8`.
  The accepted run processed 2,680 snapshots, 2,145 measured gimbal states, 901
  RPi states, and 2,177 intents in 45.03 seconds with zero invalid messages and
  zero missed periods. It produced 2,025 `tracking`, 151 `target_invalid`, and
  one startup `safety_invalid` decision, with no position-limit hold.
- Target retention was 2,025 of 2,177 ticks (93.02 percent). There were nine
  loss events, the longest ten ticks (about 0.2 seconds), and one dominant track
  ID for 2,021 of the 2,025 valid samples. Detection began at tick 104. The
  persistent DeepStream runtime remained healthy at `59.557 FPS` inference and
  `30 FPS` return after the run.
- Mean norm error fell from `269.06 px` over the first 50 valid samples to
  `19.41 px` over the last 50; the final sample was `12.83 px`. After five
  seconds, norm error was `22.20 px` mean, `24.80 px` RMS, and `42.01 px` p95.
  During the last ten seconds, 495 of 500 ticks were target-valid; norm error
  was `21.49 px` mean, `23.74 px` RMS, and `39.43 px` p95. All valid samples in
  that interval were within 50 px, 63.23 percent were within 25 px, and 30.91
  percent were within 15 px. Only 24.24 percent were classified on-target.
- Last-ten-second signed bias was small (`-1.79 px` horizontal and `-1.71 px`
  vertical), while horizontal and vertical RMS were `20.55 px` and `11.87 px`.
  The residual is therefore moving-target lag/oscillation rather than a fixed
  pointing bias. Target source age averaged `7.47 ms` (p95 `15.24 ms`) and
  measured-gimbal sample age averaged `16.81 ms` (p95 `19.14 ms`). The bridge's
  encoder-to-render correction averaged about `10.5 mrad` yaw and `5.2 mrad`
  pitch, reaching `22.9 mrad` and `17.6 mrad` respectively.
- Controller limit telemetry was active for much of the trial: acceleration
  limited 1,543 of 2,177 ticks, yaw rate limited 1,124, and pitch rate limited
  133. The controller requested its `0.5 rad/s` maximum on 24.21 percent of yaw
  ticks and 3.40 percent of pitch ticks, while the safety transport cap clipped
  both axes to `0.2 rad/s`. This controlled mismatch materially limits the
  result and is consistent with the dynamic horizontal residual; it must not be
  treated as a real-hardware tuning result.
- Pitch-A moved from `-3472` counts while pitch-B began at `+799`. Near the end,
  they reported approximately `-4740` and `+2022`, changes of `-1268` and
  `+1223` counts whose magnitudes agree within about 3.6 percent. However,
  configured camera signs are `(-1, -1)`: pitch-A camera angle increased while
  pitch-B camera angle decreased. The reported divergence consequently grew
  from `1.638 rad` to about `2.59 rad`. A different origin could explain a
  constant offset, but not this motion-dependent growth; pitch-B's secondary
  encoder-to-camera sign is wrong for the mirrored pair. Pitch-A remained the
  authoritative `CamState`, so this defect did not invert the rendered camera
  or the controller feedback in this trial.
- Serial execution closed 7,702 of 7,702 admitted commands: 6,552 `wire_sent`,
  1,141 `superseded`, and nine shutdown/preemption outcomes, with zero stale,
  cancelled, failed, or uncertain writes. Cleanup released the controller,
  bridge, serial service, RPi runtime, trial ports, and CH341 device. Evidence
  is retained under
  `logs/hil_tracking_d6732f1_postcal_20260924_run2/`, including the expanded
  `tracking-analysis.json`; the ceiling-limited comparison is under
  `logs/hil_tracking_d6732f1_postcal_20260924/`.

Decision: two-axis hardware-motion-to-sim-camera closed-loop operation is now
demonstrated, and pitch-B responds consistently in magnitude after calibration.
Tracking performance is improved but not qualified against the existing
simulation acceptance levels: post-warm-up RMS `24.80 px`, p95 `42.01 px`, and
93.02 percent retention miss the nominal `14 px`, `22 px`, and 98 percent
targets. Before another coupled trial, correct the pitch-B secondary camera
sign and establish a common mechanical/reference zero. For system evaluation,
retain this HIL mode but use stable safety caps and report their clipping; do
not tune the real controller against simulated camera dynamics.

### 2026-09-24 - Estimator-driven feedforward planning baseline

- Audited the active V2 estimator path rather than assuming feedforward was
  absent. The controller already loads the qualified two-state absolute-LOS
  Kalman filters and `0.5` yaw/pitch feedforward gains from the 50 Hz control /
  30 Hz vision artifact. A separate 120/60 artifact remains undeployable on the
  current 38,400-baud three-axis acknowledged bus.
- Found that the estimator's claimed target sample time currently comes from
  controller-local snapshot age. It does not include the preceding stream,
  decode, inference, or tracker latency even though `PerceptionFrameV2` already
  carries Jetson-local frame-receive and inference-observation timestamps. This
  timing-contract defect must be corrected before further estimator tuning.
- Found that every target-invalid hold immediately resets estimator state. That
  is safe for commands but discards rate knowledge across the short detector
  losses observed in the HIL trace. Planned an explicitly bounded coast-memory
  state that still commands immediate zero and is reusable only for the same
  track within covariance, timestamp, and loss-duration gates.
- The recent HIL trace cannot prove feedforward efficacy because it has no
  estimator-off counterfactual and its `0.5 rad/s` controller output was clipped
  by the `0.2 rad/s` test bridge. Identical-input replay will be used only to
  attribute command terms and verify safety; causal performance comparison
  requires truth-based closed-loop holdouts with identical caps.
- Added `docs/estimator_feedforward_plan.md`. The staged plan begins with
  timing and diagnostics that leave intents byte-for-byte unchanged, followed
  by replay ablation, 50/60 hardware-plant qualification, bounded loss coasting,
  common-horizon delay compensation, controlled renderer-truth validation,
  shadow mode, and finally matched encoder-coupled HIL. Simulation-selected
  controller parameters remain separate from real-hardware parameters.

Decision: do not tune feedforward from the current simulated-camera tracking
error. First make measurement/effect timing observable and correct, expose
estimator uncertainty and command contributions, and establish an estimator-
off baseline. Keep the active qualified report and command authority unchanged
until those non-actuating gates pass.

### 2026-09-24 - Estimator timing diagnostics and replay ablation

- Extended `ControlObservation` with optional frame receive and inference-
  observation timestamps plus their clock domains. The assembler copies the
  existing `PerceptionFrameV2` values without interpreting remote source time.
  Old observations remain valid. The command policy still uses its prior
  timing calculation, so this slice does not alter active intents.
- Extended the LOS Kalman estimate with predicted angle/rate covariance, last
  innovation, innovation variance, NIS, acceptance, rejection streak, and an
  explicit reinitialization flag. These values are observational only.
- Added immutable `ControlDiagnostics v1`. It associates observation and
  intent sequence IDs with local timing, raw/estimated errors, estimator state
  and uncertainty, update disposition, feedback/damping/feedforward terms,
  pre/post-limit rates, and final rates. `jetson.control_runtime` writes a
  separate JSONL stream only with the explicit `--diagnostics-trace` option;
  default runtime output and authority are unchanged.
- Added an offline-only raw-PD baseline with gimbal-rate damping and
  `tools/analyze_estimator_feedforward_trace.py`. The tool replays raw PD,
  estimated error without feedforward, and the qualified estimator/feedforward
  policy from identical observations. It labels its report non-causal and
  checks exact parity against recorded intents. The new raw baseline flag
  defaults off and is not loaded by the qualified runtime profile.
- Replayed the retained 45-second encoder-coupled HIL trace. The instrumented
  qualified policy reproduced all 2,177 of 2,177 recorded intents exactly,
  including reasons and limits. This proves the diagnostics did not perturb
  the numeric command path.
- The replay exposed frequent estimator discontinuity. Across 2,017 new-frame
  updates, yaw rejected 416 measurements and reinitialized 325 times; pitch
  rejected 216 and reinitialized 156 times. The current qualified feedforward
  component reached `0.692 rad/s` yaw and `0.569 rad/s` pitch before final
  limiting, with RMS `0.198` and `0.104 rad/s` respectively. The qualified
  policy was acceleration-limited on 1,543 ticks; identical estimated-error
  replay with feedforward disabled was limited on 1,307 ticks.
- These are command-attribution results, not evidence that disabling
  feedforward improves tracking: the observation sequence was generated by the
  qualified active policy. The report is retained beside the HIL evidence as
  `estimator-feedforward-ablation.json`.
- Focused tests pass 31/31 locally and 31/31 natively on the isolated Jetson
  candidate. The complete host suite passes 350 tests and 12 subtests; the
  existing PyGObject deprecation is the only warning. A first full-suite launch
  from the wrong working directory produced repository-relative path failures;
  rerunning from the repository root passed completely. No motor-facing process
  or serial device was opened.

Decision: keep the active qualified estimator/feedforward profile unchanged
for now, but do not treat it as ready for further gain tuning. Its high
rejection/reinitialization rate and substantial pre-limit feedforward require a
truth-based timing capture and controlled 50/60 qualification. The next step is
a bounded diagnostics-enabled capture with unchanged command authority, then
offline candidate selection against exact LOS truth and held-out trajectories.

### 2026-09-24 - Live feedforward HUD attribution

- Added a separate read-only controller diagnostics PUB endpoint at
  `net.zmq_control_diagnostics` (`tcp://192.168.0.5:5565`). The qualified
  controller publishes its existing immutable `ControlDiagnostics v1` once per
  decision tick. This transport has no command authority and does not alter the
  `ControlIntent` path.
- The host V2 UI subscribes to that endpoint independently of the legacy
  `ControlCmd`/MPC overlay path. The operational HUD now always reserves a
  compact feedforward indicator showing exact signed yaw/pitch contributions
  in rad/s and centered direction bars.
- Indicator states are explicit: cyan `ACTIVE`, amber `LIMITED`, `INHIBITED`,
  or `STALE`, and white `UNAVAILABLE`. A 250 ms receive-age threshold marks
  stale telemetry while preserving its last numeric value for diagnosis.
- The old MPC cost-term display remains opt-in and excluded from the
  operational HUD. The feedforward indicator attributes the active estimator
  contribution only; it does not imply that feedforward has command authority
  or has passed efficacy qualification.
- Focused host validation passes 10/10 tests, including active, stale, and
  unavailable rendering plus runtime endpoint validation. The complete host
  suite passes 351 tests and 12 subtests with only the known PyGObject
  deprecation warning. The isolated Jetson candidate passes its 4/4 runtime
  tests and resolves the diagnostics publisher to `tcp://0.0.0.0:5565`.
- After confirming the existing host UI and streamer process inventory, the
  single old UI was stopped and relaunched with the same HIL arguments. Its
  live 30 FPS log reports `feedforward_indicator` in the HUD inventory. The
  streamer and persistent DeepStream process were left untouched. With no
  controller publisher running, the indicator intentionally reports
  `UNAVAILABLE`; no controller, bridge, or serial-facing process was started.

Decision: expose feedforward contribution continuously in the V2 HUD through
a non-authoritative telemetry channel. Keep the currently qualified gains and
control authority unchanged; use this indicator as attribution evidence, not
as proof of tracking improvement.

### 2026-09-24 - Isolated estimator simulation environments

- Extended the loopback-only simulator controller to support an explicit
  `qualified_estimator_feedforward` controller-under-test. Loading the saved
  qualified report requires `sim.controller.study_only: true`; the runtime
  still rejects non-loopback command/state/diagnostics endpoints, imports no
  serial driver, and refuses `net.zmq_control`.
- Added `control_sim_estimator_ideal.yaml` and
  `control_sim_estimator_graybox.yaml`. Both run the real V2 observation and
  `ShadowRatePolicy` estimator path. The ideal profile isolates estimator and
  video-pipeline effects; the gray-box profile uses the independently
  validated asymmetric hardware-derived plant as a robustness gate. The
  estimator-free stable baseline remains unchanged.
- Added a loopback `ControlDiagnostics` publisher on port 5573. The simulator
  UI service subscribes to it, so the operational feedforward indicator now
  displays live estimator contribution in simulation. Per-tick traces include
  observation, intent, command, CamState, and diagnostics; final reports add
  estimator update/rejection/reinitialization counters and feedforward RMS and
  maximum magnitude.
- Added guarded `ideal`/`graybox` systemd user-service templates for streamer,
  controller, and UI. The process guard prevents layering and study services
  do not restart after failure. Usage and safety boundaries are documented in
  `docs/estimator_simulation_environment.md`.
- Both profile preflights resolved correctly, focused tests passed 21/21, and
  the complete host suite passed 354 tests plus 12 subtests with only the known
  PyGObject warning. Static unit verification reported only an unrelated
  existing `spice-vdagent` unit warning.
- A 142.6 s ideal capture produced 7,127 command and diagnostics messages with
  zero drops. Yaw accepted 386 updates with no rejection/reinitialization;
  pitch accepted 377, rejected 30, and reinitialized 15. Feedforward RMS was
  0.0345 rad/s yaw and 0.0354 rad/s pitch. The profile failed the existing
  baseline acceptance gate on tracking fraction (0.898) and rate-limit
  fraction (0.073).
- A 77.2 s gray-box capture produced 3,858 command and diagnostics messages
  with zero drops. Yaw accepted 362 updates, rejected 2, and reinitialized 1;
  pitch accepted 354, rejected 19, and reinitialized 9. Feedforward RMS was
  0.0347 rad/s yaw and 0.0349 rad/s pitch. It also failed tracking fraction
  (0.906) and rate-limit fraction (0.075). Both failures are retained as study
  evidence, not converted into hardware tuning changes.
- Identical-input ablation reports were retained as
  `logs/estimator-sim-{ideal,graybox}-ablation.json`. Exact replay fractions
  were 0.964 and 0.968 because simulator-only target-loss recovery modifies
  the recorded post-policy intent; estimator tracking decisions remain
  replayable, and the reports make no causal performance claim.

Decision: the separate estimator laboratory and both full-stack motion profiles
are implemented. Neither current estimator profile passes the existing
simulation integration gate, so they remain study-only. Investigate detection
loss/reacquisition and limiter interaction from the paired traces before any
estimator or controller parameter proposal; do not tune physical hardware from
these results.

### 2026-09-24 - Simulator observation isolation and passing controller studies

- Root-caused the failed estimator captures instead of changing controller
  gains. The first controlled person scene produced stable tracks but no
  selection because production `swarm_eval.excluded_target_classes` excludes
  `person`. Replacing it with an eligible CPU-rendered drone exposed a second,
  independent limitation: a 20 s stationary-camera passive capture delivered
  tracks on only 492/1,179 frames (41.7%) and selection on 311/1,179 (26.4%).
  Controller motion therefore was not the source of the target losses.
- Found a camera-contract mismatch in the same capture. The simulator derived
  a 91.49 degree horizontal FOV from a 60 degree vertical FOV, while Jetson
  known-size ranging used the configured physical 135 x 73 degree camera. A
  target actually 3.5-3.9 m away was reported at a mean 1.86 m. Added explicit
  independent horizontal and vertical FOV support to `SimCamera`, CPU and
  OpenGL projection, planner projection/spawn, and simulator control. The
  stable simulator now uses the same 135 x 73 degree contract as Jetson.
- Moved the correct-width 0.35 m drone to a 0.9-1.1 m controlled path to test
  the trained model at a larger image scale. Range then measured 0.864-1.160 m
  with mean 1.040 m, confirming the intrinsics fix, but track coverage fell to
  177/1,174 frames (15.1%) with four IDs. This is retained as detector/model
  evidence; it is not hidden or presented as controller failure.
- Verified the persistent Jetson process rather than assuming another model
  regression. PID 12488 runs from `IDCS-v2-runtime`; its active profile names
  `nvinfer_yolo26s_736_drone_person_smoke.txt`, and `small_736.engine` resolves
  to `yolo26s_dataset2_e100_736_raw.engine` with SHA-256
  `c9ea7dfcbf8b05002a584cc3b02dd751f922b2a42ecc2e6ef8309e8a12fa9f73`.
  The remaining scale/view sensitivity is consistent with the already
  documented nvinfer video-preprocessing boundary, not accidental use of the
  obsolete engine.
- Added a loopback-only deterministic perception channel on port 5574. The
  streamer projects the exact rendered billboard and camera pose into a strict
  selected `PerceptionSnapshotV2`; the estimator controller consumes that
  channel. The identical rendered frames still traverse the persistent
  DeepStream detector on production port 5564, so detector efficacy can be
  evaluated separately without corrupting controller/estimator experiments.
- The corrected ideal-plant run passed every unchanged integration gate over
  77.81 s: 3,889 commands, 99.974% tracking, 0.72 s acquisition, 0.795 px
  steady RMS, 1.470 px steady p95, 0.849% rate-limited, 0 command/diagnostics
  drops, and no estimator rejection or reinitialization on either axis.
- The qualified gray-box robustness run also passed every unchanged gate over
  101.19 s: 5,058 commands, 99.980% tracking, 0.78 s acquisition, 0.693 px
  steady RMS, 1.406 px steady p95, 0.712% rate-limited, 0 command/diagnostics
  drops, and no estimator rejection or reinitialization on either axis.
- Focused projection, CPU/OpenGL renderer, streamer, and simulator-controller
  validation passes 57 tests and 3 subtests. All experiment services were
  stopped after report flush; the persistent Jetson DeepStream process was not
  restarted or modified.

Decision: the simulator controller/estimator path is now structurally isolated
from detector instability and passes both ideal and independently qualified
gray-box integration. Treat these as simulator-integration results only. Keep
physical controller tuning unchanged and treat the low detector/tracker
coverage as a separate model/perception work item requiring its own controlled
sweep and acceptance evidence.

### 2026-09-24 - Causal hardware feedforward ABBA validation

- Added explicit controller-runtime study overrides for a perception endpoint,
  feedforward scale, and lower yaw/pitch rate caps. They require a separate
  hardware-validation acknowledgement, are written into every report/trace,
  cannot increase the qualified rate limits, and never mutate the qualified
  controller artifact. Added a read-only simulator-truth exception limited to
  the configured PC LAN bind address; simulated actuation endpoints remain
  loopback-only.
- Used an exact CPU-rendered 0.35 m drone on a deterministic horizontal path.
  Real encoder-backed `CamState` drove the simulated camera, exact rendered
  `PerceptionSnapshotV2` drove the controller, and the same video continued to
  traverse the persistent DeepStream process independently. This isolated the
  estimator/controller result from detector variation without simulating the
  gimbal motion.
- The unloaded hardware ran at 50 Hz with matched `0.2 rad/s` yaw and
  `0.01 rad/s` pitch caps, camera-center aim, IMU/calibration/encoder-zero and
  parameter writes disabled, and the real Pi safety state present. The known
  pitch-B origin/sign discrepancy was kept out of the efficacy measurement;
  pitch remained fixed while yaw followed the moving target.
- The first sequential launch expired its prerequisite timeouts during SSH
  setup. Its controller received no target, encoder, or Pi state and emitted
  933 `safety_invalid` zero intents; it is not a result. Replaced it with one
  coordinated, timeout-bounded launcher and repeated an off/on/on/off ABBA
  sequence. Every accepted 20 s run had about 962 tracking decisions, 828-834
  exact target snapshots, 948-950 encoder states, 399 Pi states, zero invalid
  messages, and zero missed periods.
- In the first pair, enabling the qualified `0.5` feedforward gains worsened
  post-warm-up yaw RMS from 17.91 to 23.96 px (+33.8%) and p95 from 37.59 to
  44.69 px (+18.9%). Yaw rate limiting increased from 63.7% to 77.1%; command
  total variation was unchanged. The reverse-order pair confirmed no benefit:
  RMS changed from 18.64 to 19.74 px (+5.9%), p95 from 36.70 to 38.68 px
  (+5.4%), and acceleration limiting rose by 6.5 percentage points.
- Across both pairs, mean yaw RMS was 18.28 px with feedforward disabled and
  21.85 px enabled (+19.5%); mean p95 was 37.15 versus 41.69 px (+12.2%). The
  enabled estimator produced 0.152-0.174 rad/s feedforward RMS and peaks up to
  0.586 rad/s before the 0.2 rad/s final cap. It also continued to reject and
  reinitialize frequently, consistent with the earlier timing/replay audit.
- Serial accounting closed completely. Confirmation runs each admitted about
  3,760 commands; three queued motion writes were intentionally preempted by
  shutdown, with zero failed, uncertain, stale, or pending writes. Final audit
  found no controller, bridge, serial service, Pi runtime, streamer, or CH341
  owner. The persistent DeepStream service was neither restarted nor modified.
  Evidence is retained in the isolated candidate under
  `logs/feedforward_hil_20260924/`.

Decision: hardware execution of estimator feedforward is verified, but the
current qualified gains are rejected for live tracking efficacy. Keep the
feedforward path disabled for hardware use until source-time mapping is fixed,
estimator rejection/reinitialization is reduced, and a new candidate passes
the same causal ABBA gate without increasing limiter dependence. Do not tune
the real controller against simulated camera dynamics.

### 2026-09-26 - Source-time and camera-pose alignment hardware check

- Closed the known cross-host timing gap with a four-timestamp PC/Jetson
  monotonic-clock exchange. The PC streamer now serves the exchange on the
  configured `net.zmq_source_clock_sync` endpoint, and the Jetson controller
  maps each host frame timestamp into its local monotonic clock. It accepts a
  mapping only within five seconds of calibration and at no more than 5 ms
  uncertainty; unavailable/uncertain mappings suppress estimated velocity
  while retaining bounded position feedback. The controller records mapping
  source, frame age, uncertainty, and camera-pose age in its diagnostics.
- The PC capture thread now stamps frames when retrieved, before its latest-
  only queue; the simulator stamps the frame at the render boundary. This
  removes queue/encode/decode/inference time from the source timestamp.
  Sensor exposure-to-retrieval latency remains unmeasured for a real webcam.
- The bridge publishes its Jetson-local camera-state sample time. The
  controller retains a short history of the same render pose consumed by the
  simulated camera and interpolates it at the mapped frame time when forming
  absolute target LOS. This avoids combining an old image bearing with the
  newest gimbal angle. Recalibrating clock offset does not cause a duplicate
  Kalman update of the same source frame.
- Read-only LAN probes measured clock uncertainty around 1.6-2.5 ms. After
  normal streamer integration, the delayed exact-truth fixture had mean
  mapped frame age about 91 ms; the persistent DeepStream snapshot path had
  mean age about 124 ms in the same probe. The simulator fixture therefore
  adds a bounded 60 ms publication delay and keeps detector variation out of
  the controller comparison while real encoder motion drives the camera.
- The first corrected hardware attempt had only one Pi safety update because
  the prior Pi trial process had ignored soft timeout and held its session
  lock. The controller issued 927 `safety_invalid` holds; that run is excluded.
  The exact orphaned Pi process was stopped, and the coordinator now waits for
  Pi shutdown with a hard kill fallback. Subsequent trials had about 400 Pi
  safety states each, zero invalid controller messages, and zero missed ticks.
- In the initial old/mapped/mapped/old sequence, mapped timing lowered yaw RMS
  by 15.2% and 8.7%, and p95 by 22.3% and 14.5% respectively. It increased
  command total variation by 25-28% and acceleration limiting by about 6-8
  percentage points. After a same-frame offset-refresh fix, a further mapped
  run lowered RMS by 9.0% versus the old-timing baseline but remained below
  the 10% acceptance threshold.
- The final code, including host capture timestamping, was tested with matched
  20-second mapped feedforward-off/on trials. Post-warm-up yaw RMS was 31.70
  px off and 30.31 px on (4.4% improvement); p95 was 59.38 and 56.30 px
  (5.2% improvement). Feedforward-on increased yaw rate-limit fraction from
  81.4% to 83.7% and command variation by 5.1%. It still rejected 181 yaw
  updates and reinitialized 73 times. The on trial used mapped source time on
  all 965 tracking ticks; mapped frame age averaged 119.0 ms and clock
  uncertainty averaged 1.75 ms. Historical camera-pose interpolation was on
  average 5.79 ms from a recorded pose.
- Every accepted trial completed serial accounting. The final off/on runs
  closed 3,747/3,747 and 3,753/3,753 commands respectively, with zero failed
  or uncertain writes. The unloaded motors remained yaw-focused with the same
  `0.2 rad/s` yaw and `0.01 rad/s` pitch caps, no IMU/calibration/encoder-zero
  or parameter writes. The persistent DeepStream service remained active.
  Evidence and per-run diagnostics are under the isolated Jetson candidate's
  `logs/feedforward_clock_hil_20260926/`.
- The complete host suite passes 370 tests and 12 subtests; the focused
  Jetson suite passes 22 tests. Only the pre-existing PyGObject deprecation
  warning remains.

Decision: frame-time mapping and matching camera pose now work on the LAN and
were exercised with real gimbal motion. The current `0.5` feedforward gains
still fail the 10% RMS improvement gate and depend heavily on rate limiting;
they remain unqualified for live hardware tracking. The remaining work is to
reduce estimator innovation failures and qualify a lower-saturation policy
against real capture timing and held-out motion, without treating this
simulated target as detector-accuracy evidence.
Routine V2 hardware startup now scales feedforward to zero by default;
explicit `--study-feedforward-scale` with the hardware-validation
acknowledgement is required to exercise a nonzero gain in another trial.
Read-only `--check` confirmed effective gains of zero and the configured
source-clock endpoint. The final trace comparator confirms that the 4.4%
RMS improvement fails the 10% gate. Final process audit found no controller,
serial, or trial helpers active; the serial device was unowned and the
persistent DeepStream service was active.

### 2026-09-26 - Controller V3 foundation and timing audit

- Audited the active V2 control path. Its feedforward-off mode still uses a
  Kalman-predicted position error, not a raw PID baseline; the policy has no
  integral term and combines estimation, feedback, and limiting in one class.
- Found that PC source headers and RTP video are correlated by queue order,
  not exact in-band frame identity. DeepStream publishes timing rounded to
  milliseconds. Neither is acceptable as proof of capture time for a new
  feedforward controller. Host and Jetson Ethernet NICs expose no hardware
  PTP timestamps; software clock exchange must retain an offset interval and
  a separate drift bound rather than claim exact synchronization.
- Added isolated `jetson.control_v3.timing` for four-timestamp offset bounds,
  conservative source-age intervals, verified-frame gating, and local stage
  timings. Added `jetson.control_v3.pid`, a raw-bearing P/I plus D-on-gimbal-
  rate baseline with explicit antiwindup, limits, and loss/reset behavior.
  These modules have no network, serial, or motor command authority.
- Deterministic timing/PID tests pass 15/15 locally, including a minimal
  sign-check integrator fixture that does not qualify hardware gains. The remaining identity,
  LAN timing, replay, shadow, and hardware gates are documented in
  `docs/controller_v3_architecture.md`. V2 live behavior was not changed by
  this foundation slice.
- A read-only 50 Hz software-clock survey across the PC/Jetson Ethernet link
  collected 250 exchanges in five seconds. The median offset-interval width
  was 3.863 ms and the narrowest was 3.475 ms (at least +/-1.737 ms even in
  that sample). All observed intervals intersected, but this does not prove
  future drift or exact one-way latency. The bounded responder exited and
  released its port. Raw exchanges are retained on the Jetson candidate at
  `logs/controller_v3_timing_20260926/clock-exchanges.jsonl`.
- The complete canonical host suite passes 385 tests and 12 subtests after
  this isolated addition, with only the existing PyGObject deprecation
  warning. No V3 module was connected to a live controller or serial path.

### 2026-09-26 - Controller V3 exact frame identity canary

- Added an opt-in sender/receiver identity path, separate from deployed V2
  control. The host attaches frame ID and monotonic source nanoseconds to
  video buffers; the encoded RTP marker packet yields its actual SSRC and
  RTP timestamp. A dedicated ZMQ sender carries that mapping promptly over
  Ethernet. On Jetson, the jitterbuffer marker key and decoded DeepStream
  PTS are joined to the mapping by a bounded fail-closed correlator. The
  published V2 perception/control-observation schemas can carry verified
  source identity and nanosecond source time. Default FIFO behavior remains
  unchanged unless `--verified-rtp-headers` is selected at both endpoints.
- Isolated NVENC/RTP and Jetson DeepStream probes established reference-
  metadata propagation through the encoder, PTS matching through decode,
  and no false joins in a synthetic drop test. NVENC adds a large PTS offset,
  so appsrc PTS itself cannot be used as the cross-process identity.
- The first full canary found that `rtph264pay` emits most frame-ending
  packets in `GstBufferList`; a single-buffer probe found zero markers. A
  second canary exposed a one-render-tick header race. Both were corrected
  without changing the production runtime: the sender observes buffers and
  buffer lists, and a dedicated socket/thread transmits headers directly
  from the payloader queue.
- Final bounded canary: 240 host render frames at 30 fps, 241 marker headers
  sent without drops, 181 decoded DeepStream metadata frames, 181 verified
  snapshots, zero withheld/ambiguous joins, and all 181 subscriber samples
  retaining sub-millisecond source timestamps. The candidate ran from an
  isolated source tree and ports; the existing Jetson video service was
  restored and active afterward. No serial or motor control was used.
- This establishes frame association in the tested clean-LAN configuration,
  not clock synchronization or live controller readiness. Remaining gates:
  packet/header loss and reorder stress, measured drift and one-way timing
  bounds, versioned V3 PID replay/shadow, then bounded unloaded hardware PID
  validation. Kalman target-rate feedforward remains a later separate gate.
- The canonical host suite passes 395 tests and 12 subtests; only the
  pre-existing PyGObject deprecation warning remains. The candidate source
  tree does not carry the host test directory; the actual Jetson DeepStream
  canary above is its runtime validation for this slice.

### 2026-09-26 - Controller V3 raw-PID shadow replay

- Added a serial-free `ControlObservation` to `ControlIntent` adapter around
  the pure V3 PID. It accepts raw selected-target bearing and measured gimbal
  rate, but not target-rate prediction. Verified RTP identity, explicit PC and
  Jetson clock domains, conservative capture-age bounds, monotonic observation
  sequence/frame progression, and fresh safety/gimbal state are enforced.
  Every output is `mode=shadow`, expires at its issue time, and is never
  published to an actuator or motor process.
- Added a versioned synthetic eight-observation fixture with golden intents.
  It covers warmup, raw P/I/D terms, unverified-frame hold, recovery, target
  switch, and stale-frame hold. Altering the deliberately extreme target-rate
  field leaves raw-PID output unchanged. Additional tests cover missing clock
  drift bound, wrong clock domain, stale gimbal/safety input, sequence and
  frame regression. Focused V3 tests pass 31/31.
- Added a deterministic 200-frame identity stress test with independently
  lost and reordered headers/markers; it produced no false association.
  Actual transport loss/reorder and a defensible ongoing LAN drift bound are
  still pending. The fixture's zero drift is explicitly synthetic, not a
  measured property of the hardware clocks. No V3 live authority or gain
  qualification follows from this replay.
- The complete canonical host suite passes 403 tests and 12 subtests, with
  only the existing PyGObject deprecation warning.

### 2026-09-26 - V3 actual transport loss and longer clock survey

- Added a bounded, video-only sender probe that reuses the verified
  `GstVideoWriter`, on isolated high-numbered ports. It injects independent
  whole-frame RTP and header losses, sends no control command, and requires an
  explicit canary flag. Fixed the writer's appsrc EOS call to use the actual
  GObject signal and added a no-network regression test for clean shutdown.
- A severe 16/180 RTP-frame plus 13/180 header-loss run produced only
  109 decoded frames in one trial and none in a repeat. This exposed H.264
  keyframe/dependency and receiver-startup sensitivity; the zero-decoded run
  is not an identity validation. The service was restored after each trial.
- For the controlled acceptance run, started the Jetson candidate first and
  confirmed its UDP and header sockets were listening before video started.
  Of 180 generated source frames, four whole RTP frames (45, 90, 135, 180)
  and thirteen headers were deliberately dropped. The sender emitted 180
  keyed markers, sent 167 headers, and reported zero header backpressure.
  DeepStream decoded 175 frames, withheld 13 lacking source headers, matched
  and published 162 verified snapshots, with zero ambiguous joins. The
  subscriber received all 162, IDs increased from 1 to 179, and every
  snapshot retained sub-millisecond source time. There were no detector
  objects in these synthetic images; detector effectiveness was not tested.
  Report: candidate `/tmp/v3_rtp_synchronized_loss_report.json`.
- A separate 55-second PC/Jetson 50 Hz software-clock survey yielded 2,451
  valid four-timestamp exchanges. Offset interval widths were 3.332504 ms
  best, 3.711412 ms median, and 5.972871 ms maximum; all sample intervals
  intersected. That is window-specific consistency, not a certified future
  clock-drift bound. The V3 timing gate still refuses unbounded
  extrapolation. Raw exchanges: candidate
  `logs/controller_v3_timing_20260926/clock-exchanges-55s.jsonl`.
- Both hosts reported NTP synchronized at audit time. The PC chrony status
  reported an estimated +15.207 ppm frequency and 0.044 ppm skew; the Jetson
  timesync status reported +23.099 ppm frequency but no comparable skew
  bound. These daemon estimates are not a conservative cross-host bound on
  future monotonic-clock drift and were not fed into V3 timing.
- Production DeepStream was restored active; serial stayed unowned. No V3
  controller or hardware command process was started. Remaining gate:
  defensible oscillator-drift/clock-age policy, then live-data shadow PID
  with all intent output non-authoritative.
- The complete canonical host suite passes 404 tests and 12 subtests; the
  only warning is the existing PyGObject deprecation notice.

### 2026-09-26 - Controller V3 drift analysis and passive clock watchdog

- Clarified the earlier 55-second survey: its 2,451 valid exchanges spanned
  48.9996 seconds. Regression through all offset-interval midpoints suggests
  +4.338 ppm PC-minus-Jetson drift, while the lower-latency half suggests
  +0.869 ppm. Under the explicit constant-slope assumption, every four-
  timestamp interval permits slopes from -72.115 to +73.010 ppm. The
  disparity shows why midpoint trend alone is not a defensible limit.
- Extended the bounded read-only survey to at most ten minutes and ran it for
  five minutes at 50 Hz while the persistent video service stayed active.
  It retained 15,000 valid exchanges across 299.979 seconds. Interval width
  was 3.362741 ms best and 3.7754425 ms median. Midpoint regression gave
  +0.646 ppm; the lower-latency half gave +0.606 ppm. Constraints from all
  15,000 intervals admit constant slopes from -10.912 to +12.104 ppm.
  These are measured-window results, not a guarantee under future load,
  temperature, or NTP adjustments. Raw exchanges: candidate
  `logs/controller_v3_timing_20260926/clock-exchanges-300s.jsonl`.
- Added `tools.analyze_clock_drift` to reproduce both midpoint trends and
  interval-compatible constant-slope ranges, explicitly marking any subset
  used and reporting `future_drift_bound_established=false`. Updated the
  survey to report actual valid span, attempts/failures, and a 95% span-
  completeness check. The earlier truncated span would now be flagged.
- Added a pure clock watchdog with a missing-bound default that returns no
  controller mapping. An explicitly supplied bound is age-gated; exchange
  order or interval contradictions latch a fault until reset. This catches
  stale or grossly inconsistent timing but cannot prove future oscillator
  behavior from wide software-timestamp intervals. No configured limit was
  connected to V3 shadow or live control, and no motor process was started.
- The complete canonical host suite passes 415 tests and 12 subtests, with
  only the existing PyGObject deprecation warning.

### 2026-09-26 - Verified-video V3 raw-PID shadow canary

- Added `tools.shadow_v3_verified_video`, a bounded Jetson subscriber with no
  serial, motor, laser, or control-publish socket. It carries actual verified
  RTP frame identity and PC/Jetson timestamps into `ControlObservation`, but
  deliberately supplies a guaranteed moving synthetic target, zero gimbal
  state, and synthetic safety permission. The output is only an immediately
  expired `mode=shadow` intent. These synthetic inputs cannot qualify hardware
  gains or prove real closed-loop tracking.
- Ran isolated 720p30 CPU-sim video through the Jetson candidate DeepStream
  pipeline for 28 seconds while the production video service was paused.
  Sender emitted 360 RTP markers and 360 headers; DeepStream matched and
  published 300/300 decoded frames with verified source identity and no
  ambiguous or withheld joins. The selected YOLO engine produced 207 objects
  on 205 frames; those detections were intentionally not used by this PID
  canary. Pipeline steady rate was 30.147 fps after startup.
- Two simultaneous shadow subscribers each saw all 300 verified snapshots.
  With the default missing drift policy, all 300 decisions held
  (`clock_unavailable`) and no nonzero intent was produced. With an explicitly
  shadow-only, empirical 20 ppm test policy, 299 decisions reached raw-PID
  `tracking` and 298 produced nonzero shadow intents; one warmup decision held.
  Conservative source-age upper bounds were 44.166 ms median and 49.462 ms
  p95. The 20 ppm value exceeds the earlier five-minute constant-slope
  interval, but is *not* a certified future drift limit. Passing this canary
  does not authorize live motor output.
- Reports: candidate `/tmp/v3_shadow_video_pipeline.json`,
  `/tmp/v3_shadow_nopolicy.json`, and `/tmp/v3_shadow_empirical20.json`.
  Production service was restored active and serial stayed unowned. Focused
  canary/shadow/watchdog tests passed 15/15; the complete canonical suite
  passed 417 tests and 12 subtests, with the existing PyGObject warning.

### 2026-09-26 - V3 bounded clock-quality shadow policy

- A second read-only 50 Hz PC/Jetson clock survey ran for ten minutes while
  the production DeepStream video service remained active. It collected
  29,905 valid four-timestamp exchanges out of 29,915 attempts over 598.079
  seconds (99.68% span coverage). Offset-interval widths were 3.146 ms best,
  3.827 ms median, and 12.041 ms maximum; all intervals intersected in this
  window. Midpoint slopes were +0.093 ppm over all exchanges and +0.132 ppm
  in the narrow-latency half. A 3,000-sample subset admitted constant slopes
  from -5.471 to +5.886 ppm. None of these is a future drift guarantee.
  Raw evidence is in candidate
  `logs/controller_v3_timing_20260926/clock-exchanges-600s-active-video.jsonl`.
- Tightened the *shadow-only* capture-age cap from 500 to 80 ms and added a
  latching watchdog gate for an over-wide clock exchange. The initial 8 ms
  exchange-width cap was rejected because the active-video survey reached
  12.041 ms. The revised study policy uses 15 ms maximum exchange width,
  100 ms maximum clock-sample age, 80 ms maximum capture age, and a 20 ms
  mapping-uncertainty budget. With a deliberately conservative but still
  unqualified 1000 ppm drift assumption, the checked worst-case mapping
  interval width is 15.390392 ms. An over-budget combination fails at
  configuration time; stale, wide, or inconsistent exchanges cause a hold.
- In a bounded 720p30 verified-video re-test, 300/300 decoded frames retained
  source identity. The no-drift-policy shadow subscriber held all 300. The
  1000 ppm shadow subscriber tracked 298, held one during clock warmup, and
  correctly rejected one frame whose conservative age reached 86.050 ms.
  Upper capture-age p50/p95/p99 were 43.941/48.767/52.872 ms. No motor
  command was published; target, gimbal, and safety inputs remained
  synthetic. Reports are in candidate
  `logs/controller_v3_timing_20260926/v3_policy_*.json`.
- The 80 ms cap is a controlled study criterion, not a real-world target
  angular-speed requirement; physical camera exposure-to-retrieval delay is
  still unmeasured. The 1000 ppm parameter is a provisional stress envelope,
  not qualified across temperature or clock-service changes. Do not enable
  V3 motor authority based on this canary. Production video was restored
  active, serial was unowned, and the full host suite passed 422 tests plus
  12 subtests (existing PyGObject warning only).

### 2026-09-26 - Real IMX219 camera timing survey begun

- The Pi at `192.168.0.3` reports no attached camera. The Jetson has the
  physical IMX219 at `/dev/video0`, mode 4 (1280x720 at 60 fps). Production
  DeepStream remains RTP-input and control-free; it was paused only during
  bounded camera probes and restored afterward.
- Added a source-only `nvarguscamerasrc` probe that records GStreamer buffer
  PTS, pipeline clock, and source-pad arrival. A clean 12-second run delivered
  698 frames at 60.06 fps; steady PTS-to-pad latency was 0.103 ms median and
  0.119 ms p99. A separate four-second post-recovery check delivered 218
  frames at 60.10 fps. These values characterize the GStreamer timestamp
  boundary, **not** sensor exposure-to-delivery latency. The GStreamer PTS
  resolved as pipeline running time; its relation to sensor start-of-frame
  was not independently established by this probe.
- A direct Argus metadata experiment captured 321 valid frames over 10.665
  seconds at 30.01 fps before an abnormal shutdown left a truncated final
  record. Its preliminary, steady sensor-start-to-frame-acquire latency was
  21.796 ms median, 21.952 ms p99, 22.075 ms maximum; the Argus-frame-time
  to acquisition segment was 0.081 ms median. Argus reported 4.683 ms median
  exposure duration after warmup. This is **incomplete evidence**, and the
  frame rate did not match the deployed 60 fps mode. NVIDIA defines the
  metadata sensor timestamp as first sensor data arrival, not exposure start
  or exposure midpoint. See the
  [Argus API reference](https://docs.nvidia.com/jetson/archives/r35.3.1/ApiReference/classArgus_1_1ICaptureMetadata.html).
- The direct experiment stalled on cleanup. It was terminated by exact PID;
  a subsequent retry failed to open the sensor. The Argus daemon was restarted,
  and the supported GStreamer path then passed the four-second health check.
  The failed direct probe source and binary were removed; raw partial samples
  remain in candidate
  `logs/controller_v3_timing_20260926/argus_sensor_timing_12s.jsonl` and
  `tools.analyze_argus_sensor_timing` labels the result incomplete. Next:
  obtain sensor-start metadata from the working GStreamer path or a cleanly
  shutting-down Argus consumer, then repeat at 60 fps and characterize
  exposure timing before changing the V3 capture-age policy. The canonical
  suite passed 425 tests and 12 subtests (existing PyGObject warning only).

### 2026-09-26 - Real IMX219 60 fps sensor-to-pipeline survey completed

- Replaced the unstable direct-Argus experiment with a bounded, source-pad
  `nvarguscamerasrc` probe that reads the plugin's per-buffer sensor frame
  number and sensor timestamp metadata. The metadata timestamp denotes first
  data arrival from the sensor, **not** optical exposure start or midpoint.
  Each sample also records GStreamer PTS and local monotonic source-pad time;
  the analyzer rejects non-monotonic or implausible clock pairings. This
  survey does not measure optical exposure timing.
- The 60-second auto-exposure run exited cleanly: 3,583/3,583 frames had
  plausible sensor timestamps, with zero sensor frame-number gaps and 60.046
  sensor fps. After a two-second warmup, sensor-start to source pad was
  6.822 ms median, 7.470 ms p95, 7.530 ms p99, and 7.671 ms maximum.
  Raw samples are in candidate
  `logs/controller_v3_timing_20260926/gst_argus_sensor_meta_60s_auto.jsonl`.
- Two clean 15-second fixed-exposure checks commanded 5 ms and 15 ms.
  Each delivered 879 frames at 60.05 fps with no sensor frame-number gaps.
  Sensor-start to source-pad median/p99/max were 6.722/6.999/7.103 ms
  at 5 ms and 6.793/7.024/7.363 ms at 15 ms. Thus the observed source-pad
  segment barely changed under these shutter commands; this is **not** an
  estimate of exposure-to-pad latency. Raw samples are in candidate
  `logs/controller_v3_timing_20260926/gst_argus_sensor_meta_15s_{5,15}ms.jsonl`.
- A separate 25-second live-camera DeepStream run processed 1,466 frames at
  60.048 source fps; all 1,466 source/decode, infer-input, and infer-metadata
  PTS records matched, with no unmatched records. Its steady pipeline rate
  was 60.108 fps. Source-pad to inference input was 0.166 ms median and
  0.182 ms p95; inference and metadata took 10.750 ms median and 10.848 ms
  p95. These are separate stage distributions, not a measured joint
  sensor-to-detection percentile. Report is in candidate
  `logs/controller_v3_timing_20260926/argus_deepstream_25s.json`.
- No motor or serial process was started. The production video service was
  restored active after each bounded run. Current Argus-mode perception still
  publishes a GStreamer-relative source clock and no verified source
  identity/sensor start timestamp, so this measurement does **not** make
  real-camera V3 capture age valid. Propagating sensor frame identity and its
  timestamp into the controller's verified timing contract remains separate
  implementation work. A physical optical stimulus would be needed to
  measure exposure-to-sensor-data timing directly.

## 2026-09-26 — isolated V3 PID yaw hardware verification

- The Pi manual-state stream was observed at the Jetson controller endpoint
  before live work: `active=false`, `emergency=false`, and
  `control_cmd_enabled=true`. The bounded trial kept the bridge as sole serial
  owner, 100-ms firmware-timed F6 stop, 50-ms intent validity, 0.15-rad yaw
  travel guard, and zero pitch command. All hardware processes released the
  serial port afterward.
- Full tests on the isolated host stage passed: 432 tests, 12 subtests at
  `29aecabd55c32efc8e7ef95bb68642e704ce2a98`.
- Initial `first18` run was rejected: 667/900 ticks held on absent optional
  encoder rate, with no measured motion. Fixed the local trial to accept a
  fresh encoder angle when rate is unavailable; zero derivative is recorded
  explicitly on those samples.
- Corrected `pose18` run tracked 899/900 ticks and physically followed
  `0 → +0.06 → -0.06 → 0` rad yaw references. Final encoder error from home
  was 0.00422 rad; serial feedback recorded zero write failures and zero
  uncertain writes. Settled errors were bounded but nonzero because the
  integer-RPM F6 command format at 1:1 gearing rounds every requested rate
  below 0.10472 rad/s to zero. This is a motor-command resolution boundary,
  not a full two-axis or live-video V3 acceptance. Details and remaining
  gates are in `docs/controller_v3_architecture.md`.
- A matched P-only run retained 899/900 tracking ticks and ended 0.00153 rad
  from home; its settled errors were slightly lower than with intermittent
  derivative feedback. A subsequent bounded P-only plus existing
  `SpeedCommandDither` trial was **rejected**: settled yaw oscillated across
  0.066–0.069 rad, and mean settled error rose to about 0.018 rad. Both runs
  had zero serial write failures. Integer-RPM quantization is real, but the
  naive workaround exposed a software timing/priority/coalescing problem;
  hardware-only bottleneck closure has **not** been reached. Pitch remains
  untested due persistent ~2.52-rad disagreement between its two encoder
  readings; live-video V3 timing remains a separate gate.
- A 20-ms firmware-timer dither repeat reduced but did not remove the limit
  cycle. The corrected run tracked 899/900 ticks, but settled mean errors
  remained 0.0138/0.0118/0.0110 rad, worse than plain P-only, with 217
  superseded and 45 preempted serial commands. A first launch with a partial
  YAML override failed before motion because config sections are replaced,
  not recursively merged. The second launch used the full original hardware
  override with only `intent_command_runtime_ms` changed to 20. No write
  failures or uncertain writes were reported. This confirms that changing the
  firmware timer alone is insufficient; no dither variant is accepted.

## 2026-09-26 — bounded two-axis video/HIL controller run

- The historical September 24 paired-pitch test showed opposite-signed raw
  pitch counts with magnitudes within 3.6% over its run. The absolute
  pitch-A/B angle warning was therefore not used to keep pitch disabled. An
  isolated HIL override enabled yaw and pitch at 0.2 rad/s, retained 100-ms
  firmware-timed F6 commands and Pi manual safety, and imposed hard yaw
  `[-2.9, -1.9]` and pitch `[0.3, 1.95]` rad limits. Its SHA-256 is
  `c0f2428264d28f8e40a0746c6e1037e0632d48428c65203dab720bfc7f30e571`.
- A CPU-rendered 0.35-m drone followed a deterministic horizontal and vertical
  path with camera pose driven only by measured encoder `CamState`. Exact
  simulator truth, not detector output, drove the V2 controller; video still
  traversed passive DeepStream. Fixture SHA-256 is
  `db4051b87d840024c100379edef9d9ba225402b907f28f0a6f3c6fe39e4a64d4`.
  Feedforward was zero. This does not qualify detector recall, return UI, or
  V3 video timing.
- The first 12-second canary had 581 tracking and two startup safety-hold
  ticks, zero invalid messages, and zero missed periods. Yaw and pitch-A
  moved, but pitch-B held at 1924–1925 raw counts. The longer run was withheld.
- A direct unloaded B-only check then used repeated 100-ms-timed F6 commands
  at representable 0.2 rad/s. B moved 1925 → 1675 counts and returned to
  1928; A stayed at `-4632`. The final zero-rate F6 returned status zero,
  but the `finally` F7 stop was sent. Three subsequent read-only probes found
  stable stopped counts. No calibration or persistent parameter write occurred.
  A permanently dead B encoder/magnet is not supported by this result; an
  intermittent enable/command-path or driver state remains possible.
- A second 10-second canary restored paired motion: A changed `-4632 → -4730`
  and B `+1928 → +2028`, net magnitudes 98 and 100 counts. A passive serial
  observer captured 77 nonzero B F6 commands reaching the wire, with zero
  failed or uncertain writes. The exact recovery mechanism is unproven.
- The final 20-second bounded video/HIL run completed 972 tracking ticks and
  six startup safety holds, 864 gimbal states, 399 Pi states, zero invalid
  messages, and zero missed periods. Pitch motors moved in mirrored raw
  directions during every sampled five-second interval: A/B magnitude changes
  were 228/238, 169/167, and 234/242 counts. These interval differences of
  roughly 1–7% are not a guarantee of instantaneous synchrony. Serial
  accounting closed 3,807/3,807 admitted commands: 3,252 wire-sent, 553
  superseded, two preempted, zero failed or uncertain. Exact-target norm
  error fell from 66.41 px mean over the first 50 tracking ticks to 20.58 px
  over the last 50; whole-run RMS was 34.31 px. This is bounded system
  operation, not detector-accuracy or real-camera tracking qualification.
- Afterward, all three motors reported status `1` and stable counts across
  three reads. The CH341 had no owner, controller/streamer/Pi trial processes
  exited, and passive DeepStream remained active. Evidence resides under
  `/home/idcs/idcs-devtools/evidence/two_axis_{canary12,canary10_events,verify20}/`
  on Jetson, matching host `idcs-devtools/evidence/` directories, and
  mirrored trace/log files in the local external toolkit.

Decision: the requested bounded two-axis video/HIL run succeeded after a
pitch-B dropout and direct timed B-only recovery. Do not assume the first
dropout is permanently fixed. Before a longer unattended or production run,
verify B enable acknowledgement and enforce a relative count-change watchdog.
The existing absolute secondary-pitch warning has an origin/sign error and
does not measure paired-motion synchrony.

### Guarded follow-up (same date)

- Added trial-only tools outside the repo: `preflight_pitch_enable.py` checks
  F3 enable ACK byte `1` for yaw/pitch-A/pitch-B before the serial service
  starts; `guard_pitch_pair.py` observes 0x31 replies without opening the bus
  and fails a 0.8-s interval if relative raw pitch count changes cease to
  mirror. The launcher now aborts the controller and bridge when the guard
  fails. The first launch failed at import before opening serial; corrected
  `PYTHONPATH` in the external launcher and reran.
- The guarded 20-second run **failed closed** after 11.52 s of controller
  operation (553 tracking ticks, six startup safety holds, zero invalid
  messages or missed periods). Preflight F3 ACK was `[1]` and F1 status `1`
  for all three axes. The guard observed 21 valid windows before pitch-A
  changed `-54` counts while B changed only `-1` in a 0.8-s window, exceeding
  the 21-count paired-motion tolerance. The preceding windows included
  `+86/-82`, `+134/-141`, `+115/-116`, and `-84/+87` raw counts.
- Serial accounting was 2,323 admitted, 2,006 wire-sent, 317 superseded,
  zero write-failed or wire-uncertain; the B F6 commands near abort reported
  reply confirmation. However, the serial service validates F6 reply length,
  not its status byte, so this does **not** prove command acceptance. A single
  B encoder-query deadline retry occurred much earlier. Startup enable
  failure is ruled out; F6 status rejection, driver/firmware, encoder, or
  motor-side behavior remain unisolated. After abort, read-only counts were
  stable (yaw 5700, A about -4543, B 1854), all statuses `1`, no CH341 owner,
  and no trial Python process remained. Evidence is in Jetson
  `/home/idcs/idcs-devtools/evidence/two_axis_guarded20b/`.

Decision: the earlier 20-second success is not repeatable enough for
unattended paired-pitch operation. The guard correctly rejected a real
mid-run mismatch. The V2 bridge currently requires and commands both pitch
motors; simply changing YAML cannot omit B. A yaw+pitch-A fallback therefore
needs an explicit single-pitch control path and separate bounded validation.

### Pitch-A-only fallback verification

- Added an explicit `--pitch-a-only` bridge mode (also represented by
  `gimbal.pitch_motor_b_enabled: false`) with pitch-A authority required. It
  omits B enable, rate, and bridge shutdown commands and rejects calibration,
  encoder-zero, and parameter writes in this mode. The bridge was deployed as
  an isolated Jetson devtool copy; the dirty candidate repository was not
  overwritten. The preflight ACKed yaw/A only, stopped and disabled B, and
  the passive guard rejected nonzero B F6/F3-enable events or B movement.
- Local tests: 413 passed, five skipped, two deselected, 12 subtests passed;
  focused bridge tests: 24 passed. The 10-second unloaded video/HIL canary
  had 479 tracking ticks, zero invalid messages or missed periods. Pitch-A
  spanned 397 raw counts while B held exactly at 1854. The guard reported
  20 valid windows and no failure.
- The 20-second verification completed 971 tracking ticks, three startup
  safety holds, 934 gimbal states, 400 Pi states, zero invalid messages or
  missed periods. Pitch-A spanned 480 raw counts; B remained exactly at 1854
  across 32 guard windows. Serial accounting closed 2,862/2,862 admitted:
  2,749 wire-sent, 113 superseded, zero failed/uncertain. Exact synthetic
  target-error RMS was 27.42 px (horizontal 26.14, vertical 8.30). This is
  encoder-driven simulated-camera operation with simulator truth driving the
  controller, not learned-detection or real-camera qualification.
- After the run, all motor statuses were `1`; yaw counts were stable at 5735,
  A at about -4548, and B at 1854 across three read-only checks. No trial
  process owned the CH341. Host streamer and Pi runtime exited; passive
  DeepStream remained active. Jetson evidence is at
  `/home/idcs/idcs-devtools/evidence/two_axis_pitch_a_{canary10,verify20}/`;
  the host has matching streamer/Pi evidence. The local external toolkit
  mirrors `pitch_a_verify20_trace.jsonl`.

Decision: the requested bounded yaw+pitch-A fallback test passes, with B
omitted from motion. Do not treat this as validation of paired-pitch hardware
or deployment of the isolated fallback to the canonical Jetson candidate.

## 2026-09-27 — V3 isolated PID and Kalman-rate feedforward hardware study

- Extended the bounded Jetson-local V3 PID trial to select yaw or pitch-A,
  preserve independent 0.15-rad active-axis / 0.03-rad idle-axis travel
  guards, and expose Kp while keeping Ki=0. The pitch-A-only bridge, F3
  preflight, B-motion guard, Pi safety stream, 50-ms intent validity, and
  100-ms firmware-timed F6 stop remained in place. V3 trial, PID, timing,
  and estimator code ran from an isolated `idcs-devtools` overlay; the dirty
  Jetson candidate repository was not overwritten.
- P-only 18-second steps: yaw Kp=8 had 892/900 tracking ticks, 0.01793-rad
  whole-run RMS, and 0.00690-rad final home offset. Pitch-A Kp=8 had
  897/900 tracking ticks, 0.02131-rad RMS, and 0.01227-rad final offset;
  pitch-A Kp=4 had 896/900 tracking ticks, 0.01801-rad RMS, and 0.00345-rad
  final offset. All three B guards passed with B fixed at 1854 counts.
  Kp=8 yaw and Kp=4 pitch-A are provisional P-only baselines, not claims
  that the integer-RPM near-zero command resolution is solved.
- Added a separate timestamped constant-velocity Kalman target-rate estimator.
  It resets on target switches or discontinuities, rejects stale/future
  samples, and requires warmup. The PID receives its rate contribution as an
  explicit feedforward input; P/I/D/FF and combined command are logged
  separately, with the same rate and slew limits applied to the sum. The
  deterministic local target is a 0.06-rad, 3-second sine with an explicit
  60-ms synthetic observation delay. This does not assert real camera timing.
- Matched 20-second unloaded moving-target trials, scored at 4–19 s against
  exact *current* synthetic target truth (750 samples each):

  | Axis / P gain | FF scale | Truth RMS | p95 absolute error | Tracking ticks |
  | --- | ---: | ---: | ---: | ---: |
  | Pitch-A / 4 | 0 | 0.02711 rad | 0.04273 rad | 992/1000 |
  | Pitch-A / 4 | 0.5 | 0.01769 rad | 0.03034 rad | 996/1000 |
  | Yaw / 8 | 0 | 0.01671 rad | 0.02842 rad | 993/1000 |
  | Yaw / 8 | 0.5 | 0.01228 rad | 0.02358 rad | 996/1000 |

  Pitch-A improved about 35% RMS and yaw about 26% RMS in these matched
  trials. The estimator was valid in all scored samples; FF RMS was about
  0.0444 rad/s for each on run. B stayed at 1854 counts, guards passed, and
  both on runs had zero failed or uncertain serial writes. The yaw on run
  increased rate-limited fraction from 2.1% to 3.6%, which should be watched
  in broader trajectories. Traces and logs are under Jetson
  `/home/idcs/idcs-devtools/evidence/v3_single_{pitch,yaw}_*`; local mirrored
  traces and `analyze_v3_sine.py` are in the external toolkit.
- Local suite after implementation: 417 passed, five skipped, two deselected,
  12 subtests passed. The V3 estimator and feedforward limiter have direct
  deterministic tests. These trials validate isolated hardware response, not
  the V3 video path: observation timestamps were generated on the Jetson,
  not mapped from PC frames or camera exposure. V3 video control remains
  shadow-only; next is fail-closed integration with verified frame identity,
  bounded clock mapping, live observation assembly, and matched video/HIL
  off/on tests. Do not infer that the 0.5 FF gain transfers to detection noise
  or a different target-motion spectrum.
- A separate simultaneous yaw+pitch-A V3 trial then exercised shared serial
  scheduling. The 10-second canary tracked 497/500 ticks. Matched 20-second
  feedback-only and FF=0.5 trials each tracked 996/1000 ticks. Over the same
  4–19 s exact-truth window, yaw RMS changed 0.01648 → 0.01306 rad and
  pitch-A RMS 0.02684 → 0.01721 rad; p95 absolute errors changed
  0.02968 → 0.02340 and 0.04258 → 0.02977 rad respectively. B remained
  fixed at 1854 raw counts, the guard passed 32 windows, and the on run's
  serial service closed 2,579/2,579 commands with zero failed/uncertain.
  The combined controller ran from `jetson/control_v3/dual_pid_trial.py` in
  the isolated overlay; local suite passed 419 tests, five skips, two
  deselections, and 12 subtests.

The V3 *hardware-control* PID and 0.5 estimator-rate FF baseline is now
verified for this controlled unloaded sine and step family, including shared
bus operation. It is not yet V3 video-driven control: the full video path
requires a causal PC→Jetson clock bound, Jetson receipt/observation stamps,
and camera pose aligned to the frame's source time before target-world-rate
feedforward is valid. Do not reuse the Jetson-local 60-ms timestamp as a
substitute for those measurements.

A held-out slower four-second, 0.06-rad sine repeated the simultaneous
off/on comparison without retuning PID or FF. Over 750 scored samples at
4–19 s, yaw exact-truth RMS fell from 0.01373 to 0.01095 rad and pitch-A
from 0.02337 to 0.01681 rad; p95 errors also decreased on both axes. The
FF-on run tracked 994/1000 ticks, B stayed at 1854, the guard passed 32
windows, and serial accounting had zero failed or uncertain writes. This
strengthens the bounded local-hardware conclusion across two motion
frequencies, but does not qualify real camera timestamps or learned detection.

For the V3 video boundary, `CameraPoseHistory` now has a pure, tested
frame-time alignment primitive. It refuses captures not wholly bracketed by
encoder samples, over-wide mapped clock intervals, and excessive angular
uncertainty; it does not extrapolate a camera pose. The local suite passes
422 tests, five skips, two deselections, and 12 subtests after this addition.
No V3 video motor authority was enabled. A bounded V3 video/HIL actuation
trial still needs an operationally justified PC-to-Jetson clock-drift bound
or an explicit decision to use an empirical, test-only bound; the latter
would not qualify production real-camera timing.

2026-09-27 V3 rendered-video shadow integration: added measured Jetson
receipt/observation stamps on exact-frame simulator snapshots, fail-closed
capture-time pose bracketing, and a separate target-world-rate Kalman path.
The host simulator copy initially lacked the already-local
`source_identity_verified=True` field; all ten initial frames were correctly
rejected. A file comparison showed this was the only host/local difference,
so that one-field source update was deployed to the host. In the subsequent
15-second shadow run, 300/300 snapshots passed identity verification,
298/300 PID timing decisions tracked, and feedforward was ready on 242/300.
In a second 15-second shadow comparison, 370/370 snapshots passed, 369/370
PID decisions tracked, feedforward was ready on 271 and held on 92 stale
samples (plus startup/bracketing warmup). All 92 stale samples applied zero
feedforward. All 271 ready samples populated a nonzero explicit FF term;
only 15 changed the final command by >0.001 rad/s because this static-camera
fixture saturates the 0.2-rad/s rate cap for most frames. This demonstrates
the timing/estimation/fallback wiring, not closed-loop efficacy or video
motor readiness. The pose and safety inputs in this shadow utility are
synthetic; it never publishes an intent or opens serial. Reports and traces
are under Jetson `/home/idcs/idcs-devtools/evidence/v3_video_shadow*`, with
mirrors in local external `idcs-dev/evidence`. The local suite passed 427
tests, five skips, two deselections, and 12 subtests. The host stream and
shadow process stopped, serial was unowned, and DeepStream remained active.

Next gate remains a bounded, measured-encoder V3 video HIL run. Replace the
synthetic pose/safety shadow inputs with live sampled data, retain the
source-clock and encoder-bracketing holds, and qualify the clock drift bound
before granting video motor authority. Then compare matched FF-off/on
trials against exact simulator target truth. The present shadow result must
not be called successful tracking or used to tune the hardware PID.

The measured-encoder shadow then subscribed to the read-only gimbal bridge
while the rendered simulator consumed the same CamState stream. The first
15-second run received 325 verified frames and 636 CamState updates but
only 47 PID decisions tracked: the bridge legitimately omitted yaw/pitch
rate fields on many 50-Hz publications when no new encoder slope was
available. V3 P-only incorrectly treated those optional rates as mandatory.
The boundary now requires measured rate only when either D gain is nonzero;
it never synthesizes a nonzero rate. On repeat, 383/391 PID decisions tracked
despite 335 frames missing at least one rate; maximum measured gimbal age
was 20.48 ms. Estimator readiness was 210/391 because its 120-ms stale
cutoff was stricter than the video PID's 150-ms capture-age gate. Matching
those gates while preserving a hard stale hold produced 393/396 PID tracking
and 389/396 FF-ready decisions in the final 15-second shadow. Of the 389
ready frames, 164 had a final command difference >0.001 rad/s between
PID-only and PID+0.5 FF; commands remained immediately expired shadows.
The final run received 736 CamState updates, had zero invalid states,
and maximum measured gimbal age 20.43 ms. The captured serial-event stream
had only 555 encoder (`0x31`) and 11 F1 query sends, no F3/F6/FD motion
commands after subscription. The bridge was explicitly read-only, and the
serial service's safety startup stop is not counted as motor authority.
The final local platform-compatible suite passed 430 tests, five skips,
two deselections, and 12 subtests; `git diff --check` reported no whitespace
errors. After the run, the streamer, bridge, serial service, and shadow
runner were stopped; the TTY was unowned and passive DeepStream remained
active.
Evidence is under Jetson
`/home/idcs/idcs-devtools/evidence/v3_video_pose_shadow*`, mirrored in
the local external toolkit. This qualifies timing and controller *wiring*
under a static mount, not moving-camera closed-loop performance.

The live-video gate still needs an operationally justified inter-machine
drift bound (the shadow's 1000-ppm value was an empirical study assumption),
real manual/safety input, and a bounded V3 motor-authority runtime with
matched moving-camera FF-off/on trials. The host simulator uses the bridge's
render-prediction pose when available; measured encoder pose is not always
identical to the rendered pose at the source frame. That alignment error must
be characterized during moving-camera HIL before claiming FF efficacy.

2026-09-27 V3 fixed-rate video runtime preparation: added a 50-Hz controller
process, asynchronous 20-Hz four-timestamp clock poller, strict Jetson
receipt/observation stamping, real Pi manual-state and measured CamState
assembly, separate Kalman target-rate FF, explicit FF-off/0.5 selection,
and short-lived live-intent candidates. Shadow is the default and publishes
no intent. The live path requires separate empirical-test-clock and unloaded
hardware acknowledgements; `--check` opens no socket. A pure controller
test verifies zero-rate live candidates on frame-identity/safety failure and
a projected 0.15-rad trial travel envelope. Live HIL requires render-pose
alignment, because the host sim camera uses the bridge's `render_pan/tilt`
when present; the real-camera mode retains encoder-pose alignment. Render
predictions older than 100 ms are rejected for FF.

The first 15-second fixed-rate FF-on shadow, with real Pi and measured
encoder input, ran 749 ticks with one missed period but held 629 for the
150-ms capture-age policy. The trace's mapped capture-age upper bound was
169 ms median, 197 ms p95, 214 ms p99, one 262-ms outlier. This was a real
timing failure, not a clock-exchange or PID success. An explicit test-only
250-ms capture-age gate (also used as the Kalman sample-age cap) then tracked
738/750 ticks, FF ready on 726, zero missed periods; capture age p95 was
190 ms and max 243 ms. This is a shadow policy study, not production timing
qualification. Captured serial events were only encoder/F1 queries.

A dedicated guaranteed-selected moving drone fixture was then constrained
from observed rendered geometry, not assumed world coordinates. Its first
0.08-m horizontal path projected to about +/-0.21 rad, beyond the 0.15-rad
trial travel envelope. Narrowing to +/-0.035 m produced about +/-0.10 rad.
Its initial 0.12-m/s path could exceed the 0.2-rad/s rate cap at the actual
scene depth, so speed was reduced to 0.045 m/s. The final shadow had yaw
bearing range -0.077 to +0.073 rad, pitch -0.023 to +0.032 rad, and
estimated yaw target speed p95 0.056, max 0.061 rad/s. The render-aligned
FF-on fixed-rate run tracked 747/750 ticks, FF ready on 739, with no missed
periods and no motor publisher. An FF-off shadow on the same feasible fixture
tracked 747/750 ticks; neither shadow can establish closed-loop efficacy.
The latest local platform-compatible suite passed 441 tests, five skips,
two deselections, and 12 subtests.

Guarded external HIL wrappers now exist under `idcs-dev/` for a 10-second
canary and matched 20-second FF-off/on runs. They require an explicit
`test_only_1000ppm` argument, check process/TTY ownership, use the exact
fixture and pitch-A-only override, start the Pi safety runtime and F6-timed
serial service, omit B motion, watch B with the independent guard, and
terminate with zero-rate/shutdown cleanup. Their shell syntax and rejection
of an unacknowledged clock policy were checked; they have **not** been run
with motor authority. The empirical 1000-ppm drift assumption requires an
explicit user choice for unloaded test-only HIL and would not qualify a
production real-camera controller. The moving-camera render/encoder timing
error and matched frame-unique bearing RMS must be measured in those live
off/on trials before the V3 hardware-video goal can be claimed complete.

2026-09-27 stationary-target camera-motion check: a guaranteed-selected
stationary drone was rendered while synthetic CamState yaw oscillated
by +/-0.04 rad. The first non-actuating run inferred a spurious target
yaw speed of 0.080 rad/s median (0.115 p95). Investigation found that
the simulator's 60-degree vertical FOV (91.49-degree horizontal at this
aspect ratio, fx 935.31 px) disagreed with the real-camera control
configuration's 73/135-degree FOV. The V3 video runtime now requires
an explicit simulator vertical FOV in render-pose mode and derives the
in-memory intrinsics from the active resolution, without changing the
persistent real-camera control configuration. With that calibration,
the same 15-second shadow ran 750 ticks, 878 snapshots, 741 FF-ready
decisions, zero missed periods, and no motor authority. Absolute
spurious yaw-rate estimate fell to 0.00188 rad/s median and 0.00352
p95 (one 0.0249 startup outlier; after 4 s max 0.00568). This validates camera-motion subtraction
under the stationary fixture, but not moving-camera hardware FF
efficacy. The live matched FF-off/on HIL gate remains pending the
explicit empirical-clock test choice and actual motor-authority run.

The calibrated moving-drone fixture was then rerun without motor authority:
749/749 fixed-rate ticks (one scheduler miss), 746 tracking decisions,
739 FF-ready decisions, 487 verified snapshots, and 299 Pi manual/safety
states. Absolute target yaw-rate estimate was 0.0163 rad/s median,
0.0237 p95, max 0.0258; raw yaw bearing error peaked at 0.0327 rad.
The reduced rate versus the pre-calibration shadow is consistent with
the corrected pixel-to-angle scale. This remains an open-loop shadow, not
evidence that FF improves closed-loop tracking.

The matched-trial analyzer now also rejects a live trace if calibrated
simulator intrinsics or the explicit test-only clock policy are absent,
the cadence misses more than 1% of ticks, fewer than 90% of ticks track,
any tracking tick lacks a verified capture-time interval within the 250-ms
gate, any live intent lacks a <=50-ms lease, FF-off applies nonzero FF, or
FF-on fails to apply nonzero FF on at least 100 tracking ticks. It reports
clock-verified tracking ticks, capture-age p95, and actually applied FF
ticks alongside unique-source-frame RMS. These gates prevent a matched
score from being mistaken for a timing- or FF-qualified trial.

2026-09-27 user-approved unloaded test-only 1000-ppm V3 video/HIL: the first
10-second FF-off canary exposed one over-wide software-clock exchange; the
watchdog latched it, holding 199/500 ticks. It also exposed pitch command
quantization: Kp 4 gave sub-1-RPM pitch demands that encoded as zero RPM.
The clock poller now discards an over-wide exchange and requires two fresh
clean exchanges before resuming, while drift contradictions remain latched.
The trial-only pitch Kp is explicit and was raised to 8 under the unchanged
0.2-rad/s rate and 0.15-rad travel caps. A second 10-second canary tracked
491/500 ticks with zero missed periods and max exchange width 6.33 ms;
pitch-A spanned 320 encoder counts, pitch-B held at 1855, and serial had
no failed or uncertain writes. The independent pitch guard and analyzer
were corrected to decode the full 12-bit F6 RPM field rather than just
its low byte.

Two order-reversed 20-second FF-off/on hardware-video comparisons then
passed the safety/timing gates with the same fixture, config digest and
Kp 8/8. First pair: off yaw/pitch unique-frame RMS 0.02592/0.02306 rad
(431 frames), on 0.02712/0.02330 (438), +4.65%/+1.05% worse. Reverse
pair: off 0.02639/0.02211 (439), on 0.02763/0.02462 (429),
+4.69%/+11.31% worse. FF was actually applied on 987 and 990 ticks;
the off runs applied none. All had zero missed control periods, 992-998
tracking ticks per ~1000, capture-age upper p95 148-155 ms, hundreds
of confirmed yaw and pitch-A motion writes, pitch-A span 301-331 counts,
pitch-B unchanged at 1855, and no failed/uncertain serial writes. This
validates motor authority, separation and fail-closed timing, but **does
not validate FF efficacy**. On runs saturated the 0.2-rad/s rate cap more
often, so estimator/actuator interaction remains under investigation.

A separate non-actuating moving-drone plus sinusoidally moving-camera
study logged capture-time world-angle measurements. Against a centered
six-frame finite-difference reference over 529 unique frames, Kalman
yaw/pitch rate mean absolute error was 0.00305/0.00313 rad/s with few
opposite-sign samples. This makes a gross estimator sign reversal unlikely,
but cannot establish performance with hardware-driven camera pose.

The first live-video pairs above subsequently revealed a simulator pose
transport error, not merely Kalman tuning: the PC rendered each frame from
the last CamState it had *received*, while Jetson interpolated a newer
bridge pose at the nominal source timestamp. With hardware-driven camera
motion, the capture-time target-world-angle finite-difference comparison
showed yaw/pitch Kalman-rate errors of 0.0274/0.0236 rad/s mean absolute
and 118 opposite-sign samples per axis out of 551. The host simulator now
attaches the exact relative camera pose it used to render each guaranteed-
truth frame plus the applied CamState's Jetson timestamp. V3 peels these
HIL-only fields before validating against the untouched dirty Jetson V2
schema. Live HIL requires the exact pose, a <=100-ms applied-state age,
verified source frame identity, and the existing mapped capture-time gate;
missing/stale metadata sends a zero-rate hold. The host's prior source
files were preserved under `idcs-devtools/evidence`; the Jetson candidate
`common/perception.py` was **not overwritten** after safety review blocked
that deployment. The isolated V3 overlay and hash manifest were updated.

Non-actuating smooth-camera/shadow and a 10-second unloaded motor canary
verified the exact-frame path. In the motor canary, 318 unique frames gave
Kalman-rate mean absolute errors 0.00098/0.00197 rad/s yaw/pitch against
capture-time finite differences (zero yaw sign errors); 487/500 ticks
tracked, ten explicitly held for pose freshness, pitch-A spanned 277
counts, and pitch-B stayed fixed. The formerly false motion estimate is
therefore corrected in the hardware-driven video path.

Two matched exact-pose 20-second FF-off/on pairs passed source identity,
clock, short-lease, serial, pitch-B, and two-axis motion gates. One pair
improved unique-frame yaw/pitch RMS by 12.8%/19.5%; the reverse-order pair
worsened it by 4.5%/16.3%. The contradiction prompted within-run
crossovers rather than a claim of efficacy. Each of two 30-second runs
switched FF in three 10-second blocks (off/on/off or on/off/on), discarded
the first two seconds after each switch, and pooled one unique error per
source frame. On the original cornered path, balanced three-on/three-off
blocks changed yaw RMS 0.02765 -> 0.02742 rad (-0.84%) and pitch
0.02343 -> 0.02356 (+0.55%); 1,299 frames were scored. All 2,894
tracking ticks across both runs used verified clock bounds, pitch-B held
at 1855, pitch-A moved 296-317 counts, and no failed/uncertain writes
occurred. A separate smooth eight-waypoint 3D loop was verified in shadow
(target-rate magnitude <0.025 rad/s on both axes), then with a 10-second
two-axis motor canary. Its reverse-order 30-second crossovers scored
1,241 frames: yaw RMS 0.02725 -> 0.02757 (+1.15%), pitch
0.02064 -> 0.01959 (-5.09%). They tracked 1,401 and 1,420 of 1,499/1,500
ticks, had at most one missed period, passed B guards, and released the
serial port. These controlled video/HIL tests verify that FF is applied
and the estimator is accurate, but show **no consistent net two-axis
tracking improvement** at the current bounded operating point.

Serial evidence identifies a concrete resolution limit: under the 0.2-rad/s
trial rate cap and actual 1:1 motor ratio, integer-RPM F6 commands were
only 0 or 1 RPM. In the cornered crossover's first run yaw had 1,074
one-RPM and 396 zero-RPM writes; pitch-A had 757/466. The typical FF
contribution (~0.01 rad/s) is much smaller than the 1-RPM camera-rate
quantum (~0.105 rad/s), so it often cannot change a wire command except
near a threshold. The rate cap is a *trial safety limit*, not a claimed
motor hardware maximum; higher commanded speeds would not remove the
integer-RPM quantum. An actuator-resolution strategy would be a separate
design and safety task, not a reason to mislabel this FF result as a win.

## 2026-09-27 — F5 absolute-axis command path (software only)

- Chose F5 absolute motion by axis as the candidate actuator command for
  V3. F5 targets are multi-turn encoder counts (16384 per motor turn,
  ~0.00038 rad at 1:1), and the manual (V1.0.9, 11.4) states a new F5 may
  replace speed and target while a move is running. F5 speed and
  acceleration remain integer fields, so this changes *position* resolution,
  not speed resolution.
- `common/gimbal/mks_servo42_rs485.py` gains F5 move/stop encoding and 0x98
  heartbeat configuration. Out-of-range fields raise instead of clamping;
  speed 0 is refused for moves because the firmware reads it as stop. Tests
  reproduce the manual's four F5 example frames byte-for-byte, CRC included.
- `jetson/control_v3/position_target.py` integrates a camera-axis rate into
  an F5 target each tick. It bounds the target's lead over the measured
  position, clamps to the travel limit around home, re-anchors to the
  measured pose after a caller gap instead of catching up, and picks the
  smallest integer RPM that covers the remaining distance in one nominal
  tick (capped). Against a simulated F5 plant, a 0.01 rad/s command (F6
  encodes it as 0 RPM) reached 0.05 rad in 5 s within two counts; average
  rates from 0.003 to 0.15 rad/s held without drift.
- Not yet verified on hardware: that 0x31 counts and the F5 coordinate frame
  agree without 0x92 zeroing, how F5 updates behave at 50 Hz, and serial
  arbitration/emergency classification of F5 in `serial_io_service`. The
  bridge and trial runtime still send F6 only.
- Follow-up (same day): `serial_io_service` now treats critical zero-speed
  F5 as an emergency, discards queued F5 moves behind an emergency,
  coalesces F5 latest-wins per motor (reason `latest_wins_f5`), and drops
  stale F5 like stale F6. F5 is kept out of multi-command frames and the
  F6-only actuation snapshot.
- `gimbal_bridge` gains `gimbal.actuation_mode: f5_position` (default
  `f6_speed`, unchanged). `jetson/f5_actuation.py` plans each accepted
  intent: moving rates become F5 targets (priority high); zero rates,
  non-finite rates, a missing/stale/timing-rejected encoder reading, or a
  home outside the hard limits become an immediate F5 stop (acc 0,
  critical) on yaw and pitch-A, and the next motion re-anchors at the
  measured pose. Travel is the tighter of `f5_position.travel_limit_rad`
  around the first fresh encoder reading and the bridge hard limits,
  converted through both motor and CamState signs. F5 mode refuses pitch-B
  enabled (independent targets could make the coupled pair fight), pitch
  authority B, and wire-execution render prediction. Heartbeat (0x98) is
  not configured automatically because MKS parameter writes persist.
- Replacing timed-F6 expiry: if the bridge stops sending, the motor ends at
  its last target, at most `max_lead_rad` (default 0.01 rad) past the last
  measured position. Whether F6 zero-speed halts a running F5 move is
  unverified, so F5 mode stops with F5, not F6. The shutdown path still
  sends F6 zero and F3 disable.

## 2026-09-27 — F5 yaw bench probes: coordinate offset and step-frame plan

Unloaded bench, yaw (addr 1) only, direct bus access with no serial service,
bridge, or Pi safety stream; pitch motors received no commands. Scripts and
outputs: `/home/idcs/idcs-devtools/evidence/f5_step{1,2,2b,2c}_*` on Jetson.
Driver code: the Jetson candidate checkout (`d6732f1`); F5/F4 frames were
built inline and checked against the tested encoder.

- Step 1 (read-only): yaw status 1, 0x31 counts steady at 5627.
- Step 2: F5 to start+26 at 1 RPM moved the right way at the expected speed
  (~21 counts in 75 ms) but held 5-6 counts short; the 3-count settle
  tolerance aborted the run. Cleanup (F5 stop, F7, F3 disable) ran.
- Step 2b: after the disable/enable cycle yaw first jumped 7 counts *away*
  from the target on enable, then held 12 counts short.
- Step 2c logged 0x39 angle error: disabled 5651 (-7.4 counts error);
  enable jumped +8 counts; F5 to 5685 held at 5666 (**miss 19**) while the
  motor's own angle error read ~0.6 counts; F4 relative -26 then moved 23
  counts (miss 3, angle error 1-2).
- Interpretation: F5 absolute coordinates carry an offset from the 0x31
  reading. 0x31 and 0x39 come from the same encoder, so this is a
  zero-point difference, not two disagreeing sensors. The offset grew
  5 -> 12 -> 19 counts, about one enable jump per disable/enable cycle.
  Disabled yaw also drifts 4-5 counts between runs. F4 relative motion does
  not see the offset; its ~3-count residual is the physical floor.
- Consequence for `f5_position` mode as committed: its lead clamp is in the
  0x31 frame, so an offset near `max_lead_rad` (26 counts) would stop the
  axis short of the reference, and the first hold command would jump by
  the offset. Do not run it on hardware until this is addressed.
- Agreed direction (not implemented): command in the motor's step frame.
  Learn the offset once per enable session (candidate: 0x33 "pulses
  received" read, else an F4 zero move or settled hold), keep it fixed for
  the session, use the 0x39 angle error as a lost-step watchdog that stops
  and forces relearning, and use 0x31 only for home and travel limits. Any
  disable ends the session. Neither frame observes shaft-to-camera
  compliance; only video feedback does.
- Priority remains closed-loop tracking; this F5 work is parked behind it.

## 2026-09-27 — Latency-aware PID gain sweep (simulation only)

- `tools/latency_gain_sweep.py` runs the real V3 `BasicPID` against the
  qualified 2026-09-14 plant: 60 fps frames whose bearing error arrives after
  a sampled latency (level + 0-2 ms seeded jitter), 50 Hz decisions with D on
  the fresh encoder rate, 0.2 rad/s cap and 3.5 rad/s^2 slew, then F6
  integer-RPM truncation. The fit's bias term is disabled while the command
  is exactly zero (a stepper at 0 RPM holds). Objective: mean true-pointing
  RMS over five search scenarios; five held-out scenarios reported
  separately. Reports: `artifacts/controller_sim/latency_gain_sweep_20260927/`.
- P-only optimum Kp (F6 quantised / ideal actuator): yaw 60 ms 21/17,
  120 ms 15/8.8, 200 ms 11/5.7; pitch 60 ms 17/14, 120 ms 17/8.8,
  200 ms 14/5.1. Optimal gain falls with latency; the F6 quantum raises it
  ~1.5-2x because the settled deadband is 0.105/Kp rad.
- Not yet meaningful: 0-30 ms optima sit at the Kp grid edge because the
  simulation has no measurement noise; Nelder-Mead (Ki, Kd) refinements are
  ill-posed for the same reason (e.g. Ki=710 absorbed by the integral
  clamp). Do not use them.
- Model disagrees with hardware on pitch: it ranks pitch Kp=4 far worse than
  higher gains, while the 2026-09-27 hardware study found pitch-A Kp=8 worse
  than Kp=4. Yaw's simulated Kp=8 settled error (9.5 mrad, bound 0.105/Kp)
  is consistent with measured 4-10 mrad.
- Next: closed-loop replay of recorded yaw and pitch-A trials to validate
  or extend the plant; estimate bearing jitter from recorded static-target
  DeepStream snapshots and add it; only then confirm optima on hardware.

## 2026-09-27 — Hardware replay: F6 1-RPM overspeed and corrected gain sweep

- `tools/replay_hardware_trials.py` replays recorded `local_pid_trial`
  traces (Jetson `evidence/v3_pid_{pose18,p_only18}`,
  `v3_single_{yaw,pitch}_{p4,p8}_18`, `v3_single_{yaw,pitch}_sine_off20`)
  open- and closed-loop against the qualified plant.
- Open loop, the nominal model explains only 0.41-0.48 of hardware travel
  on every trial. Aligning `serial-events.jsonl` wire F6 commands with
  encoder motion: only 0 and 1 RPM reached the wire (0.2 rad/s cap), and a
  1-RPM F6 moves **2.0-2.5x** nominal (yaw ~2.4x, pitch ~2.1x; per-trial
  fits 1.96-2.47x). A latest-wins model with that factor and a 75-90 ms
  measurement lag reproduces trajectories to 2.9-8.2 mrad RMS; "zero F6
  does not cancel a running 100-ms timed run" was tested and rejected
  (26.9 mrad). The 2026-09-14 fit used >=4 RPM commands, where gain is ~1,
  so this is a low-speed F6 property; F5 at 1 RPM moved at true speed in
  the bench probes. Cause in firmware unknown.
- Encoder feedback in these trials was ~13 Hz per motor (240 0x31 reads in
  18 s) with ~80 ms effective lag: itself a large loop latency.
- With the measured 1-RPM gain and 13.3 Hz feedback, closed-loop replay
  matches hardware tracking RMS within ~1-2 mrad on most trials and
  reproduces the pitch ranking (hardware Kp4 18.0 < Kp8 21.3 mrad; sim
  19.0 < 20.0). The earlier "pitch model disagreement" was this actuator
  effect, not pitch dynamics. Trajectory residual 5-10 mrad remains.
- Corrected sweep (60 fps camera, `f6_corrected_60fps.json`), P-only
  optimum Kp with 5% band: yaw 30 ms 15 (15-19), 60 ms 11 (10-12),
  120 ms 6.4 (5-8), 200 ms 2.4 (2.2-3.0); pitch 30 ms 19 (15-21),
  60 ms 14 (11-14), 120 ms 7.9 (7-8), 200 ms 2.7 (2.2-3.3). 0 ms still
  hits the grid edge and Ki/Kd refinements remain unreliable until
  measurement noise is modelled.
- Implications: hardware confirmation at low latency needs faster encoder
  feedback than 13 Hz; the 1-RPM gain should be measured directly (and at
  2-3 RPM) before relying on it outside the 0.2 rad/s cap; bearing noise
  from real DeepStream data is still the missing model input.

## 2026-09-27 — F6 speed probe, step-count feedback, first hardware gain sweep

User reports all three motors mechanically uncoupled and unloaded; hardware
runs authorized. Direct bus access, one motor at a time, travel guards and
F6-zero/F7/disable cleanup on every exit. Evidence on Jetson under
`/home/idcs/idcs-devtools/evidence/{f6_speed_probe_*,stepsweep_*}`; code ran
from an exact `git archive` of this branch in `idcs-devtools/claude_stage/`.

- F6 speed (timed, refreshed every 20 ms) is the same on all three motors:
  114/164/228/342 microsteps/s at 1/2/3/5 RPM, i.e. about (n + 1) RPM
  (1 RPM -> 0.224 rad/s, 2.15x nominal). acc 0 and 10 are identical.
  The trials' 0.2 rad/s cap was therefore not enforced on the wire: the
  smallest nonzero F6 already moves 0.224 rad/s. Plain 3-byte F6 did not
  move the motors and its replies disrupted following reads; only the
  timed form is used. The sweep model now uses this measured table.
- 0x33 ("pulses received") is the microstep count (3200/rev, 5.12 encoder
  counts per step) and follows both F6 and F5 motion: usable as the
  step-count feedback. Read cost: 0x33 4.96 ms, 0x31 5.98 ms, 0x39 4.96 ms.
- Bus budget at 38,400 baud per motor per 50 Hz tick: 0x33 read ~5 ms +
  timed F6 write ~2.9 ms = ~7.9 ms. One motor 40% of a 20 ms tick; yaw +
  pitch-A 79%; three motors >100% (would stall). Multi-motor full-rate
  step-count feedback needs a higher baud (to be qualified after the bench
  is built); group F6 frames help only partly; periodic auto-report (5.1.9)
  is avoided on this half-duplex bus. The 13 Hz encoder rate seen in trials
  is the `configs/control.yaml` 100 ms 0x31 schedule, not a link limit.
- `jetson/tools/step_count_gain_sweep.py`: BasicPID on one motor, 0x33
  feedback, emulated 60 fps camera with injected latency, bridge-style
  timed F6. Yaw sweep Kp {4,8,12,16,24} x latency {0,60,120} ms x 2,
  shuffled: all 30 runs at 50.0 Hz, repeats within 0.3%. Mean RMS pointing
  error (mrad), hardware / matched simulation:
  0 ms: 20.7/20.9, 11.5/11.4, 8.5/9.1, 7.7/8.5, 6.6/7.3 (best >=24 both);
  60 ms: 15.1/16.3, 12.9/11.7, 12.2/11.1, 14.2/12.5, 17.2/14.8 (best 12 both);
  120 ms: 18.8/18.4, 20.0/16.8, 23.2/19.4, 25.6/20.7, 27.7/22.6
  (hardware best 4, simulation best 8).
- At 120 ms the hardware penalises high gain 19-23% more than the model. A
  single extra loop delay (best ~10 ms, mean error 7.8%) or a slower
  low-speed motor time constant does not fix it cleanly; one combination
  (tau 25 ms + 10 ms) matches all optima but raises max error. Not adopted.
  Likely cause: the level-0/1 on-off regime under the 0.2 rad/s cap is not
  first-order at 6 ms. Next: identify low-speed actuator dynamics directly
  from the recorded 50 Hz sweep traces, and refine the Kp grid near the
  optimum at the latencies that matter.
- The 0 ms optimum still reaches the grid edge on hardware too: with no
  measurement noise in the synthetic loop, higher gain keeps winning.

## 2026-09-27 — Kp procedure settled; feedforward confirmed on hardware with fast targets

- Decision (user): the Kp procedure (hardware-replay-validated simulation,
  then a synthetic-target, latency-injected, step-count hardware sweep) is
  the accepted way to choose Kp; Kp is considered done. Ki and Kd are
  deferred as low impact.
- F6 speed extended on yaw: 4/6/7/8/10 RPM -> 279/392/454/503/611
  microsteps/s, within ~3% of the (n + 1) RPM extrapolation. The model
  table now holds levels 1-8 and 10 measured.
- Feedforward had looked ineffective because trial targets moved slower than
  one F6 level. `tools/feedforward_sweep.py` uses the real
  `TargetRateKalman` on delayed frames, rate feedforward, and a prediction
  fraction p (PID error = predicted target minus camera angle at
  capture + p * frame age), on smooth targets up to 0.63 rad/s
  (0.2 s cosine velocity blends, <10 rad/s^2) with a 1 rad/s cap and
  10 rad/s^2 slew. At each latency's PID-only Kp, simulation predicted
  ~40% lower RMS for FF 0.5 + prediction 0.5 under both measured-F6 and
  ideal actuators, so F5 is not a prerequisite for feedforward.
- Hardware (yaw, step-count feedback, 50 Hz, 24 runs, repeats within ~2%;
  evidence `ffsweep_yaw_20260927T074444Z`), mean RMS mrad at Kp 19/12/7 for
  30/60/120 ms: PID only 18.0 / 26.7 / 52.9; FF 0.5 11.1 / 16.7 / 42.3;
  FF 0.5 + prediction 0.5 (Kalman accel sigma 8) 8.2 / 14.5 / 32.1
  (-55% / -46% / -39%); same with sigma 2 9.8 / 17.2 / 37.4. Rankings
  match simulation at every latency; costs within ~10-15%.
- Caveats: synthetic loop has no bearing noise and exact capture pose, so
  the responsive sigma 8 is favoured; with real detection jitter the
  estimator noise and prediction fraction must be re-chosen. The slow-target
  simulation remained optimistic versus the earlier hardware result.

## 2026-09-27 — Latency-compensated PID error in the V3 video controller

- `VideoTargetRateEstimator.estimate(..., predict=p)` now also returns the
  predicted target world angle and camera angle at capture + p * (decision -
  capture) and their difference, `predicted_bearing_error_rad`. The target
  uses the existing Kalman state (evaluated at decision time for the
  unchanged capture-age gate, then moved back along the estimated rate).
  The camera angle comes from the same pose history as the capture pose:
  interpolated when bracketed, otherwise the newest sample. "frame" pose
  mode has no fresh pose stream, so it never predicts.
- `ShadowPIDController.decide(..., error_override_rad=...)` uses that error
  instead of the frame bearing; all timing, target, gimbal, and safety gates
  are unchanged. `VideoControllerPolicy` gains `predict` (default 0, the
  previous behaviour) and `feedforward_accel_sigma_rad_s2` (default 0.4);
  an invalid estimate falls back to the frame bearing. Decisions record
  `pid_error_source`. `video_runtime` exposes `--predict {0,0.5,1}` and
  `--feedforward-accel-sigma`, rejects prediction with `--pose-source frame`,
  and logs the predicted error per tick.
- Not changed: the runtime's trial locks (yaw Kp 8, pitch Kp 4/8, 0.2 rad/s
  cap, FF scale 0/0.5). Bench results favour higher Kp per latency, a
  higher cap for fast targets, and FF 0.5 + prediction 0.5; changing live
  runtime limits is a separate, explicit safety decision.

## 2026-09-27 — Feedforward sweep repeated on pitch-A (bare motor)

- Same settings as the yaw sweep on addr 2 (evidence
  `ffsweep_pitchA_20260927T075946Z`, 24 runs, 50 Hz). Mean RMS mrad at
  30/60/120 ms: PID only 18.0 / 26.7 / 52.9; FF 0.5 11.1 / 16.7 / 42.5;
  FF 0.5 + prediction 0.5 (sigma 8) 8.4 / 14.5 / 32.1; sigma 2
  9.8 / 17.2 / 37.5. Every cell is within 0.2 mrad of yaw.
- All bench sweeps so far (yaw and pitch-A) ran uncoupled, unloaded motors,
  so they qualify the controller, actuator, latency handling, and tooling,
  not gimbal mechanics. The yaw-plant model predicts bare pitch-A; the
  loaded-gimbal pitch fit overestimates its error by 25-35%. Pitch-specific
  Kp/feedforward tuning waits for the reassembled gimbal, using the same
  procedure.

## 2026-09-27 — Live V3 video/HIL: feedforward + prediction vs PID only

- New toolkit runners (outside the repo) `run_v3_live_ff_{host,jetson}.sh`,
  fast fixture `v3_live_ff_fast_fixture.yaml` (ellipse ~+/-0.12 rad yaw,
  +/-0.06 rad pitch, ~0.3 rad/s), bridge override
  `hil_live_ff_20260927.yaml` (Codex's with yaw/pitch rate limit 0.8).
  Jetson code from `claude_stage/8318cb2`; host streamer unchanged and
  hash-pinned. Motors uncoupled; yaw and pitch-A recentred into the bridge
  envelope with F4 relative moves first. HIL capture age median ~124 ms.
- Kp by the gain procedure at that latency: PID only 6.0; FF 0.5 +
  prediction 0.5 (Kalman sigma 2) 7.2; rate cap 0.8 rad/s.
- First ABBA set: both PID-only runs overshot the 0.15 rad travel envelope
  on the startup step and the controller's travel hold latched (93% of
  ticks held; it blocked inward motion too). Fixed in `8318cb2` (hold only
  commands that move farther outside). FF + prediction runs braked in time.
- Rerun ABBA (`v3_live_ff2_*`), all analyzer live checks passed, pitch-B
  stationary. RMS pointing error at capture (mrad), yaw / pitch:
  PID only 20.7 / 20.2 and 23.7 / 16.8; FF + prediction 12.7 / 10.3 and
  12.5 / 9.9 -> about -43% yaw, -46% pitch (simulation predicted -37%).
- Caveat (user review, same day): this used the simulator per-frame pose
  path and the renderer-mirroring `_relative_render_pose`, which treat a
  symptom (renderer pose from nominal F6 speeds). It validates the control
  idea live, not a clean V3 architecture. See the audit that follows.

## 2026-09-27 — Cleanup step 1: one measured F6 model, honest caps, no dither

Part of the user-approved V3 cleanup (remove symptom-treating code).

- `common/gimbal/mks_servo42_rs485.py` is the single actuator model:
  `F6_MEASURED_MICROSTEPS_PER_S` (1-8, 10 measured; 9 interpolated; >10
  extrapolated as n+1; 16x subdivision, timed F6 at 50 Hz),
  `f6_level_speed_rad_s`, `f6_level_for_rate` (nearest measured speed,
  never above the cap), `min_f6_speed_rad_s` (0.224 rad/s at 1:1).
  `_encode_speed_payload(..., max_rate_rad_s)` and
  `quantized_speed_rad_s(..., max_rate_rad_s)` use it. Previously the payload
  truncated nominal RPM, so level n ran ~(n+1) RPM and every consumer
  (render predictor, wire tracker, logs, sweeps, simulation) reported speeds
  up to ~2x too low.
- Caps now bound actual speed. The bridge, the step-count sweep tool, and
  the simulation `LoopConfig` refuse a cap below 0.224 rad/s instead of
  silently holding or overrunning it. Codex's toolkit override
  `hil_two_axis_20260926.yaml` (0.2 rad/s) is therefore refused by the new
  bridge; its runs remain historical. Repo configs (10 / 3 rad/s) unaffected.
- `SpeedCommandDither` deleted with its test, the `local_pid_trial`
  `--speed-dither` flag, and its uses in the two trajectory benchmarks.
- Sysid tools encode through the driver; `gimbal_response_sweep` manifests
  now carry `f6_speed_model: measured_2026_09_27` and record measured
  `encoded_rate`. Simulation stopgaps (`f6_one_rpm_gain`,
  `f6_measured_speed`, duplicate table) removed; `--rate-limit` replaces
  them. Earlier sweep reports stay as historical artifacts of the old model.
- Behaviour change for all F6 users (including Pi manual control): the sent
  level is the one whose measured speed is nearest the request, so requests
  below 0.112 rad/s encode as zero (was 0.105 with truncation).
- Hardware recheck on uncoupled yaw (evidence
  `f6_speed_recheck_yaw_*`): levels 1/2/4/8 measured 116.7/165.1/281/503
  steps/s against the table's 114/164/279/503 (within ~2.5%). Full suite 606
  passed.

## 2026-09-27 — Cleanup step 2: step-count control feedback

- `tools/serial_io_service.py` parses/validates 0x33 (4-byte signed
  microstep count). `jetson/gimbal_bridge.py` gains
  `gimbal.position_feedback: steps | encoder` (default steps) and
  `steps_per_rev` (3200). Steps are converted once, at ingestion, to
  encoder-count units (x 16384/3200), so limits, watchdogs, CamState, and the
  F5 planner are unchanged downstream. The bridge refuses to start if the
  serial schedule does not poll the chosen function for every controlled
  motor. In steps mode 0x31 is a cross-check: encoder vs step movement since
  first sample; divergence > 26 counts (~5 microsteps) logs an error.
- `configs/control.yaml` schedule: 0x33 every 40 ms (yaw, pitch-A), 100 ms
  (pitch-B), 0x31 every 1000 ms. Bus budget at 38400 baud with 50 Hz timed
  F6 writes for two motors: ~60%; 50 Hz polling needs a higher baud.
- Read-only hardware check (`stepfeedback_readonly_*`, snapshot 36d26b5,
  no actuation flag): 0x33 at 23.8/23.8/9.8 Hz, median bus 5.45 ms, low
  queue age; 0x31 at 1 Hz; no step/encoder divergence; 955/955 commands
  on the wire, one transient pitch-B timeout retried. The legacy absolute
  pitch A/B divergence warning fires (uncoupled motors parked apart); it is
  replaced by the mirrored relative pair check in step 4.

## 2026-09-27 — Cleanup step 3: no simulator pose paths; live result on clean V3

- Root causes behind the per-frame simulator pose workaround: (1) the bridge
  predicted a render pose from nominal F6 speeds (fixed in step 1), and (2)
  CamState was stamped with its publication time, which the V3 pose history
  used as the measurement time (up to one poll interval off). CamState now
  carries `pan_sample_monotonic_ns` / `tilt_sample_monotonic_ns`; the pose
  history interpolates each axis on its own measurement times and ignores
  republished samples.
- Deleted: bridge render predictor, wire-execution tracker, render fields in
  CamState and `gimbal.render_prediction`; V3 `pose_source` frame/render,
  simulator per-frame pose fields in PerceptionFrameV2, the runtime's
  simulator-pose decoding and `sim_capture_pose_hold`, and the
  renderer-mirroring prediction path. `--sim-camera-fov-y-deg` became the
  generic `--camera-fov-y-deg`. V2 reads measured pan/tilt only.
- Simulator (`pc/streamer.py`): `MeasuredPoseTimeline` stamps each measured
  sample in the host clock as receipt - (published - measured) and, after a
  warm-up, fixes the render delay D just above the p99 sample gap. Each
  frame shows the world at now - D with the interpolated measured pose and
  carries that capture time; frames without a bracketing sample stream but
  carry no truth. `--sim-total-latency-ms` replaces
  `--sim-perception-delay-ms`: truth is published exactly that long after
  capture; the run stops if D exceeds it.
- Analyzer: the all-ticks exact-pose rule became "at most 2% of tracking
  ticks without an aligned capture pose", reported as
  `unaligned_pose_ticks` (late samples fall back to raw-bearing PID).
- Toolkit (outside repo): `hil_live_v3clean_20260927.yaml` (step-count
  schedule; pitch encoders at 5 Hz only for the external pitch guard until
  step 4), `run_v3_live_clean_{host,jetson}.sh` (host streamer from the
  IDCS-v3 worktree, clean tree required; snapshot 8a49bb4 on Jetson).
- First canary with 60 ms total latency stopped itself: D measured 64.6 ms
  (pose 23.3 Hz, p99 gap ~60 ms from low-priority polls behind F6 writes).
  With 100 ms total: controller capture age median 143.5 ms (p5 112, p95
  180). The Kp procedure at that distribution gave PID-only 5.1 and
  FF 0.5 + prediction 0.5 (sigma 2) 5.9, predicting -36%.
- Matched ABBA (`v3_clean_{a1,b1,b2,a2}_*`, all analyzer checks passed,
  pitch-B stationary, 0-7 unaligned ticks): RMS pointing error at capture
  yaw / pitch mrad: PID only 25.2 / 16.7 and 21.7 / 14.7; FF + prediction
  11.3 / 9.6 and 11.5 / 11.2 -> yaw -51%, pitch -34%.

## 2026-09-27 — One mainline: V3 merged, V2 controller removed, versions dropped

- `v3-pid-hardware-verification` fast-forwarded into `main` (117f435..f38ec13).
  "V2" was never a separate branch: it is `main`'s history, and the deployed
  `IDCS-v2-runtime` checkout (db1fdfb) is an ancestor.
- Removed the V2 controller path: `jetson/control_runtime.py`,
  `qualified_controller_profile.py`, `shadow_rate_policy.py`, `los_kalman.py`,
  `sim_control_runtime.py`, `control_replay.py`, the pre-V2 `controller.py`,
  their trace/replay/parity tools, tests and fixtures, the `controller_v2`
  config section, the estimator-study configs and user units,
  `idcs-v2-controller.service`, and `scripts/run_jetson_with_gimbal.sh`.
  Historical artifacts and logs are kept. The PC-only simulated-mount closed
  loop went with `sim_control_runtime`; the simulator's stable mode is now
  video/detection-only.
- Version names dropped: `jetson/control_v3` -> `jetson/control`,
  `controller_v3` -> `controller` (the analyzer still reads `controller_v3`
  and `v3_video_*` from older traces), `idcs-v3-*` -> `idcs-*` units under
  `deploy/systemd/{jetson,rpi,pc}`, runtime checkout `IDCS-runtime`.
  DeepStream and the controller stack now run from the same checkout.

## 2026-09-27 — OpenGL scene and a no-hardware closed loop for the controller

- Shared scene `sim_scene_drone_ellipse_opengl.yaml`: V2's OpenGL renderer and
  mesh drone (daylight sky) on the fast ellipse used for feedforward work
  (~0.3 rad/s peak; the V2 OpenGL paths moved ~0.1 rad/s, too slow for FF to
  matter). ~43 fps at 1080p on the PC including readback. Mode overlays:
  `sim_mode_hil.yaml` (measured pose) and `sim_mode_simulated_mount.yaml`.
- Simulated mount: the streamer accepts `ControlIntent` on `--sim-control-sub`,
  honours the lease on the shared monotonic clock, and quantizes rates with the
  driver's measured F6 model and the gimbal rate caps before integrating; its
  CamState carries exact per-axis sample times. `tools.sim_panel` publishes the
  armed state, loopback only. Units: `idcs-sim.target` on the PC.
- Fixed: controller overlays now set `control.aim_mode: camera_center`. The repo
  default `laser_point` aims ~0.47 rad off axis for the 0.9 m simulated drone;
  the validated HIL runs set camera centre through the toolkit config, and the
  in-repo HIL overlay had missed it.
- Simulated-mount ABBA (40 s each, 100 ms truth latency, exact truth
  detections, per-unique-frame RMS after acquisition), yaw / pitch mrad:
  PID only (Kp 5.1) 28.4 / 19.0 and 28.2 / 19.6; FF 0.5 + predict 0.5
  (Kp 5.9) 12.3 / 10.2 and 12.6 / 10.2 -> yaw -56%, pitch -47%, consistent
  with the live HIL ABBA (-51% / -34%).

- Correction (same day): the stripped 60-degree scene replaced the V2 scene;
  restored. Both loops now render the V2 scene stack unchanged, and the
  controller aims with the shared 135x73 deg model and laser point (the aim
  override is gone). The V2 drone sits ~0.33 rad yaw / 0.26 rad pitch from
  home, so the controller travel cap is now configurable up to 1.0 rad
  (simulated mount 1.0, HIL 0.45 inside the bridge bench envelope).
- HUD: the control-status line, aim/parallax cue, feedforward indicator and
  command freshness were fed by the removed V2 controller. The controller now
  publishes `ControlDiagnostics` (PID/FF terms, final rates, normalized target
  and aim points) on `net.zmq_control_diagnostics`, and the HUD draws those
  cues from it when there is no `ControlCmd`. The UI no longer device-binds
  loopback subscriptions. Units `idcs-ui` (hardware loop) and `idcs-sim-ui`.
- The analyzer's live-trial calibration check now requires the controller's
  aim field of view (`aim_fov_deg`) to equal the simulated camera's
  (`sim_camera_fov_{x,y}_deg`); trial-era traces keep the 60-degree check.
- Simulated mount on the V2 scene (40 s each, same method), yaw / pitch mrad:
  FF + predict 10.5 / 9.6, PID only 17.0 / 13.1 (-38% / -27%); the V2 drone
  moves slower than the ellipse, so feedforward has less to correct.

## 2026-09-28 — Overnight checklist: homing, F6 command pattern, NvDCF, real detections

- **Firmware homing (MKS 91H) is unsafe as configured.** After `92H` set-zero,
  `91H 01` (coordinate homing) ran an endless search (no origin homing had
  been done, default endstop mode, no endstop) and `F7` did **not** stop it;
  only `F3 0` (de-energize) did. 90H homing parameters were written to both
  motors (10 RPM, CW, endstop limit off). Any firmware homing on the assembled
  mount needs de-energize as its stop path and a watchdog; mechanical-limit
  homing (94H mode 1, low current) is the candidate for geared pitch.
  Bench homing is software instead: `jetson/tools/home_axes.py` (F4 relative
  moves to the envelope centre by encoder counts; yaw came back from ~21
  turns to 27 counts). Every tuning hardware stage homes first.
- **F6 speed depends on the command re-send rate** (yaw, step count = encoder):
  level 1/3/5 run 0.106/0.316/0.527 rad/s sent once (exactly n RPM),
  0.115/0.327/0.535 re-sent every 0.2 s, 0.268/0.447/0.632 every 20 ms (the
  bridge's pattern, which the measured table reflects). Sysid refreshed every
  0.2 s, which is what the fitter absorbed as a 0.11 rad/s deadband and why
  the simulator over-predicted error by 27-42%. Sysid now commands like the
  bridge; fitted gains are 0.998-1.001 and the deadband 0.027 rad/s.
- **NvDCF (DeepStream 9.1).** It tracks independently when inference does not
  run (nvinfer interval=2 on NVIDIA's sample: 2,895 tracker-only objects), but
  when inference runs and misses it holds the target in shadow mode and
  reports nothing (every reported object had a detector box, at any
  minTrackerConfidence). With `outputShadowTracks: 1` the pipeline now reads
  NVDS_TRACKER_SHADOW_LIST_META and publishes the tracker's own estimate for
  missed frames, gated by `deepstream.shadow_tracks` (our min confidence and
  consecutive-miss limit; NvDCF's `age` is total target age). Against truth on
  the drone scene: coverage 71% -> 100%, 500/500 YOLO misses bridged,
  tracker-only box error 1.74 px median (YOLO's own: 1.84 px). Snapshots now
  also publish YOLO's pre-tracker detections.
- **Controller on real detections.** Verified RTP frame identity end to end
  (`deepstream.verified_rtp_headers`, streamer `--verified-rtp-headers`);
  `controller.local_clock` decides whether DeepStream's Jetson receipt times
  are kept. `tools/score_pointing_truth.py` scores true pointing error from the
  simulator's truth (validated against a truth-fed trace: 10.47/9.47 vs
  10.5/9.6 mrad). Simulated mount, 40 s each, yaw / pitch mrad:
  truth FF 10.7/9.0, truth PID 17.2/12.8; YOLO+NvDCF FF 9.4/76.1,
  YOLO+NvDCF PID 17.3/77.5. Yaw is unaffected by detection noise; pitch has a
  constant ~77 mrad aim bias from known-size ranging: YOLO's box is ~50% wider
  than the drone (54 vs 36 px), so range reads 1.73 m instead of 2.61 m and
  the laser-parallax aim point lands low (0.4 m mount offset x
  (1/1.73 - 1/2.61) = 78 mrad).
- Detection noise for the tuning sim (plan `detection`): 3.0 mrad per axis,
  28% misses (independent), from the YOLO-vs-truth measurement before shadow
  tracks; with shadow tracks the miss rate the controller sees is ~0.
- The target selector's TensorRT policy engine is now built on the Jetson
  (`prepare_jetson_runtime.sh`) instead of committed; it matches ONNX to ~1e-3.
- **First complete tuning run** (`tune-20260928-final`, all nine stages passed):
  fit gains 0.998-1.001 (theta gate 15 mrad, reasoned in the plan); limits
  0.8 rad/s at accel byte 10; sim under measured detection noise chose FF 0.5
  / predict 0.5 / sigma 2 (not the noise-free sigma 8); agreement median
  sim/hardware cost error 0.10-0.14 (was 0.27-0.42), sim-chosen Kp 0% worse on
  hardware; emitted yaw Kp 6.8, pitch Kp 6.0. Live A/B (HIL, ABBA, truth-scored)
  yaw / pitch mrad: PID 13.5/9.9 and 13.5/11.6, tuned 8.2/9.7 and 9.0/8.9 ->
  qualified_config.yaml.
- Fixed on the way: the bridge now anchors the step count to the encoder frame
  at startup (the step count does not follow F4/homing moves and had drifted
  ~30 rad, so envelope limits blocked every command); the video runtime uses a
  restart-safe intent sequence base (a restarted controller was ignored as
  out-of-order); live A/B homes first and records its own serial evidence.

## 2026-09-28 — Fast target, NvDCF stage cost

- `configs/sim_target_fast.yaml` (simulated-mount streamer): the V2 drone on a
  wider path with vertical legs at 1.0 m/s (V2: 0.25 m/s, level), up to
  ~0.35-0.4 rad/s apparent. Truth-fed controller (FF 0.5/0.5, sigma 2, Kp
  5.9): 23.7 / 13.7 mrad RMS yaw / pitch (slow path 10.5 / 9.6). Detection
  against truth (20 s): YOLO 61% of frames (misses up to 46 frames), NvDCF
  coverage 91% (349/452 misses bridged, tracker-only error 2.3 px median),
  stray tracker boxes in 101 frames; misses beyond the 30-frame coast limit
  stay uncovered. The shadow-track confidence gate (currently 0) should be
  tuned on this scene.
- The OSD/report "infer" stage runs from detector input to the metadata probe,
  i.e. YOLO + tracker. It is now split: live on the simulated-mount stream at
  60 fps, YOLO 12.1 ms mean, NvDCF 6.3 ms mean, combined 16.5 ms p50 /
  20.3 ms p95 (NvSORT on the unpaced sample replay: 1.7 ms vs NvDCF 8.2 ms).
- Motors de-energized (F3 0 acknowledged, enable status 0 on all three);
  Jetson gimbal services stopped; PC on the simulated-mount loop.

## 2026-09-28 — Closing open items

- **Qualified tuning deployed.** `configs/tuned_gimbal.yaml` (the
  `tune-20260928-final` qualified config) is loaded last by `idcs-bridge`,
  `idcs-controller` and `idcs-sim-controller`.
- **F5 removed.** The bridge accepts only `f6_speed`; `jetson/f5_actuation.py`,
  `jetson/control/position_target.py` and their tests are gone (2f89177).
- **V2 controller candidate archived** as branch
  `archive/v2-controller-candidate` (c819446); the Jetson directory is deleted.
- **Pi panel on main.** `rpi/manual_control.py` from the controller-improvements
  branch (per-input pulls, active levels, latch), the deployed GPIO map in
  `configs/system.yaml`, and `rpi/runtime_control.py` with the session lock
  and status lights from V2 snapshots. On the panel: emergency False,
  cmd_enabled True. The Pi runs the main checkout (`idcs-manual` from
  IDCS-runtime).
- **Boot start stays off** (`idcs-hil.target` not enabled): the gimbal must not
  energize unattended. **Homing:** the 90H parameters written to the motors
  (10 RPM, CW, endstop limit off) are left as they are; firmware homing (91H)
  is not used (endless search, only F3 0 stops it). `jetson/tools/home_axes.py`
  (F4 by encoder counts) homes.
- **Clock bound.** `slew_limited_ntp` 1500 ppm is derived, not assumed: PC
  chrony maxslewrate 500 + maxdrift 500 ppm, Jetson timesyncd within the
  kernel's 500 ppm. 600 s survey (3000 exchanges, none failed, median interval
  3.9 ms): all intervals intersect; constant-slope feasible drift -6.9 to
  +4.3 ppm, midpoint regression -2.4 ppm; two orders of magnitude inside the
  bound.
- **Shadow-track gate.** Swept on the fast target against truth (30 s each):
  confidence 0.0/0.2/0.4 at coast 30 frames, and coast 8/15/22/30/60 at 0.0.
  Coverage 92% (0.0/30), 88/86% (0.2, 0.4), 84% (coast 60), 88-89% (coast
  8-22); frames with a stray box 93 at 0.0/30, 117-184 otherwise. Every stray
  frame is a YOLO miss with the single track's box off the target (IoU < 0.3,
  runs of 1-31 frames): tracker drift during long misses, not extra tracks,
  so neither gate removes them. Kept 0.0 / 30.
- **Known-size ranging calibrated.** The drone mesh is a 0.35 m square
  footprint, 0.06 m tall; YOLO's box is 1.49x the side length wide (0.74x
  the nominal height), consistent with the off-axis silhouette of a square
  (1.08-1.34x at the path's 5-27 deg azimuth) plus box margin. YOLO's centre
  is within 2 px of the truth, so the pitch bias was ranging only. The range
  comes from DeepStream's assessments (the controller's own class size is not
  used), so the size lives in `configs/perception.yaml`, now the box-equivalent
  width 0.52 m. DeepStream range / true range: median 0.68 -> 1.00 (p10-p90
  0.93-1.19). Controller on YOLO+NvDCF, fast target, truth-scored yaw / pitch:
  30.6 / 73.7 -> 26.0 / 37.6 mrad (truth-fed 23.7 / 13.7). The remaining pitch
  error is per-frame range noise through the 0.4 m laser offset. The value is
  for the simulator mesh; a real drone needs its own calibration at a known
  range. `tools/detection_truth_compare.py` records the box size ratios, the
  signed centre offset and the range ratio.
- **IMX219 sensor timestamps.** nvarguscamerasrc attaches the sensor frame
  number and start-of-frame time (CLOCK_MONOTONIC) to every buffer
  (`GstBufferMetaData` qdata). DeepStream reads them on the camera pad, joins
  them to the frame metadata by PTS and publishes Argus snapshots as verified
  `jetson_monotonic` frames. The controller's `source_clock: jetson_monotonic`
  (requires `local_clock: jetson`, basis `same_host`) checks that domain and
  uses an exact identity clock mapping instead of the PC exchange.
  `configs/local_camera.yaml` selects both. On the Jetson (25 s, camera only):
  1445/1446 frames stamped (the last at shutdown), consecutive frame ids,
  sensor start-of-frame to DeepStream receipt 6.1 / 6.9 / 8.4 ms p5/p50/p95,
  55 fps. Not yet run closed-loop on the real camera (needs the motors and a
  physical target).
- **Waiting on assembly:** loaded acceleration/deceleration limits (tuning
  procedure stage 4), pitch motor pair handling, re-tuning with the gear
  ratio.

## 2026-09-28 — OpenGL sim graphics restored

- imageio was never installed (not in pyproject), so the OpenGL renderer
  silently dropped every texture, the HDR sky and the IBL environment map; the
  sim profile had then replaced the resulting black HDR sky with a flat
  procedural sky and untextured ground. imageio is now a `pc` dependency
  (installed in both PC venvs), the renderer logs a warning when it is
  missing, and `deepstream_pc_moving_tracking_opengl.yaml` uses the
  `configs/renderer.yaml` look (HDR sky + IBL, textured ground and buildings).
  Offline steady-state render cost 11.7 vs 10.8 ms/frame; the streamer holds
  ~58-59 fps after the one-time IBL setup.
- Detection on the textured fast-target scene (30 s, two runs): YOLO 66-67%
  (flat scene 57-61%), NvDCF coverage 84-86% (88-92%), misses bridged
  315/555 = 57% (~80%), frames with a stray box 241-277 (93-128); covered
  tracker-only boxes stay accurate (1.3 px median). DeepStream range / truth
  1.07-1.08. The visual tracker loses the drone against textured ground and
  sky more often than against flat colours; the shadow gate was tuned on the
  flat scene.

## 2026-09-28 — First end-to-end swarm run (simulated mount)

`configs/sim_swarm.yaml`: planner_eval mode, up to 3 drones (0.35 m) spawning
5-8 m out and flying at the defended asset (the camera) at 0.6-1.2 m/s;
DeepStream YOLO + NvDCF + swarm planner selection; the PC controller on
DeepStream snapshots (`controller_detections.yaml`); a kill is the laser's
true hit point within 40 px of the drone for 0.35 s. Fixed on the way:
- Engagement was scored at the image centre, not the laser (0.4 m below the
  camera); the simulator now takes the laser mount and scores the hit point
  at the drone's true depth.
- Feedback used DeepStream's transport frame id (Unix-microsecond epoch) as
  the scenario frame, so the scenario tried to spawn years of targets and
  the streamer hung. The streamer now maps transport ids to render frames.
- The controller's 1.0 rad travel envelope held the simulated mount on 73%
  of ticks (spawns are up to ~60 deg off-axis); validation now allows up to
  pi and the simulated mount uses 3 rad.
- Spawning in the live view ratcheted the camera upward (median tilt 0.83
  rad) while final approaches, at camera height, left the frame below;
  `planner_eval.spawn_view: home` spawns in the home sector.

Results: 2/57 kills before the travel fix; 26 kills / 13 breaches in the
next 120 s window. YOLO recall on sky backgrounds 42-61% (lower for < 16 px
drones); off-axis spawns sit 10-15 m out, too small to detect until close.
Open: the controller has no idle behaviour. After following a drone that
passes overhead, the mount stays at the pitch limit looking at the sky, the
next spawns are below the view, and it holds with `target_invalid` (9127 of
13,340 ticks in the home-spawn run: 16 kills / 22 breaches). A
return-to-sector (or search) behaviour is needed before the swarm result
means anything.
- **Idle return added** (`controller.idle_return_s` 1.0, `idle_return_rate_rad_s`
  0.3): after 1 s of `target_invalid` the controller slews to its start pose
  under the tracking gates; the bridge accepts `idle_return` motion. Swarm
  run, 3 min from a fresh start: 50 spawned, 27 eliminated, 20 breached, 3
  in flight (57% of resolved; 16/38 without idle return). A drone was in view
  on 85% of frames, selected on 53%, with 62 selection changes in 80 s.
  Remaining limits: YOLO recall on sky (42-61%, lower under 16 px), drones
  spawning 10-15 m out off-axis, and selection churn between simultaneous
  drones (each change restarts the 0.35 s dwell).

## 2026-09-28 — Flight recorder; swarm planner fixes

- **Flight recorder.** `tools.flight_recorder` stores every movement and
  control: perception (tracks, raw detections, selection, assessments),
  controller ticks (full observation incl. safety/panel, PID/FF terms,
  intent) and panel states (`controller.endpoints.record_bind`), intents,
  gimbal state, and on the Jetson every serial command/reply; in simulation
  also truth and planner-eval spawn/eliminated/breach events
  (`--sim-events-pub`). Receive-stamped gzip JSONL segments, 5 min each,
  size-capped (Jetson `/var/log/idcs/flight` 10 GB, PC `~/idcs-flight`
  20 GB, ~120 MB/h in the swarm scene). Units `idcs-recorder`
  (idcs-hil.target) and `idcs-sim-recorder` (idcs-sim.target). Read with
  `tools.flight_log summary|extract` or `iter_records()`.
- **Planner defects found from the first recorded swarm session:** 41% of
  frames without a selection, 947 of them with tracks present but every
  candidate `engageable_now: False` at a median 2.0 m: closing speed was a
  one-step difference of noisy known-size range (breakthrough read <1 s at
  2.6 m) and the planner then selected nothing. Of 100 selection changes, 34
  followed a lost track, 7 a new id for the same drone, 18 were switches away
  from a live track. Planner timing and the simulated mount used the legacy
  0.5 rad/s PID limit instead of the 0.8 rad/s the controller commands
  (a plan cap, not a measured limit; 3.5 rad/s^2 is likewise unmeasured).
- **Fixes (deploy-45):** closing speed = least-squares slope over 1 s of
  range; ControlConfig takes the live controller's rate/accel limits;
  last-chance selection (best breakthrough margin in range) instead of none;
  a vanished selection continues on the track nearest its last position
  (80 px, 0.5 s) and the DeepStream selector keeps the last choice across
  empty frames.
- **Result, 8 min each from a fresh start (seed 7, ~125 outcomes/run):**
  baseline 45% kills (56/124), selected 62% of frames, 57 selection
  changes/min; old planner with the corrected limits/mount speed 50%
  (64/127), 62%, 55/min; new planner 57% (74/129), 67%, 46/min. Single runs;
  the kill-ratio gaps are ~1-2 sigma each. New-planner selection changes:
  52% after a kill/breach (was 41%), 30% lost track (34%), 10% planner
  switch (18%), 9% same drone/new id (7%, harmless). Remaining limits are
  perception: ~1/3 of frames have no track, and tracks drop.

## 2026-09-28 — Erratic swarm behaviour: ungated coasting boxes

- From the flight recordings: 52-57% of selected targets (every session,
  before and after the planner changes) had no drone under them; 99.9% of
  those were coasting boxes (`missed_frames` > 0), ~29% in the 0.6 s after
  a kill/breach (the drone is gone, the track coasts on), the rest drift
  during YOLO misses. Coasting boxes were on a drone 48% of the time after
  3-5 missed frames and < 25% after 9+.
- Cause: NvDCF's own tracker-only objects were published with DeepStream's
  -0.1 detector confidence clamped to 0 and never gated; only shadow
  estimates passed `shadow_tracks.min_confidence` (0.0). Tracker confidence
  separates them cleanly: < 0.2 on a drone 1-7%, >= 0.3 87-100%. (This also
  explains the fast-target gate sweep: raising the gate could not remove
  strays it never saw.)
- Fix (deploy-46): tracker-only objects carry `tracker_confidence`; one gate
  (min_confidence 0.3, max_age_frames 30) applies to every coasting box.
  Swarm, 8 min from a fresh start: ghost selections 52% -> 1%; kills 57% ->
  74% (100 eliminated / 35 breached); frames with a selection 67% -> 40%
  (the difference was ghosts); command steps > 0.5 rad/s 1.7% -> 1.2% of
  ticks.

## 2026-09-28 — Track id fragmentation

- The NvDCF profile has no ReID model; identity is frame-to-frame association
  only. Swarm recording: 2.7 ids per drone (max 9), 488 frames with two
  tracks on one drone, 5 id swaps among 194 ids. Replaced ids lived a median
  50 frames (not probation losses); 74/119 were last seen coasting (the
  returning detection started a new target), 45 ended while detected.
- NvDCF association loosened (overall 0.43 -> 0.30, size 0.36 -> 0.20, IoU
  0.26 -> 0.10), 5 min: 2.2 ids/drone, 251 duplicate frames, 4 swaps. Not
  committed (tested alone only).
- `TrackIdStitcher` (deploy-47, `deepstream.id_stitching`): a new tracker id
  continues a track lost within 45 frames whose predicted centre is within
  1.5 box sizes (size within 2x); overlapping tracks on one drone are
  published once, detection-backed box, older id. 5 min: 2.0 ids/drone (43
  of 75 drones still had 2+), 151 duplicate frames, 4 swaps, ghost
  selections 0%.
- Remaining new ids: 32 after gaps > 0.75 s, 10 beyond the gate, 25 with the
  old id still coasting elsewhere, 4 missed by the rules. The long gaps and
  far re-appearances are the camera slewing to another drone: image-space
  prediction cannot follow; needs gimbal-pose-compensated (angle) prediction
  in DeepStream, whose pose input exists on the Jetson for hardware
  (bridge CamState) but only on the PC loopback in the simulated-mount loop.
- Kill ratio over 5 min in the three runs since the ghost fix: 74% (8 min),
  67% (association variant), 63% (stitching); ~5% sampling noise per run,
  so the id work has no demonstrated effect on kills yet.

## 2026-09-28 — Stop-and-go tracking: coasting through detection gaps

- Recording (10 min swarm): 840 target losses; 837 started in DeepStream
  (607 frames with no track at all, 230 with tracks but no selection), not
  in the controller. 72% happened while the camera turned > 0.3 rad/s:
  NvDCF predicts in image space as if the camera were still, so its box
  drifts and falls under the 0.3 coast gate. Median loss 100 ms, 84% back
  within 0.5 s, the FF estimate was ready at 94% of them. Each loss stopped
  the camera and reset the PID, so tracking resumed from zero rate
  (0.23 s to 0.8 rad/s at 3.5 rad/s^2).
- `controller.coast_s` (0.5, deploy-48): with no target, the controller keeps
  steering the same track on the world-angle prediction (target Kalman
  predicted past its FF staleness limit, minus the measured camera angle),
  through the PID without a reset; reason `coasting`, same safety/gimbal
  gates, bridge accepts it.
- Swarm, 8 min each: mid-engagement stops 687 -> 164 (207 -> 38 per minute
  of engagement); 341 coasts (median 200 ms): 121 back to tracking, 106
  handed to another target, 113 expired (often after a kill). Kills 68% ->
  72% (within run-to-run noise); frames with a selection 41% -> 32% (one
  run; not yet understood).

## 2026-09-28 — Faster kills with coasting; first swarm run in HIL

- Why fewer frames had a selection with coasting (41% -> 31%): kills got
  faster (median first-selection-to-kill 2.69 s -> 1.74 s), but idle time did
  not grow (no drone in view 16% vs 15%) and in-view drone range is unchanged
  (median ~6 m). The difference is frames with a drone in view but no track
  (35% -> 48%); cause not found yet.
- HIL swarm, 5 min (21:37:30-21:42:30): real motors (homed, uncoupled bench,
  tuned config, travel limit 0.45 rad), HIL streamer with sim_swarm, Jetson
  controller on DeepStream detections, both recorders. 74 drones resolved:
  16 eliminated, 58 breached (22%). Controller ticks: travel_limit_hold 53%,
  tracking 16%, target_invalid 14%, idle_return 10%, coasting 4%. The bench
  envelope, not the pipeline, dominates: the swarm spawns up to ~60 deg off
  the home view. Coasting and idle return ran on hardware for the first time:
  23 mid-engagement stops in 5 min; coasts ended in tracking 24, another
  target 32, travel limit 22, expiry 10. Serial: 10 first-attempt timeouts on
  yaw 0x33 reads, all recovered on retry. Motors de-energized afterwards (F3 0
  ACK on 1-3).
- The HIL streamer refused to start at `--sim-total-latency-ms 100` (render
  delay 103.5 ms, then 121 ms at 120): its render delay is the p99 pose-sample
  gap during warm-up plus a margin (pose rate ~23 Hz), so it varies run to
  run; the run used 150 ms (the delay's cap). The installed idcs-hil-streamer
  unit (100 ms) will hit the same refusal.
- `configs/recorder_hil_pc.yaml`: PC-side recorder profile for HIL (truth,
  planner events, perception); the Jetson recorder holds the rest.

## 2026-09-28 — HIL fast target; streamer, return video and HUD fixes

- **HIL streamer start** (deploy-49/50): the render delay (p99 pose-sample
  gap at PC receipt, plus margin) was estimated over 40 samples, where p99 is
  the largest gap; one serial retry during warm-up exceeded the 100 ms truth
  budget. 250 samples alone still gave 104.8 ms (receipt gaps include PC
  delivery jitter), so the delay is now capped at the budget; frames whose
  sample arrives later stream without truth, the expected share is reported
  (0.04% in the run) and the streamer refuses only above 5%.
- **Return video** (deploy-51): DeepStream returned 59 fps in HIL against a
  30 fps setting (videorate's max-rate goes by timestamps); `ReturnRateGate`
  drops frames by arrival time: 59.9 processed / 29.9 returned.
- **HUD tapes** (deploy-51): heading/elevation drew absolute CamState angles;
  in HIL those are encoder angles around the bench home (-2.4 / 1.125 rad),
  so the elevation tape read ~64 deg off. Now relative to the CamState home.
- **Fast target in HIL** (sim_target_fast, tuned config, homed, 3 min each,
  truth-scored true pointing error):
  truth-fed 17.8 / 34.4 mrad yaw / pitch; detection-fed (YOLO+NvDCF) 21.9 /
  57.9. The visible slack only on the target's climb: every travel hold
  (1,493) was yaw 0.46-0.48 rad from the origin (limit 0.45) at the far end of
  the path, and the hold zeroed both axes, freezing pitch during the climb.
- **Per-axis travel hold** (deploy-52): only the axis leaving the envelope is
  zeroed; the tick record has `travel_held`. Truth-fed rerun: 19.7 / 14.0 mrad
  (pitch as in pure simulation, 13.7). Detection-fed not rerun; its extra pitch
  error also includes range noise through the 0.4 m laser offset.
- Motors de-energized afterwards (F3 0 ACK 1-3).

## 2026-09-28 — Config reorganization

- `configs/` (42 flat files) reorganized by role: `base/` (always loaded; one
  topic per file, disjoint sections: network, camera, control, controller,
  gimbal, deepstream, sim, swarm, panel), `bench/`, `controller/`, `sim/`,
  `recorder/`, `tuning/`, `training/`, `deepstream/`. A directory given to
  `--config`/`--config-extra` expands to its files. The V2 scene's four-file
  chain is `sim/v2_scene.yaml`. Eight unused profiles removed. Layout and
  per-service stacks: `configs/README.md`.
- Verified: all 21 service stacks (units, detection/swarm/local-camera
  variants, recorders, tuning plan, training) merge to the same configuration
  as before, except keys nothing read (sim evaluation_contract,
  baseline_controller, plant_model fit reports under mode ideal).
  `rpi.manual_control` now accepts `configs/base`; before, its script pointed
  it at control.yaml, which had no GPIO section.
- Deployed as deploy-53 on all three hosts; units reinstalled on the PC and
  Jetson; service checks pass; sim loop tracking; Pi panel state unchanged.

## 2026-09-28 — Local camera through the full pipeline

- IMX219 (Argus, 1280x720 @ 60) -> DeepStream (YOLO + NvDCF, sensor frame
  stamps) -> return video + HUD on the PC UI -> Jetson controller (shadow,
  `controller/local_camera.yaml`), stack
  `configs/base + bench/uncoupled,bench/tuned,controller/local_camera`.
  DeepStream 56 fps processed / 30 fps returned; UI decoding 30.2 fps with
  metadata on every frame; controller accepted all snapshots (0 invalid) as
  verified jetson_monotonic frames with no PC clock; Pi panel states arriving.
  Motors not energized and bridge not running (camera not carried by the
  uncoupled gimbal), so the controller holds with gimbal_invalid.
- Latency from the sensor's start of frame (60 s, 3746 frames, nothing in
  view): DeepStream receipt 6.8 / 8.4 ms p50/p95, inference + tracker done
  21.4 / 22.3 ms, snapshot at a subscriber 22.9 / 23.5 ms. (The simulated
  camera path models 100 ms before truth plus encode/network/decode.)
- Open: the sim streamer does not exit on SIGTERM; systemd kills it after the
  stop timeout.

## 2026-09-28 — Launch procedure and service housekeeping

- `docs/launch_procedure.md`: hosts and units, the simulation / swarm / HIL /
  local-camera modes, checking, variants, deploying, troubleshooting.
- New units: `idcs-camera.target` (idcs-deepstream-camera,
  idcs-controller-camera in shadow, recorder) on the Jetson;
  `idcs-sim-swarm.target` (swarm streamer, detection-fed controller) on the
  PC; modes exclude each other with Conflicts=. `tools.motors_off` (F3 0,
  checks each ACK, refuses while the port is in use). `scripts/deploy.sh
  <tag> [hosts]` (bundle, checkout, unit install, daemon-reload; no
  restarts). Stale idcs-v2-* (PC, two enabled at login) and idcs-v3-manual
  (Pi) units removed.
- Fixed on the way: the camera DeepStream unit crash-looped under
  PrivateTmp (the Argus client needs /tmp/argus_socket); the sim streamers and
  the RTP DeepStream hung on SIGTERM in ZMQ Context.term() and were killed
  after the stop timeout (services now destroy the context with zero linger:
  stops take 0.3-1.1 s); a requested DeepStream stop before any frame exited
  1; the shared sim panel/UI/recorder are PartOf both PC targets.
- All three hosts on deploy-57; camera mode running.

## 2026-09-29 — Housekeeping: launchers, stale code, branches, disk

- Old launch scripts removed (run_jetson/run_pc/run_rpi_runtime/
  run_rpi_manual_control): systemd units are the launch path
  (docs/launch_procedure.md).
- Superseded code removed (7,000 lines with its tests): MPC controller,
  trial-era PID and fixed-rate controllers, F5 bench tools, V1 receiver, Pi
  CSI streaming (rpi2/), manual_control_sw, the jetson/gimbal shim,
  shadow-era tools. Left for later: the legacy MPC/ControlCmd plumbing in
  common/control.py, common/schemas.py and pc/ui.py (config parsing and the
  UI term overlay), and ~25 one-off diagnostic tools.
- Runtime checkouts: every deploy fetched a full-history bundle as a new
  pack (117 packs, 5.6-6.8 GB per host); repacked to 147 MB each.
- Branches: the five GitHub codex/* and copilot/* branches were pre-rewrite
  copies holding ~0.9 GB of old models; the three unmerged ones are kept as
  tags archive/codex/* (their local versions), all five deleted from GitHub
  and locally. GitHub branches: main, archive/v2-controller-candidate. Local
  .git 966 MB -> 147 MB.
- Hosts: the Jetson's July checkout (~/Desktop/project/IDCS, 7ec223d, 84
  local changes) and the Pi's ~/Desktop/project/repo (1c1073a) archived to
  ~/archive/*.tar.gz on each host and removed. Jetson models moved to
  ~/idcs-models/yolo (the runtime links there; prepare_jetson_runtime.sh
  defaults to it).
- Production detector (yolo26s_dataset2_e100_736 .pt/.onnx, identical on PC
  and Jetson) published as GitHub release models-2026-09-29 (.pt, .onnx,
  SHA256SUMS; verified by download); the TensorRT engine is rebuilt per
  target from the ONNX.

## 2026-09-29 — Camera orientation and ISP tuning

- The IMX219 is mounted upside down: `deepstream.argus_flip_method: 2`
  (local-camera overlay) rotates the image 180 deg in nvvideoconvert before
  the muxer (deploy-59). Checked on a captured frame; camera pipeline 57 fps.
- ISP tuning: no manufacturer file in the repo or on the Jetson. Argus uses
  JetPack's stock `/var/nvidia/nvcam/settings/imx219.nito` (tuned for the
  reference Raspberry Pi Camera v2); no `camera_overrides.isp` is installed.
  The captured frame has a strong magenta cast, typical of a NoIR IMX219
  (no IR-cut filter) on stock tuning, and visible wide-lens barrel
  distortion. `configs/base/camera.yaml` still names a Pi libcamera tuning
  file (`imx219_noir.json`) from the Pi-camera era; it has no effect on the
  Jetson.
- Vendor ISP override (Camera_overrides.tar.gz, 2019 Char-lite calibration)
  installed per its instructions (664, root:root): the daemon loads it but
  rejects ~25 attributes on JetPack 6, and colour ratios and vignetting are
  identical to the stock tuning under auto and fluorescent white balance. Not
  installed (moved to /var/nvidia/nvcam/settings/backup/); kept in
  deploy/jetson/camera/ with the evaluation.
- The magenta cast is auto white balance choosing the wrong illuminant: the
  fluorescent preset brings the white wall from R/G 1.36, B/G 1.44 to 1.06,
  0.79. `deepstream.argus_wb_mode` (deploy-60): auto in base, fluorescent (3)
  in the local-camera overlay; use daylight (5) outdoors.

## 2026-09-29 — Return video noise

- The noise was on the return video, not the camera. Fine-grain std on a
  flat wall: camera 2.4 (frame-to-frame 1.3); return 6.7 (every frame intra
  at 7 Mbps), 5.3 (keyframe every 30 frames, 7 Mbps), 2.4 median (every 30
  frames, 20 Mbps; higher during scene motion). Detection runs on the camera
  image before encoding and was not affected.
- Now (deploy-62): `deepstream.return_iframe_interval: 30`, return profile
  `720p30` at 20 Mbps, 4 MB UDP receive buffers in the PC UI and Pi return
  receiver (the Pi's rmem_max is 212 KB; raising it needs root). No B-frames:
  latency unchanged; a lost packet can smear the picture up to the next
  keyframe (1 s).

## 2026-09-29 — First live response to the real camera (open loop)

- Camera fixed (not on the gimbal), `controller/camera_open_loop.yaml`: live,
  0.3 rad/s, 0.3 rad envelope, feedforward/prediction/coasting off; homed;
  bridge live; Pi panel armed. A drone target presented by hand (YOLO class
  drone, tracks #143-#151).
- Direction: every command followed the sign of the error on both axes
  (yaw error +0.25 -> +0.28 rad/s; -0.45 -> -0.30; pitch error positive ->
  pitch up). Magnitude saturated at the 0.3 rad/s limit (Kp x error >> 0.3).
- Envelope: each axis stopped at 0.30-0.31 rad and held (`travel_held`), per
  axis: with yaw error reversing toward home, yaw moved while pitch stayed
  held. After the target left, idle return brought both axes back to home.
- Pitch error stayed +0.4-0.65 rad with the target held at hand distance:
  the aim point is the laser's, 0.4 m below the camera, so a target ~1 m away
  sits far above it in the image; expected, not a sign error.
- Stopped: controller, bridge, serial; tools.motors_off ACK on 1-3; camera
  shadow controller restarted.

## 2026-09-29 — DeepStream stop no longer SIGKILLed

- Every DeepStream stop with target selection active (the selector worker
  runs once a drone has been seen) hit the 15 s stop timeout and was killed,
  on the RTP and camera units alike; stops without a drone ever seen were
  clean, which hid it. A faulthandler dump showed the main thread blocked as
  pipeline.run() returned, while its GStreamer/pyds locals were freed
  (after Argus had already released the camera).
- Fix (deploy-64/65): run() keeps its objects referenced past return, the
  runtime entry point leaves with os._exit(code) after flushing (tracebacks
  and exit codes kept), and the async selector cancels its queues'
  exit-time join. Stop with the selector active: 15.5 s killed -> 0.3 s
  success; the final report still prints.

## 2026-09-29 — HIL fast target: pitch RS485 failure

- HIL fast-target run (idcs-hil.target, fast target, tuned config) went to a
  hold after about a minute of tracking: controller last reason
  `gimbal_invalid` (2,101 ticks, after 4,149 tracking ticks).
- The serial service logged about 5,000 RS485 timeouts from 16:37, all on
  pitch motor address 2 (4,825 step-count reads 0x33, 210 encoder reads 0x31);
  yaw had 2. Per minute: 11, 1,169, 2,887, 1,027. The pitch sample age grew
  from 33 ms to 11 s, 29 s, 80 s while yaw stayed fresh, so the controller
  held as designed. The previous day's 5-minute HIL run had 10 timeouts.
- Homing at 16:35 read pitch at 8 counts (target -2934), consistent with a
  motor reset or power interruption before the run. The motor answered
  `motors_off` (F3 0 ACK on 1-3) afterwards.
- Cause: the gimbal wiring had been disturbed. No motor or HIL use until it is
  repaired and all three motors respond; work continues in simulation.

## 2026-09-29 — Return-video labels by published track id

- The GPU OSD compared the selection (a stitched, published track id) with
  NvDCF's raw tracker id. After a re-identification the stitcher keeps
  publishing the old id, so the target lost its TARGET label, red box and
  range on the video while the snapshot kept them (25 s sample: all 374
  coasting snapshots of the selected target carried range). NvDCF shadow
  boxes were drawn with no label at all.
- Labels now use `TrackIdStitcher.stable_id()`; shadow boxes get the same
  label, including TARGET and range when selected. Deployed as deploy-66.

## 2026-09-29 — Pi operator display (branch pi-operator-ui)

- `rpi.operator_display` shows the Jetson return video full screen on the Pi's
  HDMI output (hardware H.264 decode, waylandsink) with a status bar (panel
  mode, fps, tracks, controller reason), alert banners (NO VIDEO, VIDEO LOST,
  EMERGENCY STOP) and a menu (status, targets, display settings, about),
  blended by `overlaycomposition` only where drawn. Measured on the Pi 4 at
  720p30: about 5% of one core; the overlay adds under 1%.
- Menu input: the panel joystick while manual control is off, GPIO roles
  `menu`/`menu_select`/`menu_back` once pins are configured (published by
  `rpi.runtime_control` as a local PanelState), or a USB keyboard.
- DeepStream sends the return stream also to `net.return_mirror_ips`
  (multiudpsink, one encode). Verified on the Pi with a test stream and a
  scripted panel (screenshots via a JPEG sink); not yet on the panel screen
  and not deployed.

## 2026-09-29 — Evidence recovery

- The 2026-09-01..08 hardware evidence (system-ID fits and plots, serial
  emergency-latency runs, RS485 baud sweep, controller protocol traces; 88
  files) existed only inside the Jetson archive of the July checkout. It is
  extracted into the PC's `logs/` and `artifacts/gimbal_fit/` (git-ignored)
  and kept as `~/idcs-devtools/archive/evidence-20260901-08.tar.gz` (4.6 MB).
- Lost with the V3 candidate checkout: the 2026-09-26 timing and clock survey
  raw files (`logs/controller_v3_timing_20260926/`), the `/tmp` V3 shadow
  reports, `tracking-analysis.json` and `estimator-feedforward-ablation.json`.
  Their results are recorded in the entries above.
- `configs/README.md` maps the pre-reorganization config names used in this
  journal to the current files.

## 2026-09-30 — nvinfer preprocessing: resize filter

Follow-up to the 2026-09-14 finding (a drone frame detected by PyTorch 0.71,
ONNX 0.78 and raw TensorRT 0.40, but not through nvinfer).

- **Production preprocessing:** NV12 1280x720 -> RGB -> resize by 0.575 to
  736x414 -> centred, black 161 px bars -> /255 -> FP16 engine. Resize ran on
  the VIC with the default filter, which scores identically to VIC
  nearest-neighbour on every sweep view. Training (Ultralytics) uses bilinear
  resize and grey (114) padding.
- **Rendered sweep** (1,350 frames, 9 drone and 9 person views, 540 blanks;
  `tools/sweep_reference_pytorch.py`, `jetson/tools/nvinfer_sweep_probe.py`,
  `tools/analyze_detector_sim_sweep.py`), drone / person frames of 405:
  PyTorch own letterbox 225 / 360; square black bilinear 225 / 360; square
  nearest 225 / 405; square area 315 / 405. nvinfer: default and VIC nearest
  180 / 360; VIC bilinear 225 / 360; VIC Algo1 315 / 360; VIC Algo2 270 / 360;
  GPU nearest 225 / 405; GPU bilinear 270 / 405; GPU Algo1 crashes
  (cudaErrorIllegalAddress). Zero false positives on blanks in every variant.
  The 2026-09-14 view (`drone-d0-x1`) is lost only by nearest resizing
  (PyTorch 0.74, default 0.00, GPU bilinear 0.31, VIC Algo1 0.48). Drone
  confidences on this sweep sit at 0.3-0.6, so single views flip with small
  preprocessing changes; the two 180 px near-drone views fail in every
  variant (model, not preprocessing).
- **Live fast-target scene** (OpenGL, simulated mount, DeepStream variant as a
  transient unit, `tools/detection_truth_compare.py`, 60 s blocks in order
  default / Algo1 / bilinear / bilinear / Algo1 / default, about 3,350 truth
  frames each):

  | Variant | YOLO detection rate | NvDCF coverage | Stray-box frames | Misses bridged | Pipeline fps |
  | --- | --- | --- | --- | --- | --- |
  | default (VIC nearest) | 66.6 / 65.9% | 84.8 / 83.8% | 521 / 556 | 54% | 57.4 / 58.6 |
  | VIC Algo1 | 57.4 / 56.3% | 88.2 / 88.1% | 263 / 205 | 73% | 57.6 / 57.8 |
  | GPU bilinear | 65.2 / 66.0% | 95.3 / 95.1% | 154 / 163 | 86% | 58.1 / 57.4 |

  YOLO's hit rate is unchanged with bilinear, but its boxes are steadier
  (centre error median 2.30 -> 1.89 px, frame-to-frame width change 0.045 ->
  0.032), and NvDCF bridges 86% of misses instead of 54%. VIC Algo1 wins the
  static sweep but loses 10 points of YOLO detection on the moving scene, so
  the static sweep alone is not a reliable ranking.
- **Adopted:** `scaling-compute-hw=1`, `scaling-filter=1` (GPU bilinear) in
  `configs/deepstream/nvinfer_yolo26s_736_drone_person_smoke.txt`; no
  measurable fps cost. Padding colour (black vs grey 114) is not configurable
  in nvinfer and was not changed; it would need nvdspreprocess or a custom
  step.

## 2026-10-02 — NvDCF against CSRT on a recorded moving-scene clip

- **Clip:** `pc.streamer --dump-frames` recorded 11,591 frames (3 min 13 s,
  58.5 fps) of the OpenGL fast-target scene on the simulated mount, with the
  truth box and camera pose for every frame; the camera turned faster than
  0.3 rad/s on 53% of frames. Re-encoded to H.264 at the 7 Mbps uplink rate.
  Drone width 30-37 px (p10-p90).
- **Runs:** `jetson/tools/tracker_clip_probe.py` (YOLO + NvDCF on the Jetson,
  every box logged ungated; production nvinfer with GPU bilinear resize),
  `tools/csrt_clip_run.py` (OpenCV 5.0 contrib CSRT on the Jetson CPU from the
  same YOLO detections), `tools/tracker_clip_eval.py` (scores against truth).
- **Scoring:** a box counts as on target when its centre is within
  max(8 px, half the drone width) of the truth centre. IoU >= 0.3 under-counts
  here: 9.1% of frames had NvDCF boxes centred within 2.2 px of truth but only
  27% of the truth box's height (steep flight legs), which IoU calls misses.

  | Tracker | On target | IoU >= 0.3 | Centre error p50 | Stray | Cost |
  | --- | --- | --- | --- | --- | --- |
  | YOLO alone | 66.3% | 61.0% | 1.8 px | 0% | detector |
  | NvDCF production (960x544, feature level 3, gate 0.3 / 30) | 99.1% | 90.0% | 1.8 px | 0% | 7.6 ms GPU |
  | NvDCF full resolution 1280x720 | 98.7% | 89.6% | 1.8 px | 0% | similar |
  | NvDCF feature level 5 | 85.9% | 77.4% | 1.8 px | 0% | similar |
  | CSRT standalone (one initialization) | 100% | 80.7% | 7.2 px | 0% | 18-21 ms CPU |
  | CSRT hybrid (YOLO, CSRT in gaps) | 100% | 90.0% | 1.9 px | 0% | 20 ms CPU, 306 re-inits |

- Ungated, all NvDCF variants place identical boxes (99.6% on target); the
  settings only change tracker confidence, and a larger feature image lowers it
  below the gate. Production settings are the best of those tried.
- On a single, unoccluded simulated drone both trackers are near perfect; the
  coast gate costs 0.5 points. CSRT never gives up but drifts without detector
  correction (7.2 px), and at 18-21 ms per target per frame on the CPU it
  cannot keep 60 fps even for one target. The scene does not contain the cases
  that matter in the swarm (drones disappearing at a kill, several drones,
  slews between targets) or real imagery.

## 2026-10-04 — Grey letterbox in the engine; YOLO threshold 0.15

- **Padding test** (PyTorch, the 11,591-frame recorded clip, square 736
  letterbox with bilinear resize): drone detected at 0.30 on 67.3% of frames
  with black bars (what nvinfer does), 74.8% with grey (114, as in training),
  65.0% with Ultralytics' own minimal padding. Grey raised the drone's
  confidence on 87% of frames (median +0.056); 976 frames detected only with
  grey, 104 only with black. DeepStream production (black) gave 66.3%,
  matching PyTorch black: after the resize fix the remaining gap was padding.
  The static 18-view sweep had shown no consistent difference.
- **Fix without a preprocessing element:** nvinfer cannot pad with grey, but
  for a 1280x720 stream the bars are always rows 0-160 and 575-735 of the
  736x736 input. `tools/onnx_grey_letterbox.py` prepends
  `x * mask + (114/255) * (1 - mask)` to the ONNX graph; on PC onnxruntime the
  new model fed black-padded frames reproduces the original model fed grey
  frames exactly (max difference 0). `scripts/prepare_jetson_runtime.sh` builds
  `yolo26s_dataset2_e100_736_grey1280x720.engine` (FP16, trtexec).
- **DeepStream on the clip (YOLO + NvDCF, centre criterion):**

  | Engine | YOLO threshold | YOLO detection | False alarms | NvDCF coverage | IoU >= 0.3 |
  | --- | --- | --- | --- | --- | --- |
  | black bars | 0.30 | 66.3% | 0 | 99.1% | 90.0% |
  | grey bars | 0.30 | 73.0% | 0 | 100% | 97.5% |
  | grey bars | 0.20 | 82.7% | 0 | 100% | 99.0% |
  | grey bars | 0.15 | 86.5% | 0 | 100% | 98.9% |
  | grey bars | 0.10 | 90.3% | 0 | - | - |

  Rendered sweep, grey engine: drone / person views 5 / 8 of 9 at 0.30 (black
  bilinear 6 / 9), 6 / 9 at 0.15, zero false positives on the 540 blank frames.
  Grey-engine drone confidence on target: p25 0.28, p50 0.48, p75 0.61.
- **Adopted:** grey engine and `pre-cluster-threshold=0.15`. Detections between
  0.15 and NvDCF's `tentativeDetectorConfidence` (0.20) can only extend
  existing tracks. The simulator has no real clutter; false alarms at 0.15 need
  checking on real footage.
- **Kept:** coast gate 0.3 / 30 (no change on the clip; in the swarm, coasting
  boxes below tracker confidence 0.2 were on a drone 1-7% of the time) and the
  planner's `low_conf_threshold` 0.60. That setting is a soft lock-time penalty
  (0.2 s x (0.60 - conf) / 0.60, about 0.05-0.1 s at typical confidences), not
  a gate, and the learned swarm policy's `time_to_engage_norm` feature was
  trained with it.

## 2026-10-04 — Panel controls integrated (operator agent, master arm, manual slew, engage)

- **Gap found:** of the panel's controls, the new pipeline used only the
  E-stop, the control switch (as "auto off") and the fire-control switch. The
  joystick only drove the screen menu; the fire button and safety switch did
  nothing; the operator could not choose a target.
- **Semantics (decided by the user):**
  - Safety switch = master arm: auto and manual motion both need it.
  - Control switch = manual: the joystick slews the gimbal through the
    controller (not the old direct-RS485 `rpi/manual_control.py` path).
  - Fire button = engage confirmation of the current target (logged; no
    effector).
  - The operator can cycle through tracks and lock one.
  - The menu may switch mode, toggle recording and set the target type.
- **Controller** (`jetson/control/video_controller.py`, `engagement.py`):
  - Manual intent (reason `manual`): joystick rate clamped to
    `controller.manual_rate_limit_rad_s` (default min(0.5, rate limit)),
    slew-limited by `manual_accel_limit_rad_s2` (2.0), inside the travel
    envelope.
  - The bridge accepts `manual`.
  - `auto_allowed` now needs `master_arm`.
  - Fire presses are recorded as `engage` or `engage_refused` (with the
    reason), and the last engagement is sent in the diagnostics.
- **Operator agent** (`jetson/operator_agent.py`, unit
  `idcs-operator-agent`, enabled at boot):
  - REP on `net.zmq_operator_command` (5590).
  - PUB `OperatorSelection` on `net.zmq_operator_selection` (5591, loopback)
    to the DeepStream target selector.
  - Lock is released after `operator.lock_lost_s`.
  - Target classes replace `swarm_eval.excluded_target_classes` at runtime
    and are persisted.
  - Modes are configured unit sets (camera / PC video / standby, never HIL)
    and are refused while a motor unit runs; recording starts and stops
    `idcs-recorder`.
- **Panel screen:**
  - Targets page: the cursor outlines a track; right locks it.
  - System page: mode, recording and target type, each behind a confirm page.
  - Panel page: every input.
  - Mode chip SAFE / STANDBY / ARMED / MANUAL / E-STOP; ENGAGE banner.
- **Verified 2026-10-04 on the real camera (deploy-72):**
  - Locked person track 11 from the Pi. The selection became policy
    `operator_lock` system-wide (Jetson OSD TARGET, Pi red LOCK box); release
    returned to the planner.
  - Display 29-30 fps.
- **Not verified:**
  - Manual slew and engage on hardware: no motors until the wiring is
    repaired, and the safety switch reads off.
  - Mode switching and recording toggles live.
- **Open decision:** an operator lock currently overrides the target type
  (a person could be locked with only drones targeted).

## 2026-10-05 — Pi movement and fire switch semantics corrected in source

- User clarified the panel contract: GPIO12 high enables both automatic and
  manual movement; GPIO16 controls only whether the momentary fire button is
  enabled. E-stop and stale panel state still block motion. The controller's
  manual path now requires a fresh `movement_enabled` safety observation,
  while `auto_allowed` no longer depends on GPIO16. The old `master_arm`
  protocol field was renamed `fire_arm` to avoid retaining a misleading motor
  authority name; an old Pi sender leaves fire disabled by default until both
  endpoints are deployed together.
- The Pi screen derives SAFE from GPIO12, then MANUAL or ARMED from the mode
  switch. A separate bottom-right chip displays `fire off`, `fire ready`, or
  `FIRE BUTTON` from GPIO16 and the button. A button press has no physical
  effector; the controller
  continues to record a tracked-target engagement or a refusal reason.
- GPIO22 now indicates GPIO12 on with E-stop clear; GPIO25 indicates fire arm;
  GPIO23 indicates an enabled fire-button press. GPIO18 remains the running
  light and GPIO24 the E-stop light. All are active-low; E-stop extinguishes
  the movement and fire indicators. Removed the Pi runtime's perception
  subscription formerly used to drive GPIO22/25 as target/track lights;
  target and track information remains on the HDMI screen.
- The deployed Pi had reported resting yaw ADC around 118–119 while the old
  8-count deadzone produced about -0.07 rad/s. The default deadzone is now
  12 counts, which covers that observed idle reading; actual neutral and
  full travel still need a bench check before manual motor motion.
- Source verification: focused GPIO/controller/display tests passed 62 with
  three optional skips and one Windows-only stale-lock deselection before the
  deadzone change. The broader Windows-compatible suite after that change
  passed 557, skipped nine, deselected three, and passed 12 subtests.
  Two final assertions covering manual independence from GPIO16 and a
  fire-button press with GPIO16 off passed in a 64-test focused rerun.
  No source was deployed and no motor or HIL command was issued. The live Pi
  still runs the previous `deploy-72` behavior until a coordinated release.

## 2026-10-06 — Panel switch/lamp circuit correction in source

- User clarified that GPIO12 and GPIO16 switch contacts share their indicator
  lamp supply. The earlier draft gated GPIO22/25 on the sensed switch state,
  creating a circular dependency: an unpowered lamp could leave its input
  low even when the switch was closed. GPIO22/25 now power the two circuits
  continuously while the Pi panel runtime runs, including during E-stop;
  cleanup turns them off. They are lamp supplies, not switch-state outputs.
- GPIO12 enables automatic tracking only. Manual joystick authority comes
  from the latched GPIO5 control switch, with fresh panel state, a valid
  gimbal and no E-stop, regardless of GPIO12 or GPIO16. GPIO16 enables the
  fire-button indication and engagement record only. Screen mode priority
  is now E-STOP > MANUAL > SAFE (auto off) > ARMED.
- Source-level GPIO simulation covers a switch whose input can read high
  only when its lamp is powered. Missing GPIO/control-switch input now leaves
  manual selection off rather than falling back to manual. Focused controller,
  GPIO and display tests: 65 passed, 3 optional skips, 1 Windows-only stale
  PID-lock test deselected. The broader Windows-compatible suite passed 559,
  skipped 9, deselected 3 (Windows PID check, optional trimesh mesh test,
  missing historical fit artifact), and passed 12 subtests; four GStreamer
  test modules could not import `gi` on Windows. No motor/HIL action was
  performed; physical circuit and joystick-neutral behavior need a bench
  check after the wiring is repaired.

## 2026-10-06 — Pi Camera/Simulator menu coordination implemented and isolated-tested

- Active scope is the panel menu video-source switch, not the stale V3 motor
  verification goal. Source base: `7bc8fe2` (`deploy-73`) with this entry's
  implementation uncommitted. Runtime checks found Jetson/Pi clean at
  `deploy-73`, PC clean at `deploy-62`; no runtime checkout was changed.
- Replaced the ambiguous `PC video` choice with **Simulator**. The Pi's
  System → Mode menu offers Camera, Simulator and Standby with Cancel-first
  confirmation. System status now exposes transition stage, PC agent online,
  acknowledgement pending and the completion/error message.
- Added `common/pc_mode.py`, `jetson/pc_mode_channel.py`, `pc/mode_agent.py`,
  PC agent/camera UI systemd units, `configs/pc/operator_local.yaml`, and
  deterministic protocol/menu tests. The PC agent connects out to Jetson
  port 5592 and can only start/stop simulator targets or the read-only camera
  UI. No inbound PC control endpoint or Jetson SSH access is required. This
  channel assumes the existing trusted LAN, not authenticated public access.
  The previously rejected unrestricted PC SSH-key installation was not
  performed; PC `authorized_keys` remains unchanged by this work.
- Source transition order is PC outgoing source/UI stop → both Jetson video
  pipelines stop → incoming Jetson pipeline start → incoming PC source/UI
  start → readiness. Stopping both pipelines also resets tracker state when
  restarting the same source. Target lock and cached track IDs are released.
  A healthy systemd target alone is insufficient: its individual services,
  three unique fresh metadata frames in the expected source clock domain,
  and fresh encoded-return health are required. Old buffered observations
  cannot qualify the restarted pipeline; detector target presence is not
  needed. Failed starts/readiness restore the previous source when confirmed;
  lost acknowledgements remain pending and cannot be overtaken. Session
  restart never replays an old action; unconfirmed recovery is shown explicitly.
- Motor/HIL guards now include the actual Jetson live controller and serial
  owner as well as HIL/bridge, plus the PC HIL streamer. Unknown/transitioning
  owner status fails closed. Mode action unit lists cannot name motor services.
  Simulator uses same-host synthetic observations/control and the ideal plant,
  never physical encoder pose. Camera controller stays shadow. Software-only
  sim and camera UI binds no longer assume a PC LAN address; hardware/HIL
  timing is unchanged. `net.return_ip` still explicitly configures PC return
  video; Pi receives its separate configured mirror. Changing PC control
  identity therefore needs no agent address update, but changing its return
  destination still needs deployment config.
- Verified with fake systemd runners, empty-track source frames, duplicate
  tasks, dropped acknowledgements, offline/restarted peers, stale/wrong-domain
  frames, failed Wants children, source rollback and motor-owner refusal.
  Final Windows-compatible suite: **589 passed, 12 skipped, 3 deselected,
  12 subtests passed**. The same four `gi`-dependent streamer modules and three
  known environment/artifact cases remain excluded; new real-menu tests skip
  on Windows because `gi` is absent. Post-final-unit-order correction focused
  config/protocol/operator rerun: **48 passed**. `git diff --check` passed.
- Isolated source snapshots in `/tmp/idcs-menu-validation.*`, not runtime
  replacements: Jetson **41 tests passed**; Pi **3 actual-menu navigation tests
  passed** using stdlib unittest, and display GStreamer preflight passed.
  PC mode agent, camera UI and 720p60 stable-substitute streamer preflights
  passed, including loopback source timing and `moves_physical_mount=false`.
  `systemd-analyze --user verify` caught a reciprocal UI After-ordering cycle;
  changed to acyclic one-way ordering and verified successfully. It still
  emits the unrelated installed `spice-vdagent` StandardError/Install warning.
- No production service restart, source switch, motor/HIL operation, commit,
  push or tagged deployment was performed for this implementation. Pi panel
  PID 45307 and display PID 45342 remained unchanged, both NRestarts=0;
  Jetson camera/perception/shadow controller/operator services remained active,
  all four motor/HIL owners inactive. Existing camera health was about 60 fps
  processing / 30 fps encoded return. Temporary validation copies are removed
  after checks; no extra runtime test process is left running.
- Remaining release gate: commit/tag when requested, deploy the coordinated
  source/units to PC+Jetson+Pi, enable `idcs-pc-mode-agent` on PC, restart only
  operator agent and Pi display, then verify Camera → Simulator → Camera on
  the Pi with all motor/HIL owners still off. Isolated tests/preflight are not
  live switching acceptance. Full steps are in `docs/operator_display.md`.

## 2026-10-06 — Uncommitted menu trial deployed; two live switch cycles passed

- User explicitly requested deployment and testing first. No commit, tag or
  push was made. Deployed separate source snapshots on PC, Jetson and Pi:
  `~/Desktop/project/IDCS-trials/menu-20261006-01` (initial failing trial) and
  `menu-20261006-02` (corrected, currently active). Original runtime checkouts
  remain clean at PC `deploy-62` and Jetson/Pi `deploy-73`; service WorkingDirectory
  and PYTHONPATH select the trial, so runtime tags alone do not identify active
  code. Unit backups and generated unit definitions are under `.deployment/`.
  Assets/native parser link to the existing runtime, not duplicated models.
- Added `tools/install_menu_trial.py`: installs only allowlisted menu/video/
  software-sim units, backs up each installed unit, refuses an unexpected
  snapshot path or symlink unit, and offers definition-only rollback. It never
  starts/stops/enables a service. Added `tools/verify_menu_switch.py`: bounded
  Pi menu/client test with phase records, expected-domain unique source frames,
  a three-second stable check, safety-state assertions and JSON reports. It
  does not touch GPIO, synthesize joystick hardware, or open a second display.
- Trial 01 camera passed; Simulator produced video but failed individual-service
  readiness and **automatically restored Camera**. Live systemd inspection
  found shared panel/UI/recorder services were PartOf both mutually conflicting
  sim/sim-swarm targets; incoming shared jobs were cancelled, while streamer
  and controller alone ran. Separately, the synthetic panel still constructed
  the removed `master_arm` field, forbidden by the current strict schema.
- Fixed shared lifetime with required `idcs-sim-session.target`; shared services
  are PartOf only this nonconflicting session. It stops when unneeded; menu
  explicitly stops it and requires it during Simulator readiness. Added its
  stop/status to the narrow PC protocol. The synthetic panel now enables only
  auto control and explicitly leaves `fire_arm=false`. Regression tests cover
  schema construction and nonconflicting shared ownership. Restarted only PC
  mode agent, Jetson operator agent and Pi display to activate the correction;
  video source/controller-shadow/simulator children were changed by mode actions.
  Never started/stopped bridge, serial, HIL target or physical live controller.
- Trial 02 **Camera → Simulator → Camera passed**, followed by separate repeat
  Simulator and Camera confirmations, also passing. Times including a three-second
  stable check were 11.964 / 14.234 / 12.004 seconds for the main cycle and
  19.343 / 11.941 seconds for the repeat. Cold source readiness is therefore
  around 9–16 seconds, not seamless switching. Main/repeat source domains were
  `jetson_monotonic` / `pc_monotonic` as required; target recognition was never
  a test gate. No pending PC acknowledgement or busy state remained.
- Actual Pi compositor screenshots and service logs verified live source imagery:
  Simulator showed the rendered drone with detection/tracking and `sim REC`;
  Camera showed the real lab and person tracking. Pi return video settled at
  about 30 fps with metadata consumed at 20 Hz. PC simulator renderer ran
  about 55–56 fps against its 60-fps target; PC UI decoded return video and
  logged the operational HUD. Pi `ctrl --` in pure sim is expected: the synthetic
  controller's diagnostics stay on PC loopback, not the physical Jetson channel.
  This is source/menu/transport acceptance, not detector-quality or motion tuning.
  Physical joystick/menu button operation remains untested.
- Final state: Camera ready, PC camera UI and mode agent healthy, no restart
  loops. Pi display PID 45885 stayed up across the corrected live cycles;
  real GPIO owner PID 45307 was never restarted. Physical Jetson HIL/bridge/
  serial/live-controller units remained inactive. All simulator targets/services
  (including shared session, panel, UI and recorder) and PC HIL streamer were
  inactive after returning to Camera. Live helper/test processes exited.
- Verification after fixes: **591 Windows-compatible tests passed, 12 skipped,
  3 deselected, 12 subtests passed** with the same documented environment
  exclusions; focused regression 50 passed; deployed Jetson protocol/operator/
  synthetic-panel tests 40 passed; Pi actual-menu tests 3 passed. PC unit
  transaction verification passed with only the unrelated installed spice-vdagent
  warning. Model SHA256 `9df92a1175b18e76f3ffb105e86590b32499a64ef4068b371a39558bfc155d27`;
  ideal-plant/sim overlay SHA256 `9c3c7f409f1bfe19d667bed736966526e13aa4fdc216dbaad8bd981bf5533232`.
- Provenance: source base `7bc8fe2`, dirty worktree; archive 01 SHA256
  `a4f30508b5fc2e4fcf92aeb8220f9f07705de911db1096d24ac5af66b10dea73`,
  archive 02 SHA256 `c20c341b9326c86876098a97061fdb800cdd6bcddb2ad006be037d0ee3df57bb`.
  Test helper SHA256 `ed1dd7a545d12df9ed499c3042b0266d98ad0d4dc3b1450163800bb2349119c6`.
  Reports remain on Pi in both snapshots' `.deployment/` and locally outside
  the repo at `C:/Users/Lab412/idcs-dev/menu-trial-20261006-reports/`:
  `failed-first-trial.json`, `camera-sim-camera.json`, `repeat-sim.json`,
  `repeat-camera.json`. Local actual-screen reference:
  `C:/Users/Lab412/idcs-dev/pi-menu-sim-20261006.png`.
- Remaining release step is commit/tagged rollout when requested. Keep active
  trial 02 and its backups until all affected services are moved off it. No
  controller gains or hardware tuning were changed by these tests.

### 2026-10-06 — Target-driven panel lamps and shared-contact validity (local only)

- User changed the requested indicator policy: safety on for tracking, fire-control
  on for target availability, both with turn-off hysteresis; yellow for hardware
  availability. User clarified that **only the fire-control and safety contacts**
  depend on indicator power. This supersedes the continuously powered-lamp design
  for the new local implementation, not the still-running deploy-73 GPIO service.
- Added pure `rpi/panel_indicators.py`: fire-control means a current detector
  registration or observed track; safety means the selected visual track is
  currently observed (not tracker coast and not proof of physical movement).
  Independent one-second continuous-absence off delays are configurable in
  `rpi.runtime_control.indicators`; presence lights immediately, reacquisition
  cancels pending off. Freshness loss overrides hysteresis at 0.5 seconds.
  Source-time progress rejects replay/out-of-order records. Receive watchdogs
  use only Pi monotonic receipt time; no cross-host time subtraction or claims
  of qualified control timing. Host clock resets require resetting the panel
  runtime's stream frontiers (restart); this fail-closed limitation is documented.
- `rpi.runtime_control` subscribes read-only/latest-only to V2 perception and
  physical gimbal state. No service start or motor command is introduced.
  Added optional strict `CamState.hardware_available` proof from the physical
  bridge: every configured motor must have fresh, timing-valid reply telemetry
  under the existing encoder stale threshold. IMU-only, synthetic and old
  publishers cannot assert availability. Yellow also has its own 0.5-second
  receive watchdog; it is independent of fire-button/E-stop state, and means
  communication availability, not mechanically qualified tracking or enable.
- Config explicitly maps shared GPIO22 -> 12 and GPIO25 -> 16. Unpowered
  contacts are unreadable and grant no auto/fire permission, not latched
  physical switch-off. Power-up withholds the contact for one poll (normally
  5 ms), then rereads it; no stale high survives loss or reacquisition, and
  shared contacts cannot use latch mode. Lamp decisions never depend on these
  contacts or controller authority, avoiding a dark-contact startup deadlock.
  No probe flashes. GPIO5 manual selection, GPIO13 fire button and GPIO6 E-stop
  remain independent; green/red meanings unchanged. E-stop still blocks motion
  regardless of indication. GPIO12 auto authority disappears after its target
  lamp off delay, so automatic idle-return cannot continue past that cut;
  manual authority is unaffected. Hysteresis does not extend target validity.
- PanelState now includes contact validity and lamp requests. Panel page shows
  `input unreadable` beside the affected permission, distinct from a readable
  off contact; a compact lamp summary is placed ahead of detailed input rows.
  Updated operator documentation and current AGENTS handover. New module/test
  are intent-to-add in Git for branch file tracking; no commit or push.
- Controlled verification: schema-valid synthetic target frames, independent
  delays, coast/loss/reacquisition, source switching, stale/duplicate/invalid
  telemetry, missing/false physical proof, bridge publication and all-required
  motor reply checks. Fake GPIO models the shared electrical supply, including
  a switch opened while dark, newly powered contact guard, immediate permission
  removal, independent other inputs, and all-off cleanup. Focused gate: 75
  passed, 3 skipped, 1 deselected before the final config fixture; final focused
  gate 76 passed, 3 skipped, 1 deselected. Full Windows
  compatible gate: **608 passed, 12 skipped, 3 deselected, 12 subtests** in
  36.14 seconds, base `7bc8fe2` plus dirty menu/indicator work. Four GStreamer
  streamer modules remain excluded on Windows; deselections remain Windows
  PID probing, optional trimesh and missing historical fit artifact. No learned
  detector effectiveness, GPU, camera or motor result is inferred from this.
- **Not deployed or hardware qualified.** No remote files/units/GPIO were
  changed and no motor/HIL/serial/bridge runtime was started or stopped.
  Existing camera/menu trial remains active; Pi GPIO remains deploy-73.
  Real panel settling, lamp visibility, switch interaction, Pi polling cost
  and real physical hardware-proof behaviour remain bench/live acceptance
  items. The one-poll software guard is not measured electrical qualification.

### 2026-10-06 — Indicator release deployment requested

- User reports the last change tested and explicitly requests commit/deployment.
  Release includes both previously validated menu switching and the new lamp
  policy; all dirty files are from these two tasks. Preflight focused gate:
  114 passed, 6 skipped, 1 deselected; prior full gate 608 passed.
- Read-only owner checks: Pi GPIO PID 45307 (deploy-73), display PID 45885
  (menu trial 02); Jetson physical HIL/bridge/serial/live-controller inactive,
  menu agent PID 833291, camera PID 842129. PC menu agent PID 593759 and
  camera UI PID 607219 remain trial 02, simulated/HIL sources inactive.
  Runtime checkouts are clean. No duplicate GPIO owner found.
- Scope: update committed source on Pi/Jetson, install only Pi GPIO/display
  unit definitions and restart only these two Pi services. Leave PC and Jetson
  video/menu processes alone; do not start, stop or test motor services. PC
  lacks the deploy-73 Git base, and has no indicator-source change to activate;
  its already-tested menu trial is deliberately preserved rather than expanded
  into a PC runtime migration. Use an incremental Git bundle from deploy-73.
  Activation evidence will be recorded after the live check; no push requested.

### 2026-10-06 — Indicator release activated on Pi; Jetson source installed

- Source commit `e49efa2` includes the tested menu and indicator changes.
  Pi/Jetson clean runtime checkouts received only the incremental commit bundle
  from deploy-73. Pi unit definitions were backed up to
  `~/Desktop/project/deployments/indicators-20261006/`, then only `idcs-manual`
  and `idcs-operator-display` were installed/restarted. Both now use
  `IDCS-runtime`: PIDs 46279 / 46299, NRestarts 0, active. User explicitly
  authorized commit/deploy and reported the last change tested. No claim is
  made about which physical bench checks that statement covered.
- Installed Pi tests: 16 GPIO/config/session-lock unittest cases passed with
  fake GPIO; `rpi.operator_display --check` passed against real Pi GStreamer.
  Installed Jetson focused contract/GPIO/bridge tests: 53 passed. No second
  GPIO runtime or display was launched; tests did not operate real GPIO.
- A bounded read-only verifier sampled **201 PanelState messages in 10s**,
  with zero contract/permission errors. Fire-control lamp on for 97 samples,
  its input unreadable for 104; safety lamp off/input unreadable for all 201;
  yellow off throughout, as expected with the physical bridge inactive.
  Independent manual/fire/E-stop inputs stayed readable. Dark contacts never
  granted permission. Last state: auto enabled, fire arm false, manual false,
  E-stop false, joystick idle. Read-only pin capture: GPIO22 low/on, GPIO12
  high; GPIO25 high/off, GPIO16 low; green low/on, yellow/red high/off.
  This is deployment/contract acceptance, not detection-quality or actuation
  acceptance; selected-tracking/on behaviour is covered by deterministic tests,
  not by this live interval. GPIO/display CPU averaged 21.4%/46.1% at capture.
- Useful verifier and JSON report remain outside the repo on Pi at
  `~/Desktop/project/deployments/indicators-20261006/`:
  `verify_indicator_deployment.py`, `live-panel.json`; the verifier reads ZMQ
  and pin levels only and refuses durations outside 2-30s. Local verifier is
  `C:/Users/Lab412/idcs-dev/verify_indicator_deployment.py`. Keep unit backups
  for rollback: restore them and source deploy-73 only if needed, without
  touching any motor service. Trial 02 remains required by active PC/Jetson
  processes; do not remove it or claim a full trial-to-runtime migration.
- Final release tag `deploy-74` includes this documentation record (source
  code unchanged from the activated commit). Source checkouts will advance
  to that final tag without another Pi restart. No PC runtime migration,
  Jetson video/menu restart, motor command, bridge/serial/HIL activation,
  model change, tuning change or remote Git push was requested/performed.

### 2026-10-06 — Safety follows applied tracking; manual-mode exception (pending deployment)

- User requests implementation of safety-on for either simulator or gimbal
  target tracking, with manual mode not excluded. Replacement policy: fresh
  applied **live** consumer status with reason `tracking`, or manual exception.
  GPIO5-selected manual qualifies without a target/perception/actuator status;
  fresh applied live `manual` status at either consumer also qualifies. Shadow
  status and visual selection alone do not. Zero-rate tracking at a centred
  target qualifies; coasting, idle-return and limit holds do not independently
  qualify. E-stop extinguishes safety immediately. Normal fresh absence retains
  the one-second off delay; missing/stale activity bypasses it after 0.5s.
  Leaving local manual retains the off delay, but stale remote manual does not
  extend the watchdog. Fire-control/yellow, GPIO12/16 authority, shared-contact
  validity and engagement acceptance rules remain unchanged. No effector.
- Added strict read-only `AppliedControlActivity`, accumulated-age envelope,
  session/sequence progress guard and intent-consumer monitor. Simulator marks
  only after applying an accepted intent; bridge marks only after successful
  forwarding to its serial queue and requires valid fresh feedback from every
  configured motor. This is receiver apply/forward proof, not firmware write
  ACK, encoder alignment or mechanically effective tracking qualification.
  Expired/shadow/rejected intents, failed sends and missing optional activity
  cannot assert active tracking. Old publishers fail closed rather than falling
  back to visual state or controller diagnostic text.
- PC mode agent reads simulator CamState on loopback 5572, calculates sample
  age on that same host, then includes it in the existing PC-initiated poll to
  Jetson 5592. It requires exactly one active matching simulator streamer/
  controller pair, rejects conflicting owners and any HIL streamer, and samples
  age **after** the potentially slow systemd query. Jetson publishes read-only
  simulator status at `net.zmq_sim_activity` (5593); transitions withhold it.
  Pi receives that relay alongside existing gimbal CamState. Relays accumulate
  same-host elapsed age; repeated polls/duplicates/out-of-order records cannot
  refresh old consumer proof. Restart sessions retire previous sessions.
  No PC identity, inbound PC control port or SSH authorization change is needed.
  Network transit is not qualified by these indication watchdogs; no cross-host
  monotonic subtraction or new control-clock/motion authority was introduced.
- Pi Panel page shows the safety reason separately from ARMED/SAFE. Updated
  operator documentation and AGENTS handover explicitly distinguish the pending
  policy from still-active deploy-74 (observed visual selection). New module
  and test are intent-to-add for branch file tracking; no commit or push.
- Deterministic verification exercises sink application, centred zero-rate,
  shadow/expiry/loss/coast/holds, both manual exceptions, E-stop, off delays,
  stale negative/positive status, duplicate/out-of-order/null relay, backend
  restart/retired replay, conflicting owners and slow PC unit queries. Fake
  GPIO checks manual safety power/contact recovery and emergency invalidation.
  End-to-end relay replay uses deliberately offset clocks. CPU simulator test
  uses an empty 64x36 ideal-plant scene with synthetic ControlIntent; no learned
  detector, physical telemetry or motor effectiveness is needed for these gates.
- Final Windows-compatible suite: **637 passed, 12 skipped, 3 deselected,
  12 subtests passed** in 39.17s; focused transport/panel gate: 133 passed,
  3 skipped, 1 deselected. Windows excludes four GStreamer streamer modules;
  existing deselections are Windows PID probing, optional trimesh, and missing
  historical fit artifact. Isolated Linux PC snapshot
  `~/Desktop/project/IDCS-trials/safety-activity-20261006`: **116 passed** in
  1.61s, including those four streamer modules plus relay/panel/bridge contract
  and FakeGPIO tests. One existing GLib deprecated-signal warning. No duplicate
  pytest process existed before starting the Linux check; all tests exited.
  Initial Linux fixture failures (CamState before first read, cross-test-module
  import and missing SMBus mock) were corrected and the gate rerun successfully.
- Provenance: base `0676c2a30f2256b9cbdea903dcd4d6029960391a` plus dirty
  implementation. Deterministic per-test configs/clocks/inputs are retained
  in the source tests; these are not production camera/model timing surveys.
  Modified base config SHA256s, as local file bytes:
  network `6d56d89ed2d0af1a048ecdbba2412e596934cfe4ae143d7e22bd425ba2e156bd`;
  operator `76f795b1dc2b9e64a34d87ddc974f5016be54672092f5f3ecb0f7db797a6a000`;
  panel `45959d11fc156d61baa344a3eb03a3156825d2682a3b6c0482b9b8b4cbadb83f`.
  Source transfer archive is outside the repo at
  `C:/Users/Lab412/idcs-dev/safety-activity-20261006.tar`; the isolated snapshot
  received later test/code fixes, so that archive is not the final source digest.
- **Not deployed/committed or hardware qualified.** Only isolated test files
  were transferred to PC, not active runtime checkouts, unit definitions or
  GPIO. No service restarts, camera/source switches, controller runtime launch,
  bridge/serial/HIL operation, model or gain change, or motor command occurred.
  Activation requires coordinated PC simulator/mode-agent, Jetson operator-agent
  and Pi GPIO/display updates. Bridge source also changes, but the repaired-
  wiring/all-motors-answer rule still prohibits starting it. Real lamp/contact
  behaviour and live producer/relay acceptance remain deployment/bench gates;
  active deploy-74 and existing menu trial remain unchanged.

### 2026-10-06 — Safety-activity snapshot deployed and verified over SSH

- User requests SSH testing after deployment. No commit was requested, so
  activated the existing dirty-worktree source as a versioned snapshot on all
  three hosts: `~/Desktop/project/IDCS-trials/safety-20261006-01`. Tagged runtime
  checkouts remain clean/unchanged: Pi/Jetson deploy-74, PC deploy-62. Source
  archive SHA256 `641a7037cbf621bc82af00bad92fe80af62814c825d9d6ffb3c483ed8d085309`
  was verified identically on every host before extraction. Local archive:
  `C:/Users/Lab412/idcs-dev/safety-deploy-20261006-01.tar`. Base commit remains
  `0676c2a` plus uncommitted safety work; no model/gain changes.
- Preflight checked existing process owners, clean tagged checkouts, inactive
  actual motor owners (`idcs-hil.target`, `idcs-bridge`, `idcs-serial`,
  `idcs-controller`), inactive PC HIL/simulator sources, and free Jetson 5593.
  Remote config checks passed for PC agent/simulator and actual Pi display
  elements. Focused source tests passed: PC **58**, Jetson **103**, Pi **17**
  stdlib FakeGPIO unittest cases. No extra real GPIO/display runtime, firmware
  operation or detector dependency was introduced by those tests.
- Scoped installer `install_safety_snapshot.py` lives outside the repo locally
  at `C:/Users/Lab412/idcs-dev/` and in each snapshot's `.safety-deployment/`.
  It validates source/unit targets, preserves existing unit content except
  WorkingDirectory/PYTHONPATH source references, backs up before install, and
  daemon-reloads only. Repointed PC agent plus normal/swarm simulator streamers,
  Jetson operator agent, and Pi manual/display. Restarted only active status
  consumers (PC agent, Jetson operator, Pi manual/display). Existing video/UI,
  simulator controller/panel/session units stay on menu trial 02; their control
  contracts tolerate optional activity. No tagged-runtime source overwrite,
  enable/disable operation, motor unit installation or physical service start.
- Bounded read-only sampler `verify_safety_activity.py` subscribes to actual
  Pi PanelState and Jetson simulator relay, reads pin levels via `pinctrl get`,
  and checks shared-contact validity/permission, safety reason and yellow-off.
  It never sets GPIO or synthesizes panel/fire input. All reports passed:
  - Camera inactive: 200 PanelState / 625 relay samples in 10s, safety off for
    all 200 with `no fresh actuator status`; GPIO25 high/off.
  - Actual menu/client switch to Simulator passed in 17.232s with 197 distinct
    perception frames and encoded return readiness. Deterministic simulator
    ground-truth perception, not learned detector recognition, drives control.
    New streamer PID 837739, unchanged-code simulator controller PID 837800;
    physical HIL remained inactive. Streamer resolved config digest
    `11a3b33000735d4032c67621eacdbfe174ea186c61e20184318f5c9d21a6f14b`,
    stable-substitute ideal plant, 1280x720/60fps, loopback-only intent/state,
    simulated latency 100ms, `moves_physical_mount=false`.
  - Tracking: 201 PanelState / 620 relay samples in 10s; safety ON for all
    201 with `sim tracking`, GPIO25 low/on, GPIO16 readable (physical contact
    low, fire not armed), yellow OFF throughout. Applied-live relay proof and
    actual output agree. No false permission from dark contacts.
  - Watchdog: stopped **only PC mode agent**, while streamer/controller kept
    running with the same PIDs. 20s capture: 263 tracking/on, then 137 stale/off
    PanelState samples; relay became null, GPIO25 high and GPIO16 unreadable
    with fire permission false. The observed OFF transition at capture time
    13.196s is not a 13s watchdog: stop was issued mid-capture after its first
    10s tool yield. No qualified cross-host reaction-time measurement is claimed.
    Deterministic tests independently verify the configured 0.5s age boundary.
  - Restored PC mode agent: 101/101 PanelState samples safety ON in 5s,
    same simulator activity session and fresh sequences; GPIO16 readable again.
  - Returned through actual menu/client to Camera: 12.227s, 210 distinct source
    frames plus encoded return readiness. Final 100/100 PanelState samples OFF,
    313 null relay samples, GPIO25 high; software simulator/HIL streamer inactive.
- Final owners all active with NRestarts 0: Pi manual PID46924, display PID46944;
  Jetson operator PID919524; PC mode agent PID839045 (deliberately restarted
  after watchdog test). Camera/UI returned on trial 02: Jetson camera PID920194,
  PC camera UI PID839327. Simulator streamer/controller are now inactive; HIL,
  physical bridge/serial/live controller remain inactive with PID0. Checks and
  sampler processes exited. No motor command was sent. Manual/E-stop exception
  was remote-tested with fake GPIO, **not** physical switch operation; live
  gimbal activity remains unqualified under the repaired-wiring standing rule.
- Reports: active Pi snapshot `.safety-deployment/reports/` contains
  `camera-inactive.json`, `menu-to-sim.json`, `sim-tracking.json`,
  `relay-watchdog.json`, `relay-recovery.json`, `menu-to-camera.json`,
  `camera-restored.json`. Copies outside the local repo:
  `C:/Users/Lab412/idcs-dev/safety-deployment-20261006-reports/`. Preserve both
  safety snapshot and menu trial 02 while units reference them. Unit backups
  and `units.json` on each host provide rollback: run that snapshot's installer
  with matching `--host`, `--snapshot` and `--rollback`, then restart only the
  affected status consumers (and restart simulator source only if active).
  Rollback does not grant motor authority. New policy is now deployed; the
  preceding local-only entry is historical. Documentation updated locally;
  snapshot source predates this deployment-result record. No commit/tag/push.

### 2026-10-06 — Safety-activity commit authorized; automatic joystick audit

- User requests commit of the implemented/SSH-validated safety activity work.
  Commit scope includes the read-only consumer proof/relay, Pi manual exception,
  deterministic tests, deployment evidence and handover; no push, new deployment,
  tagged-runtime migration or service restart is part of this request.
- Audited `PanelNavigator`, `Menu.handle`, display event dispatch and controller
  manual gate: automatic mode with the menu closed ignores up/down/left and
  right opens the menu. Open-menu directions navigate/enter/back only. Joystick
  rates cannot override automatic tracking because manual slew requires fresh
  `manual_active` authority. No directional target-selection, aim-bias or direct
  slew shortcut exists outside the menu. Manual/E-stop suppress joystick menu
  events. Operator documentation now states this explicitly; no input behavior
  changed. Existing menu/input/controller tests are the verification boundary.
- Pre-commit focused gate: 133 passed, 3 skipped, 1 deselected in 4.85s;
  `git diff --check` passed. Prior full/local and SSH live results remain above.

### 2026-10-06 — Console Planner/Operator target picker implemented and sim-tested

- User authorizes implementation and simulation testing; console means the
  physical GPIO panel/joystick, not a required PC terminal or keyboard. Closed
  left opens a target picker; up/down preview only, right confirms once/closes,
  left cancels with no command. Closed right still opens the normal menu.
  Fixed first row **Use planner** explicitly returns to Planner. Rows and
  command identities are frozen at opening and revalidated by the agent, so
  reorder/disappearance cannot change the target underneath the cursor.
  Manual GPIO5 and E-stop suppress joystick menu navigation/cancel the picker.
  GPIO12 auto permission, GPIO16 fire permission and fire indication are unchanged;
  Operator target selection is not manual motor authority.
- Added strict source/session-scoped target catalogs and explicit selection
  mode to operator messages/state. Camera catalog uses real V2/NvDCF tracks and
  a UUID per DeepStream process; software Simulator catalog uses its ground-truth
  IDs and streamer session. Matching numeric IDs are never mapped between
  sources. PC mode-agent polls carry catalogs out to Jetson and return selection
  authority to PC loopback 5579, without a fixed inbound PC LAN connection.
  Loopback ground-truth 5574, actual sim controller and SIM HUD now share the
  applied selection; Pi picker/LOCK overlays use that catalog. Learned Jetson
  detection/tracking and return video remain running, but are not the controller
  acceptance oracle. No motor gains, plant model or production timing changed.
- Target loss clears only the lock after 1s; Operator mode remains and produces
  no replacement selection. Source/session mismatches, stale catalogs and
  retired/out-of-order messages fail closed. Catalog relays accumulate same-host
  monotonic age, not PC-minus-Jetson timestamp differences. These indication/
  selection watchdogs do not qualify cross-host control timing. Agent restart
  persists Operator mode but not lock IDs. Review also found an initial-authority
  gap: both configured selectors now withhold selection until the first policy
  message rather than briefly assuming Planner. Deterministic tests cover this.
- Source verification: final Windows-compatible suite **647 passed, 13 skipped,
  3 deselected, 12 subtests** in 34.57s. Same four GI-dependent streamer modules
  excluded as earlier; the three exclusions remain the Windows stale-PID check,
  external person mesh and external low-range fit artifact. Linux PC initial
  integration **70 passed** includes all four streamer modules. Final focused
  PC and Jetson suites **57 passed each**; Pi **21 unittest cases** passed with
  actual menu/cairo imports and fake GPIO. Runtime configuration checks passed;
  camera controller explicitly remains shadow/motor_authority=false.
- Before deployment, checked existing owners and all actual physical/HIL units
  inactive; no duplicate service/test runtime started. Deployed reversible
  uncommitted snapshots on all hosts at
  `~/Desktop/project/IDCS-trials/target-20261006-01`, base `57a54ef`. Initial
  source archive SHA256
  `741d0df32e9298524ba3490b651450004d2919b884ead248fa85cbef0346e245`;
  retained startup/verifier patch SHA256
  `081aac3031964e6ad9aef1095a243ffc2d1d190e589145122d1f9cba8b8af97d`.
  Verified identical digests before extraction. Scoped installer backs up units
  and changes only approved software source paths/options; no motor units
  installed/started/stopped. Tagged checkouts remain unchanged: PC deploy-62,
  Jetson/Pi deploy-74. Updated source contracts require coordinated consumers,
  not a Pi-only rollout; the inactive physical bridge is not qualified here.
- Initial source switch failed: tracked scene assets prevented the installer
  from creating its whole-assets symlink, leaving the external YOLO model link
  absent. DeepStream attempted engine fallback and automatically restarted;
  transition recovery also failed. Linked only existing runtime
  `assets/models/yolo` into the trial and fixed the external installer. Preflight
  then verified all GPU elements, parser dependencies and engine deserialization.
  Engine digest `9df92a1175b18e76f3ffb105e86590b32499a64ef4068b371a39558bfc155d27`.
  No CUDA reinstall/model rebuild. Verifier also needed to await the current
  set_mode ACK before evaluating an old failure message; it is corrected.
  Preserve the failed reports rather than claiming every attempt passed.
- Controlled live trial used OpenGL two-drone scene
  `configs/sim/selection_trial.yaml`, ideal stable substitute and 100ms
  configured truth delay. Real Pi navigator/menu/client with synthetic joystick
  deflections (no physical GPIO injection) confirmed target 2 with exact session.
  Preview/cancel sent zero commands. Read-only PC sampling in 5s: **251/251**
  controller samples tracked #2, 259 truth and 292 pose samples; pan changed
  -0.217245 to -0.241255 rad. Agent catalog reported applied operator_lock #2.
  This proves command/selection/controller/pose integration, not detector quality,
  real motor performance or physical joystick wiring.
- Removed the temporary scene override and restarted only existing software
  streamer/controller owners. Operator loss held no selection despite remaining
  target #1: **249/249** controller samples idle_return/no track in 5s, no
  planner fallback. Explicit Use planner restored #1: **250/250** tracking.
  Repeated with final startup code, locking #1 itself: **150/150** tracking in
  3s; restarted streamer, with a new session containing numeric #1 again.
  Old lock was not rebound: **250/250** idle_return/no track, 278 truth and
  298 pose samples in 5s. Explicit Planner then restored **150/150** tracking.
  Existing coast/idle-return policies remain allowed; loss is not claimed as
  immediate no-motion. Default fast-target scene has been restored.
- Actual menu/source verification passed: Sim/Camera roundtrip 14.066s/219
  unique frames and 11.914s/202 frames; final corrected Sim startup 16.219s/203
  frames and Camera restoration **12.490s/206 frames**, with fresh encoded return
  readiness, expected source clock domain, and no detector-presence dependency.
  Final mode Camera, selection Planner. Final active owners, all NRestarts=0:
  PC mode-agent 919643, camera UI 930423; Jetson operator 946430, camera 951102,
  shadow controller 951121; Pi GPIO 47368, display 47388. Sim/swarm/RTP video
  sources now inactive. HIL/physical bridge/serial/live controller still inactive
  with PID0; existing Jetson recorder PID206989 preserved throughout. Initial
  missing-model automatic restarts are historical, not erased by final counters.
- Reports, rollback backups, final installed unit copies and provenance:
  each trial `.safety-deployment/`; local copies outside repo at
  `C:/Users/Lab412/idcs-dev/target-picker-20261006-reports/{pc,jetson,pi}/`.
  New retained repo tools: `tools.verify_target_picker`,
  `tools.sample_sim_selection`; invoke with `python -m` from repo root.
  External `install_target_snapshot.py`/base helper, scene-restoration helper and
  provenance capture are outside repo; installer also retained remotely.
  Rollback: matching host/snapshot installer `--rollback` restores backed-up
  units/daemon-reloads only; separately restart only permitted affected software
  services. Keep old menu/safety snapshots for rollback and the active target
  snapshot while referenced. Documentation/handover updated; new files tracked
  with intent-to-add. No commit/tag/push requested or performed.
- Remaining boundary: physical joystick/GPIO exercise and real gimbal selection
  are bench gates under the repaired-wiring/all-RS485-replies prohibition.
  Simulator ground-truth control selection is deliberately distinct from
  learned NvDCF identities; visual matching is not detector acceptance evidence.

### 2026-10-06 — Target-picker commit authorized; detector-independent tracking inquiry

- User requests committing the implemented and simulation-tested console
  Planner/Operator picker. Commit scope is the source, deterministic tests,
  controlled scenario/verifiers and deployment evidence above. No push, tag,
  further deployment, service restart or motor command is authorized here.
  Prior verification remains 647 local passes, Linux integration and retained
  actual simulator controller/pose acceptance; pre-commit diff check passed.
- User also asks whether selecting/tracking without YOLO is achievable. This
  is a feasibility inquiry, not implementation authority. Current picker chooses
  existing source-scoped tracks; it does not initialize a camera visual tracker
  from an arbitrary operator rectangle. A future operator-seeded visual tracker
  can publish the same timestamped V2 track/selection contract without detector
  recognition. It needs frame-bound ROI initialization, tracking-quality/loss
  gates and explicit reacquisition; no silent YOLO handover. No such feature was
  added by this commit, and simulator ground truth is not proof of image tracking.

### 2026-10-07 — Detector-independent VPI visual lock: engine built, pixel replay tested; live integration gated

- User authorizes building/testing DCF combined with feature tracking. Source base
  is `3022c88`, initially clean; this work remains uncommitted. No commit, tag or
  push requested. Read AGENTS and controlled verification policy. Existing wiring
  prohibition remains: no physical/HIL/serial/bridge/live-controller command,
  restart or test. Checked test/service owners before runs; no duplicate tracking
  owner started. No production service configuration changed.
- Added `jetson/visual_lock` with an original C++ C ABI and ctypes backend using
  installed NVIDIA **VPI 4.1.3 CUDA DCF, Harris and forward/backward PyrLK**. Not
  DeepStream NvDCF or an OpenCV tracker. One target, one stream, at most 64 points,
  a 24x24 response map, bounded fitting and no internal work queue. Host RGBA is
  the verified replay interface; CUDA/EGL wrappers are explicitly experimental.
  CUDA kernels do actual pixel tracking: no YOLO or simulator truth enters them.
- Fusion estimates similarity/scale from robust feature flow and requires
  forward/backward, spatial-support, PSR and DCF-centre agreement. Acquiring needs
  3 consecutive good frames; uncertain immediately suppresses selection/template
  learning, 3 rejects latch lost, and recovery from lost requires a fresh explicit
  seed. Source/session/clock/geometry changes, replayed frames and >150ms source
  gaps latch loss. `session.py` checks identity before GPU work, closes resources
  on faults and suppresses accepted output if native commit fails. Strict V2
  outputs contain class `visual`, no raw detection and no fabricated size/depth.
  Selection names the current observation frame, not the initial seed frame.
  Source and observation timestamps keep separate named clocks; no remote-clock
  subtraction or timing-bound assumption is introduced.
- Fixed an actual asynchronous SDK boundary error discovered by the first GPU
  replay: reverse LK submission consumed the forward output before its host-side
  array size/data was ready. A producer synchronization fixes zero feature output.
  A later attempt to extract Harris corners from the resized DCF patch failed
  scale tracking; replaced it with an unscaled GPU ROI image view. This also
  prevents full-frame background corners from starving the target. ROI size is
  fixed from the seed (~1.5x growth); exceeding it requires a new seed. Retained
  failed runs (`results-01`, `results-03`) rather than counting them as passes.
  Vectorized bounded RANSAC reduces Python overhead; no quality gate was weakened
  to make the drone pass. Template learning only follows accepted tracking.
- CMake Release build with `-Wall -Wextra -Werror` passed on Jetson. Final pure
  tests: 30 local cases pass; Jetson **32 pass / 1 explicitly skipped** includes
  real CUDA kernel/host-wrapper, feature-flow, resource/proposal lifetime and
  native validation tests. The skip is the separately requested experimental
  CUDA-pointer interop gate, not NVIDIA kernel validation. Windows native tests
  skip without `IDCS_VPI_LIBRARY`; they do not claim GPU coverage.
  Final Windows-compatible regression: **677 passed, 16 skipped, 3 deselected,
  12 subtests** in 37.23s. Same four GI streamer modules excluded; unchanged
  environment deselections are optional trimesh mesh loading, POSIX PID probing
  on Windows, and the missing historical fit artifact. An initial unfiltered
  run confirmed exactly those three known failures (677 passes), not new feature
  regressions. Final `git diff --check` passed.
- Final controlled GPU pixel replay (`results-final`): seed 736, 6 x 120 frames,
  640x360, fixture source cadence 60fps. Translation, gradual scale and an
  approaching/overlapping differently textured distractor each retain **117/117**
  post-acquisition visible frames. Centre error p95: **0.0105 / 0.2465 / 0.0097 px**.
  Disappearance and 12-frame occlusion produce **zero selected absent frames**;
  loss remains latched after target reappearance. Textureless seed never selects.
  Full verifier acceptance passes. Processing median about **20.0–20.3ms**, p95
  about **28.5–29.0ms** on positive cases, under the existing camera GPU workload.
  These are processing costs in offline replay, not live end-to-end latency or
  sustained 60Hz acceptance. Current cadence does not qualify 60Hz integration.
- Actual renderer evidence: separate bounded PC tool records **180 OpenGL mesh
  frames at 1280x720/60fps**, using `configs/sim/v2_scene.yaml`, stationary ideal
  camera and no controller/streamer. Confirmed NVIDIA GTX1080Ti OpenGL, no CPU
  fallback. A tall simulator billboard truth rectangle initially tracks then
  loses feature spread (16/177 selected frames); it is not a good operator ROI
  for the drone's actual roughly 37x18px silhouette. A tight pixel-observed seed
  `(567,268,38,26)` (provided once only) tracks **177/177** post-acquisition frames.
  Against the separate scene-centre oracle: median **1.299px**, p95 **2.322px**;
  final processing median **26.804ms**, p95 **39.391ms**. This demonstrates actual
  moving rendered-pixel tracking, not detector performance, live UI operation,
  representative real-camera quality or image-driven closed-loop camera motion.
  Both good/bad seed runs remain retained; ROI suitability matters.
- **Interop gate failed, no exit-status masking:** CUDA-pointer tracking assertions
  pass but the process aborts on normal shutdown (`free`/double-free corruption).
  Isolated CUDA-only allocation/free exits cleanly. A minimal **tracker-free**
  reproducer creates a VPI context, allocates/frees 4096 CUDA bytes and explicitly
  destroys the context; all API statuses are zero but normal process-global exit
  still aborts. GDB trace enters NVIDIA EGL/compiler finalizers, including
  `libnvidia-gpucomp.so.595.78` and `libEGL_nvidia.so.0`, after test completion.
  Thus this reproduced composition/teardown problem does not require our C++
  tracker. Exact driver defect is not yet diagnosed. Installed SDK sample 21
  already contains an `_Exit` workaround for this same finalizer class; we did
  **not** adopt it. Explicit test opts `IDCS_VPI_CUDA_INTEROP=1` and backend
  `allow_experimental_gpu_interop=True` retain the failing boundary without
  advertising it as production-ready. No driver/package/reboot/device-reset
  mutation performed. `tools.probe_vpi_cuda_interop` retains the minimal reproducer.
- Retained source/test tools: `tools.verify_visual_lock` (bounded fixtures or
  explicit-seed replay, V2 JSONL/metrics/PNGs), `tools.render_visual_lock_fixture`
  (actual OpenGL lossless pixels + labels), the interop reproducer, pure and
  optional real-native tests, and `docs/visual_lock.md` with exact build commands,
  limits and handoff. New files are intent-to-add tracked; generated video,
  library/builds, source archive and reports stay **outside the source repo**.
- Jetson artifacts: `~/Desktop/project/IDCS-trials/visual-lock-20261007/`, final
  `results-final/`, `opengl-final/`; earlier experiments retained. Final code-only
  source archive SHA256
  `9a4edf5bf504c94cfcc6b58f7487b63589415b7c2b813e80e35626f8752b2791`;
  compiled library SHA256
  `8b3465cff9942f2fc296c96ada0c352733b0b9db057bb54f58c36beefd650147`.
  Input FFV1 SHA256
  `ed94ffa62b6d28b7791a021172b710676a1579107682e7821381bd3837dd52b3`;
  decoded pixel digest matches the PC renderer record
  `b1b752c03b4999dd64c0b26e98d6d2bb0a75b22a81ec3f26cb15692c15f4d03d`.
  Gates digest `9937bf3848f58ee8714822ef32136b1a3362678fe0db5aa75a100ed49756cdbd`.
  Reports contain seeds, versions, boxes, gates, hashes and named timestamp
  domains. PC original fixture: `~/Desktop/project/IDCS-trials/visual-lock-opengl-20261007/`;
  only the standalone fixture tool was copied into the active trial's tools
  directory to reuse its unchanged renderer/assets, not service entry code.
  Local report copies: `C:/Users/Lab412/idcs-dev/visual-lock-reports/`; source
  archive/clip/debug probes also outside repo under `idcs-dev`.
- Final service check: Jetson production camera remains active PID951102,
  NRestarts0; HIL, physical bridge, serial and live controller remain inactive.
  No retained verifier/probe process remains. No changes to active Camera/Planner
  mode, recorder, Pi GPIO/display, existing target picker or production units.
- **Not complete as a live console feature:** resolve/qualify the SDK interop
  teardown first, then bounded NVMM/EGL frame ownership and displayed-frame ROI
  cache/alignment, Pi joystick rectangle controls/confirm/release and quality
  overlay, visual observation selection authority, and route image-derived V2
  into the stable simulator controller without ground-truth fallback. Measure
  live cadence and stale/drop/clock watchdogs before software closed-loop acceptance.
  Hardware remains prohibited and no simulation will qualify real motor tuning.

### 2026-10-07 — Visual-lock service A/B, explicit EGL fix and standalone interop acceptance

- User asks to stop active services, retest, fix the crash and complete validation.
  Read current AGENTS/verification policy. Physical wiring prohibition is unchanged:
  no motor/HIL/bridge/serial command, restart, device reset, homing or actuation.
  Checked process owners and ran final gates serially. One early minimal probe
  overlapped the tail of the first replay; it is not isolation evidence. Later
  serial service-off matrix cases independently reproduce the same abort. No
  isolated test owner remains; coexistence tests below intentionally run beside
  the known production GPU owner.
  No commit, tag, push, runtime unit/config rollout or package change requested.
- Paused only the four previously active Jetson software units:
  `idcs-deepstream-camera`, `idcs-controller-camera` (shadow-only),
  `idcs-operator-agent` and `idcs-recorder`. Verified MainPID 0/inactive.
  Left Argus, SSH/RustDesk, PC display/mode agent and Pi protective GPIO/display
  intact. Unloaded tegrastats shows GR3D 0%, mostly idle CPUs, RAM ~2162/7546MiB.
  Stopping unrelated connectivity or protective services was unnecessary.
- Same library, input/gate hashes and scoring with services off:
  six 640x360 fixtures pass; positive-case processing medians **7.10–7.52ms**, p95
  **7.34–8.19ms**, versus previous ~20ms/~29ms. Actual 1280x720 OpenGL drone
  host-wrapper replay is **9.794ms median / 14.112ms p95**, versus previous
  **26.804 / 39.391ms** under the camera workload. Accuracy unchanged: 177/177
  post-acquisition visible frames selected, median centre error 1.299px/p95 2.322px.
  Thus service contention explains much of processing cost, not tracker quality.
  Reports `services-off-fixtures/` and `services-off-opengl/` retain this direct A/B.
- Crash independently remains with services off: tracker-free CUDA allocation/free
  + VPI context create/destroy reports successful API cleanup, then aborts in normal
  NVIDIA EGL/compiler finalization. Separate bounded cases try restricted CPU/CUDA
  VPI context, CUDA-before-VPI ordering, EGL library preload and NVIDIA/core library
  preload. These abort or time out; none is counted as accepted. Retained matrix
  `shutdown-matrix.json` and external `probe_vpi_matrix.py` include failures.
- **Working fix is actual early EGL initialization**, not library preload or
  finalizer bypass. `eglGetDisplay` + `eglInitialize` before CUDA/VPI, proper VPI/
  allocation cleanup followed by `eglTerminate`, exits normally. An early-init/
  immediate-terminate diagnostic also exits normally, supporting an initialization/
  finalizer-order problem; exact proprietary driver internals are not claimed fixed.
  NVIDIA's official raw-pointer sample now documents the same finalizer class and
  uses `_Exit`: https://docs.nvidia.com/vpi/sample_wrap_raw_ptr.html . We do NOT use
  that bypass. This is not evidence that active services caused the abort or that
  CUDA/JetPack is missing; VPI/CUDA kernels and both memory-input paths work.
- Added explicit `jetson.visual_lock.egl_lifetime.StandaloneEGL`: fresh standalone
  process only, NVIDIA-vendor check, initialize before GPU use, terminate after all
  GPU resources, single owner/thread and fail-closed API handling. No implicit
  `atexit` trick, device reset or skipped finalizers. Pure tests cover init/vendor/
  termination failure, exception cleanup, nested owner and cross-thread rejection.
  It must NOT be inserted as a second display owner into an existing DeepStream
  process. That process's real pipeline must own and qualify shared EGL lifetime.
- Added optional CMake `IDCS_BUILD_TEST_SURFACE=ON` target: bounded **test-only**
  native NVMM RGBA uploader, one surface, EGLImage mapping, correct `numFilled`,
  wrapper-before-unmap/free ordering and checked release. Fixed initial uploader
  failure caused by missing filled-buffer count; did not relax tracker quality.
  `tools.visual_lock_replay_gpu` owns one CUDA allocation or NVMM surface, uploads
  explicit replay pixels, rejects overwriting a pending proposal, and destroys VPI
  wrappers before freeing/unmapping input. This is not a production CPU readback
  solution or a live GstBuffer frame-cache implementation.
- `tools.verify_vpi_process_lifecycle` starts bounded child processes, checks their
  **actual exit code after normal finalization**, and writes provenance/reports.
  Final unloaded gate: minimal probe status 0 plus **five children, 35 tests each,
  all status 0**. Each child includes ten CUDA and ten NVMM/EGL tracker lifecycle
  repetitions with flow, commit/discard and pending-input retention assertions.
  After restoring services, minimal probe plus **three children, 35 tests each**
  also exit normally (no stderr corruption). Reports `lifecycle-final.json` and
  `lifecycle-services-on.json`; no assertion-pass/abort is accepted. Earlier
  exploratory five runs of 33 tests also exited cleanly with early EGL init.
- Paced EGL six-fixture pixel replay (`egl-fixtures-final/`) passes translation,
  scale, distractor, loss/occlusion latch and textureless rejection; zero selected
  absent frames. GPU wrappers use actual CUDA DCF/Harris/LK, no learned detection
  or post-initialization truth feedback. Gates/pixels/errors remain unchanged.
  Initial streaming FFV1 OpenGL replays are retained as `egl-opengl-final/` and
  `cuda-opengl-final/`: tracking passes, but decode/PNG/provenance overhead causes
  schedule debt. They are NOT cadence qualification and their failures are not
  removed or folded into the later ready-frame result.
- Improved the verification boundary: optional `--preload` caps test input at
  512MiB/600 frames, single-threaded OpenCV conversion, input hash computed before
  pacing, PNG output deferred, and cadence begins after seed allocation. No
  production frame, source rate or timeout setting changes. `processing_ms`
  includes replay upload + VPI/fusion/commit/V2; `frame_work_ms` additionally
  includes colour conversion; neither includes file decode, annotation, network
  or display. Source timestamps remain fixture-domain; these are NOT camera
  timing/clock-bound evidence. Pure tests cover cache bounds/contents and GPU
  owner/dimension checks before library loading/allocation.
- **Ready-frame 60Hz component acceptance** on the same 180-frame OpenGL clip:
  CUDA processing median/p95 **8.285 / 10.115ms**, full frame-work p95 **10.447ms**;
  NVMM/EGL **11.160 / 12.286ms**, full frame-work p95 **12.652ms**. Both have zero
  measured frame-work overruns over 16.67ms, start-lateness p95 ~0.062ms,
  177/177 selected frames and unchanged p95 centre error 2.322px. Retained as
  `cuda-opengl-paced-preloaded/` and `egl-opengl-paced-preloaded/`. Short standalone
  component evidence, not sustained full UI/transport/controller qualification or
  representative real-camera target-quality acceptance.
- Restored original four software units, then deliberately tested coexistence:
  `egl-opengl-services-on/` retains 177/177 tracking but processing **27.159ms
  median / 32.243ms p95**, frame-work p95 32.677ms and **173/177** frame-work
  periods over 16.67ms. Normal exit still passes. A live visual-lock mode should
  replace the detector/NvDCF workload, not silently add another full GPU pipeline.
  Current concurrent workload is NOT accepted for 60Hz. No active mode changed.
- Final Jetson focused regression: **48 passed**, including all pure, owner/cache
  and real-native CUDA/NVMM/EGL tests, normal status 0. Final Windows-compatible
  full regression: **690 passed / 18 skipped / 3 deselected / 12 subtests**, 34.73s.
  Same four GI streamer modules excluded; same existing optional trimesh, POSIX
  PID-on-Windows and missing historical fit-artifact deselections. Windows native
  skips remain honest hardware coverage exclusions. `git diff --check` passed.
- All artifacts stay outside repo, under Jetson
  `~/Desktop/project/IDCS-trials/visual-lock-20261007/` and local
  `C:/Users/Lab412/idcs-dev/visual-lock-reports/`. Incremental source archives and
  failed probes remain retained. Final code-only snapshot `source-egl-qualified.tar`
  SHA256 **a1dda5c03df5202713401f766ee7e3fc548f05c5298dce485d9d9a5d36e153ef**;
  earlier lifecycle snapshot `source-egl-final.tar`
  **5f77c7c133b22a095adaf0a6ac200fc0c9b471a7d9395b88c0faee6d5e5a6f1b**.
  Native tracking library remains
  **8b3465cff9942f2fc296c96ada0c352733b0b9db057bb54f58c36beefd650147**;
  test-surface library
  **aa829ef591faa84752d498cf191fc6152cc80fb208df15408b8d722d14275597**.
  Input/gate digests match previous entry. Ready-frame reports predate only final
  replay dimension guard/docs/pure-test additions; final snapshot passes native
  regression and service-loaded replay. New sources are intent-to-add tracked.
- Final restore check: camera PID1003171, shadow camera controller PID1003203,
  operator PID1003225, recorder PID1003181 active, NRestarts 0. Camera frame count
  increases, ~59.68fps input/~29.79fps return after test release. Physical
  controller, bridge, serial and HIL target remain inactive; no test owner remains.
  PC/Pi and tagged runtimes unchanged. New engine is **not deployed as a console
  mode**: live pipeline-owned EGL/frame lifetime, exact displayed-frame ROI cache,
  Pi rectangle controls/quality overlays, exclusive visual selection authority and
  actual image-derived V2 simulator control/long live cadence still need integration
  qualification. Standalone SDK teardown is no longer the blocking gate.

### 2026-10-07 — Control-free live VPI visual lock and return-feed viewing trial

- User requests a live test and visible return feed. Base commit **993ba89**;
  changes below are uncommitted. Read AGENTS and the verification strategy,
  checked owners before starting each isolated trial. Physical wiring prohibition
  unchanged: no motor/HIL/bridge/serial command or activation, no homing, no GPIO
  changes. This tests live perception/transport/display only, not camera-motion
  closed loop, hardware or the unfinished console ROI/menu workflow.
- Added optional native live-surface helper: one referenced GstBuffer, one filled
  1280x720 RGBA Jetson NvBufSurface, checked EGL mapping/unmapping. No CPU pixel
  readback or queued host frames. Tracker ABI **2** adds `vl_release_input`; after
  synchronized seed/commit/discard, destroy the VPI input wrapper before the
  helper unmaps an owned EGLImage and releases the GstBuffer. Internal grayscale/
  pyramids own their pixels. Native pending-release rejection and input reuse
  are tested; existing standalone CUDA/NVMM lifetime tests still exit normally.
- New `jetson.visual_lock.live_trial` is a separate fresh EGL-owning process:
  actual PC OpenGL mesh -> NVENC H264/RTP96 -> exact SSRC/timestamp/decoded-PTS
  source identity join -> CUDA DCF/Harris/forward-backward LK -> strict V2 -> GPU
  OSD -> H264/RTP97 mirrored to the existing PC and Pi viewers. No YOLO, NvDCF,
  simulator-truth subscriber, controller, parallax/depth fabrication or actuator.
  Camera pose stays stationary while the target moves. Green is accepted visual
  lock, cyan is feature support; the OSD explicitly says NO YOLO / CONTROL OFF.
  Return stays 1280x720 with a 30fps target, not a 60fps return.
- `tools.run_visual_lock_trial_guard` records/restores only previously active
  scoped software units. Jetson pauses operator, shadow camera controller and
  camera GPU runtime; PC pauses only its mode agent. Recorder, PC return UI and
  Pi protective GPIO/display stay active. Physical-stack checks are read-only.
  Per-host flock covers startup/restoration; a video-owner scan refuses duplicate
  children. Transient units bound wall time across SSH interruptions. No permanent
  service/config/tagged-runtime rollout, driver change, reboot or finalizer bypass.
- Startup failures are retained, not counted as passes. Canary 01 exposed an
  unnecessary production-module import dependency; live helper now imports only
  its actual transport/metadata dependencies. Canary 02 seeded before an actual
  **2.415s source startup gap**, so the unchanged 150ms gate latched lost. Canaries
  03/04/06 exposed fixed-rectangle/first-decoded-frame position mismatch. Canary 05
  acquired 13 seed features, but per-instance payload allocation took **165.6ms**,
  skipped nine source frames and tripped the gap gate. Process-global kernel
  warmup alone did not solve per-instance allocation latency.
- Receiver readiness is now explicit (`ready.json`). On the streaming owner,
  warm NVMM/CUDA using a discarded floor patch (never published as a selection),
  allocate the actual target backend **before** its seed clock, then wait for eight
  consecutive source intervals <=50ms before the one explicit target seed.
  Seed work fell to roughly **8-12ms**; all quality/gap gates remain unchanged.
  Lost still requires an explicit fresh seed, never automatic fallback/reseeding.
- Canary 07 was a harness/config error: repeating `--config-extra` replaced the
  first occurrence and omitted v2_scene, changing the camera/scene. Not accepted
  as the intended scenario. Correct syntax is one comma-separated overlay list.
  Canary 08 used the unchanged small-drone camera/mesh plus slow motion: **581**
  accepted observations, then seven reliable features and three consecutive
  rejections latched loss. Return/cleanup passed, but sustained tracking failed.
  Its original exit status zero only established initial acquisition/normal exit;
  the final verifier now separately requires >=95% selected updates and **zero
  lost frames** for sustained tracking. Do not treat canary 08 as that acceptance.
- Added explicit test-only `configs/sim/visual_lock_trial.yaml`: preserves the
  0.35m drone mesh, orientation and calibrated camera projection, uses closer
  range **1.5-1.9m**, path x0.3-0.6m/y1.24m, speed0.05m/s, accel0.1/decel0.14.
  No production scene changed. This larger pixel footprint isolates live GPU/
  transport/return from the unfinished exact displayed-frame ROI workflow.
  One operator-equivalent trial seed is **(547,255,74,46)**; no truth after seed.
- Canary 09: 60-second receiver wall window, **2022 verified/decoded**, nine
  startup waits, three acquiring frames, **2010/2010 selected**, no uncertainty/
  loss, 1229 encoded returns. Selected span **40.778s**, observation rate **49.267Hz**;
  session processing median/p95 **11.702/12.737ms**. All identity joins correct.
  Native/EGL and service-guard exit status zero, original software units restored.
  PC decoded counts increased; Pi actual display logs **28.1-29.4fps**, V2 polling
  ~20Hz. Return sample was decoded and visually inspected: drone, green lock and
  cyan points present, clean OSD, no YOLO. This is not labeled localization-error
  acceptance or general small-target/real-camera qualification.
- Canary 10 exposed an orchestration timing error: the 45-second receiver
  expired before the delayed sender started; zero input and failure status were
  correctly retained, normal cleanup/restoration passed. Added pure-tested
  `LiveDeadline`: requested duration starts at **first verified input**, with a
  separate default **60s source-startup timeout**. Source timestamps remain actual
  PC monotonic, observation timestamps Jetson monotonic; no cross-host clock
  subtraction or guessed video latency is introduced.
- Final canary 11: **30.077s live input**, 1468 decoded, **1466 exact verified**
  joins; two missing-header frames withheld, never guessed. Nine startup waits,
  three acquiring frames, **1454/1454 selected**, no uncertain/lost frames, 889
  encoded returns. Selected span **29.383s**, **49.450Hz** observations. Session
  processing median/p95 **11.903/12.951ms**; NVMM borrow + tracking + publication
  frame-work p95 **13.243ms**, excluding OSD/encode/network/display. Warmup281.7ms
  and actual payload allocation148.1ms occur before seed. Both children exit
  normally with status0; guard restore records all successful. No `_Exit`, leaked
  retained pipeline or duplicate owner. Full live **60Hz is not qualified**;
  latest-only decoder drops are visible and end-to-end performance profiling,
  small-footprint feature retention/scale behavior and exact ROI seeding remain.
- Final focused Jetson regression **58 passed**, including real CUDA/NVMM/EGL,
  normal status0; local focused **53 passed**. Windows-compatible full suite
  **700 passed / 18 skipped / 3 deselected / 12 subtests**, with the same documented
  four GI streamer exclusions and historical optional mesh/POSIX/artifact cases.
  New source/test/config files are intent-to-add tracked. No commit/push requested.
- Artifacts stay outside repo: Jetson
  `~/Desktop/project/IDCS-trials/visual-lock-live-20261007/` (canaries01-11 including
  retained failures, build-live and guard status/logs); PC
  `~/Desktop/project/IDCS-trials/visual-lock-live-canary-*`. Original active source
  snapshot stays `target-20261006-01`; tagged runtimes unchanged. Local reports and
  actual decoded return reference are under
  `C:/Users/Lab412/idcs-dev/visual-lock-reports/`, notably `live-canary09/`,
  `live-canary11/`, `live-return-reference.png`. Code-only final archive
  `source-live-final-v2.tar` SHA256
  **ad9131e8e1cd559f1ef3699d7da59efaaa851dc41833dd57071a3989f0f89147**;
  previous final-without-active-video-timer archive28b0fb678224 retained.
  ABI2 tracking SO SHA256
  **275c674497596ad0e15f3cd0ce4e5c3cd2b2aabe6c7d40f59959eb6d4df25cd6**;
  live helper SO **d6bdecb2fc73220fcd881fe9cb0076025069e26e3bf3dd407a49f0913fc6aed2**.
  Source config digest **90b6a6998670333f193722fc8189bbac3007e32a9d1aa683f8769c3c245778de**;
  v2 scene SHA959cecca7b7ce26bc078a37564c1acd3c1df09b7e52cd760bf614aeadbaabc40,
  close overlay SHAd8fb8f624637991198d6e99f11c348024e6b7d48d05a4559b2e86ddcff567447.
  Exact resolved source/version/config provenance is retained in PC guard logs.
- **Viewing window left active at handoff:** Jetson transient
  `idcs-vpi-live-view.service` (MainPID1147927), output `view-01/` and
  `view-01-guard/`; PC user transient `idcs-vpi-live-source-view.service`
  (MainPID1408989), guard output `IDCS-trials/visual-lock-live-view-01/`.
  Receiver is bounded to **900s from first verified input**, sender910s, both
  RuntimeMaxSec1030/TimeoutStopSec40; guards restore the prior camera/shadow/
  operator/mode-agent software units on exit. This is a viewing window, not
  a completed 15-minute endurance result. At the SSH check: **2160 exact
  verified frames, 2148 selected, zero lost/uncertain, 1293 encoded returns**.
  PC UI PID930423 reports increasing decoded frames, tracks1/selected1 and the
  existing HUD elements active; its local FPS diagnostic differs from actual
  decoded cadence, so do not use it as a calibrated return-rate measurement.
  Pi actual video logs28.8-30.2fps, perception~20Hz, protective GPIO/display
  active. All four physical/HIL units remain inactive. No additional test/GPU
  owner may start while these transient trials are active. The production Pi
  ROI/menu activation and software motion controller are still not integrated.
- **Extended view failed after the initial handoff check:** later `view-01`
  health reports5640 verified, **3248 selected**, two uncertain and2378 lost
  frames. Initial selection lasted roughly66 seconds, then reliable forward/
  backward feature support fell to **seven** for three consecutive rejections.
  Lost remains latched; no seed/fallback was fabricated. PSR remained29-32, so
  appearance confidence alone cannot override the failed feature-support gate.
  Final retained box was (560.918,284.088,39.522,24.568), substantially smaller
  than the initial74x46 rectangle. Scale/feature-refresh accumulation is an
  investigation lead, not yet a proven sole cause. **The long run is NOT sustained
  tracking acceptance**; short canary09/11 passes apply only to their measured
  windows. Video stays live for viewing, with truthful LOST OSD and empty V2
  selection. Fix/qualify long-run scale and feature retention before advertising
  this mode as operational; do not hide it by auto-reseeding or lowering gates.

### 2026-10-07 — Visual-lock reliability rework (validated for the tested cases)

- No motor/HIL/serial command, GPIO change, production unit rewrite or tagged
  rollout. Checked existing software owners before each GPU test; exclusive
  guards pause/restore only the prior camera/shadow/operator or PC mode-agent
  software services. Pi display/protective GPIO, PC return viewer, recorder and
  remote access remain active. All physical/HIL units remain inactive.
- Added whole-AU bounded **unannotated pre-decoder H264** capture with per-AU
  SHA256/offset/index/PTS. Live records now retain exact decoded PTS and explicit
  seed identity. Replay uses the original source identities/timestamps and ONLY
  the exact processed frames, not every source frame or annotated return pixels.
  Captures are artifacts outside repo. A replay starting on pre-IDR P pictures
  stalled NVDEC; start at the first captured IDR, retain captured SPS/PPS, set
  delta-unit flags and require the seed after that IDR. Earlier failed/stalled
  harness attempts are retained, not acceptance evidence. Final replay restores
  normal software services and exits normally; no hidden finalizer workaround.
- Frozen ABI2, 120s baseline: 6,704 tracker frames, **2,070 selected**, two
  uncertain, 4,629 lost; failure **41.66284s** after seed. Recorded ROI shrank
  from 74x46 to approximately 37x23. Exact NVDEC replay reproduces **all 6,704
  frame IDs/states and every box component with zero difference**, including
  the same first-loss frame. Input SHA256
  `da8822a4c04962660a8a5b4c30cd905cfee0f49b57cbb32644cce44b1f2ac29f`.
- ABI3 preserves validated feature identities, selectively replenishes corners,
  and uses persistent coordinate references instead of compounded per-frame
  scale. Separate geometry confidence freezes box size/template learning when
  uncertain. Pure + actual CUDA/NVMM/EGL tests **71 passed**; six deterministic
  GPU fixtures pass (translation/scale/distractor coverage100%, scale centre
  p95 **0.153px**, no selected absent frames). Identical baseline replay improves
  to **6,701/6,701 selected**, no uncertain/lost across the entire120s capture.
- **ABI3 is NOT accepted:** a subsequent180s control-free live trial loses at
  about150s, despite successful early retention. Independent scene-centre scoring
  gives coverage **81.07%**, seed-relative error p95 **7.272px**, peak **8.133px**.
  The seed offset is reported separately, not silently subtracted to claim true
  target centring. Scale confidence often fails while feature geometry contracts,
  consistent with accumulated adjacent LK drift/coalescence. Keeping state alive
  alone is not localization evidence. Original services were restored normally.
- Added opt-in simulator-only `pc.streamer --dump-truth JSONL`: bounded identity-
  checked projection records, no extra video copy, no truth publication or
  tracking/control feedback. Offline scorer joins exact source frame/time,
  reports raw projected-centre error plus drift of the original ROI point;
  acceptance is coverage>=95%, seed-relative p95<=3px, peak<=8px. These are scene
  projection scores, not labeled mesh-mask IoU or real-camera qualification.
- ABI4 implementation now adds an **immutable seed-image pyramid and independent
  forward/backward reference LK**. Adjacent flow remains quality-gated; trusted
  reference estimates position/scale without an indefinite chain of updates.
  When reference geometry is unavailable, DCF anchors position rather than
  integrating LK indefinitely. Spatially coalesced retained features are removed;
  accepted-position replenishment does not reset identity or learn a new template.
  Native/fixture/replay and the bounded live cases below now pass; this is not
  broad operational acceptance or production console activation.
- Artifacts: Jetson `IDCS-trials/visual-lock-reliability-20261007` (frozen ABI2),
  `visual-lock-reliability-v3-20261007` (ABI3 fixtures/replay/live01),
  `visual-lock-reliability-v4-20261007` (new isolated ABI4 source/build). PC
  `IDCS-trials/visual-lock-reliability-pc-20261007` preserves tested renderer/config
  and adds truth-only instrumentation; the active PC streamer source differs only
  by that opt-in instrumentation. Local retained evidence is under
  `C:/Users/Lab412/idcs-dev/visual-lock-reports/reliability-*`.
  New source/tests are intent-to-add tracked. No commit/push requested.
- ABI4 validation update: **82 focused Jetson tests pass**, including real
  CUDA/NVMM/EGL reference-image lifetime, commit/discard and normal finalization;
  six deterministic GPU fixtures pass; Windows-compatible regression **723
  passed /19 skipped /3 deselected /12 subtests** with existing four GI-streamer
  exclusions. The new reference comparison measures zero adjacent flow on a
  stationary second image while still measuring (2,1) from the original seed,
  proving that the image reference was not silently replaced.
- Complete replay of ABI3's180s failure: **9,206/9,206 selected**, no rejection or
  loss; seed-relative position p95 **0.57265px**, peak **0.94644px** versus ABI3's
  7.272/8.133px. Raw projected-centre p95 **4.581px** remains reported because the
  initial seed offset was (2.328,-3.766)px. Tracker receives only images/one seed;
  the truth log is joined afterwards by exact source identity/time. Input SHA256
  `d26d4fb18b6ee4a8269bb41f245b4e5851b7f51070e5a09461edf5c05963d2e3`;
  ABI4 library `705d735a790371771ed8b5cccd202220a76888d45c1af2ca29b0a965bbecac8f`;
  code archive `6f1cfebf29ab01ff03054c323f2636fd80ad754f6de8ef14217cd2e7e574a814`.
- **15-minute live test completed: PASS.** Receiver
  `visual-lock-reliability-v4-20261007/live-02` recorded900.149s of input;
  source truth is `visual-lock-reliability-pc-20261007/live-02-truth.jsonl`.
  After10 startup and3 acquisition frames, **36,380/36,380 selected**, zero
  uncertain/lost; observed selection40.447Hz. Independent seed-relative drift
  p95 **0.60934px**, peak **0.98455px**. Raw projected-centre p95 **4.71553px**
  and initial offset **(2.47498,-3.76618)px** are retained separately: this is
  ROI-point stability, not target-centre accuracy. Session processing median/p95
  **15.7646/17.0750ms** (latest6000 tracking observations), NVMM borrowing plus
  session/publication p95 **17.4065ms**. Return26,986 encoded frames,30fps ceiling.
  Whole input capture53,564 AUs/497,256,719bytes fits the1024MB budget; no capture
  stop reason. RSS~692MB at4minutes/~696MB at8minutes is an observation, not a
  formal leak proof. Child and both guards exit0, owner-thread cleanup confirmed.
- **Fresh twice-speed five-minute live test completed: PASS, near the gate.**
  Same ABI4 Jetson snapshot, output `live-03`; isolated PC source
  `visual-lock-reliability-pc-02-20261007/live-03-truth.jsonl`. New
  `configs/sim/visual_lock_fast_trial.yaml` changes only speed/acceleration:
  0.05 to0.10m/s, accel0.1 to0.2, decel0.14 to0.28; physical mesh/projection and
  controller settings unchanged. Input300.091s, **12,084/12,084 selected**, zero
  uncertain/lost,40.367Hz. Seed-relative p95 **2.96618px**, peak **3.37269px**;
  raw centre p95 **9.97418px**, initial fixed-seed offset **(-6.72256,-3.76618)px**.
  This passes the predeclared3px/8px drift limits but is not broad quality evidence.
  Session median/p95 **15.8876/17.1763ms**, frame-work p95 **17.5069ms**.
  Return8,984 frames at30fps ceiling. Complete unannotated capture17,833 AUs/
  167,934,367bytes fits256MB; no stop reason. Child/guards exit0 and normal
  owner-thread cleanup pass. Source config digest
  `57de2405632553ccdb63e823c36608e3f98f7252122ebb3b0e540c604f1ee883`;
  fast overlay SHA256
  `2ac8e86b3bde0d2b7ccc2d526ab806e50a2827d239dd740d6b23b0b5ea98f297`.
- Latest PC source also puts truth-recorder construction inside existing streamer
  cleanup so failed recorder initialization cannot bypass video/socket release.
  PC truth tests passed in both snapshots; latest fast config read-only check and
  27 focused config/truth/scoring tests pass. Final Windows-compatible regression
  **723 passed /19 skipped /3 deselected /12 subtests**,45.09s, with documented
  environment exclusions; no unresolved test failure. No commit/push requested.
- **Restoration confirmed:** original Jetson camera, shadow-camera-controller,
  operator agent and recorder active; PC mode agent and camera UI active; Pi
  GPIO/display left active. Physical controller/bridge/serial/HIL units inactive.
  No VPI trial/replay/test owner or PC source transient remains. Production units,
  tagged runtimes and source snapshot `target-20261006-01` are unchanged.
  Final local reports/frames/truth/scores are under
  `C:/Users/Lab412/idcs-dev/visual-lock-reports/reliability-live-02/` and
  `reliability-live-03/`; complete large input recordings remain on Jetson.
  **Remaining:** sustained60Hz (current full pipeline~40.4Hz), exact displayed-
  frame ROI cache/console editing and explicit mode switching, real-camera/
  clutter/occlusion qualification, image-driven software simulator closed loop.
  No motor testing or production controller acceptance is implied.

### 2026-10-07 — VPI initialization handed to native NvDCF

- User requested the explicit VPI-initialize -> NvDCF path. Implemented a reusable
  pure coordinator `jetson.visual_lock.nvdcf_handoff` and opt-in live/recorded
  `--handoff-nvdcf`. One GPU decoder feeds VPI acquisition and the real DeepStream
  `nvtracker` plugin; no YOLO, truth input, motion controller or actuator. This is
  an isolated trial mode, not a production Pi menu activation or shared resident
  YOLO context manager. Existing production units/config/tags remain unchanged.
- VPI passes its original three-frame acquisition gates, then registers exactly
  one current-image external visual region (component9001/class65535). That is not
  a model detection/classification. Native NvDCF learns a fresh filter; private
  VPI filter state is not transferred. VPI closes on the upstream owner thread
  immediately after registration. Seed-image native/VPI geometry must agree,
  then three consecutive confident native frames qualify the native owner.
  No ongoing LK/Harris/DCF processing or repeated seed boxes after handoff.
- Dedicated artifact-only NvDCF profile derives from production: maxTargets1,
  probationAge0 (VPI already validates initialization), outputShadowTracks0;
  native confidence0.2 and termination settings unchanged. Only the seed frame
  has `bInferDone=true`; later frames have no input objects/inference. Their
  meaning is skipped detection, not a detector that continually reports absence.
  Profile SHA256
  `944ac2bbed1d5820f022204f8322e659e8d9e907b27884c106d2073ebcb2e4c1`.
- Native outputs are asynchronous. A bounded eight-frame PTS/source-identity
  queue preserves exact frame alignment; serialized coordinator methods prevent
  a native completion from reviving a concurrently invalidated source. Native
  identity is pinned while the public visual ID/session stays stable. Frame/order/
  source/clock/geometry/gap failures and ambiguity fail closed; missing/weak/jumping
  native output immediately suppresses selection, three bad frames latch loss,
  recovery from uncertainty requires three good frames. Confirmation is bounded
  to12 native frames. No YOLO/VPI fallback, automatic reseed, invented depth or
  classification. Native metadata is hidden from OSD; only accepted output draws.
- Retained infrastructure failures: first root-owned guard lock could not be
  opened by a new User=idcs system unit; nothing was paused. Matching the existing
  root guard resolves that. Initial replay treated upstream processing as native
  completion and rejected the second frame before the first asynchronous output;
  fixed with bounded identity queues, not guessed timestamp alignment. First live
  PC source used a partial snapshot without `tools`; receiver timed out with zero
  input and restored camera software; PC services were unchanged. A new self-contained snapshot/validated asset
  link fixes startup. These attempts are not acceptance evidence; logs remain.
- Frozen120s failure replay: **6,699 selected/6,704 processed**, five acquisition
  frames, no uncertain/lost; **four VPI input frames, exactly one native seed**,
  native alone afterwards. Full180s recording: **9,204/9,209 selected**, no loss;
  independent exact-source truth scoring coverage **99.978%**, seed-relative p95
  **1.11978px**, peak **1.50245px**; raw projected-centre p95 **4.52867px** and
  initial offset **(2.32782,-3.76618)px** reported separately. Both children exit0
  normally and guards restore0. Replay is NOT live throughput qualification.
- Live30s canary: **1,736/1,741 selected** after startup, no uncertain/lost;
  four VPI frames/one seed, **59.415Hz** selected observations. Tracking processing
  median/p95 **4.07358/5.75995ms**, frame-work p95 **6.06947ms**; no cross-host clock
  subtraction. Offline coverage **99.885%**, seed-relative p95 **1.69863px**, peak
  **1.93277px**. Raw centre p95 **11.10187px** with initial fixed-ROI offset
  **(-9.15072,-3.76618)px**; do not call this target-centre accuracy. Return846
  frames,30fps ceiling, complete unannotated16,737,993byte capture. Normal child/
  guard exit0, VPI owner close confirmed and prior camera/shadow/operator restored.
- Five-minute twice-speed live: **17,787/17,792 selected**, five acquisition
  frames, zero uncertain/lost. **Four VPI frames/one native seed**,59.442Hz selected,
  tracking median/p95 **4.10680/5.75854ms**, frame-work p95 **6.08794ms** (last6000
  tracking samples). Exact offline truth score coverage **99.9888%**, seed-relative
  p95 **1.41855px**, peak **1.93408px**, passing existing3px/8px limits. Raw centre
  p95 **6.25436px**, initial offset **(-3.77934,-3.76618)px** retained. Live input
  300.133s, return8,577 frames at30fps ceiling; complete167,962,145byte/17,843-AU
  input evidence fits256MB with no capture stop. Normal child/guards exit0 and
  VPI closed on owner. Source fast config digest57de2405632553ccdb63e823c36608e3f98f7252122ebb3b0e540c604f1ee883.
  This is near the60fps source cadence, not a claim of zero drops or exact60Hz
  delivery, production concurrency, camera timing or controller qualification.
- Six actual GPU H264/NVDEC/VPI/NvDCF fixtures pass: translation, scale and
  distractor each100% post-confirmation coverage; centre p95 **2.1024/2.1842/
  2.1490px**, peak<=2.325px. Disappearance/occlusion have **zero selected absent
  frames**, latch loss atframe57 after absence starts55, and do not auto-reacquire
  when the occluded target returns. Textureless input rejects before any native
  seed. Deliberate lost children exit normally with status1; fixture parent exits0.
  Fixed seed736,120 frames/case,1280x720 synthetic pixels,60fps synthetic clocks.
  CPU rendering/encoding is fixture generation, not a production readback path.
  Truth is initial test operator seed plus offline scoring only. This does not
  qualify native scale-box accuracy, arbitrary appearance changes or real clutter.
- Source/evidence paths: initial Jetson
  `IDCS-trials/vpi-nvdcf-handoff-20261007-01` (replay03/04, retained failures),
  live snapshot `vpi-nvdcf-handoff-20261007-02` (live02/03 and guards), final
  serialized coordinator/fixtures `vpi-nvdcf-handoff-fixtures-20261007-01`
  (fixtures01, final live04). PC self-contained simulator source
  `vpi-nvdcf-handoff-pc-20261007-01`, live02/03/04 truth and source guards.
  Local retained reports/frames/truth/input/return are under
  `C:/Users/Lab412/idcs-dev/visual-lock-reports/nvdcf-handoff-20261007/`.
  Main ABI4 SO unchanged705d735a790371771ed8b5cccd202220a76888d45c1af2ca29b0a965bbecac8f.
  Initial source archive2f6463adbc5c + patchae4b9aa7f7f1; live02/03 archive
  **48af02aec0b9752dd52a7677aec738f3024cb0dec6c8b8f934de0a1db5f08f5f**.
  Final serialized/fixture code archive
  **7a0783657e44415da79404338bb53dfac269554dd7982d6b667973f0a888167e**.
  Artifact source snapshots are not tagged production deployments. New files are
  intent-to-add tracked; no commit/push requested. Final live04/result/restoration
  and latest regression are recorded in the completion note below.
- **Completion note:** final serialized-coordinator fast30s live04 passes with
  **1,737/1,742 selected**, five acquisition frames, zero uncertain/lost,
  **59.444Hz**. Exactly four VPI target input frames and one native seed; VPI
  owner-thread close confirmed. Tracking median/p95 **4.12694/5.71065ms**,
  frame-work p95 **6.10338ms**; return846 frames at30fps ceiling. Offline coverage
  **99.885%**, seed-relative p95 **1.16917px**, peak **1.38232px**; raw centre p95
  **6.65281px**, initial offset **(-4.66231,-3.76618)px**. Complete16,940,294byte
  input capture, no cap stop. Child/guards normal exit0, cleanup errornull.
  Final focused **52 Jetson tests pass**, plus six actual GPU fixtures; final
  Windows-compatible suite **756 passed /19 skipped /3 deselected /12 subtests**,
  38.12s with existing four GI-streamer/environment exclusions. `git diff --check`
  passes. Exact native runtime: `nvtracker` **9.1.0**, VPI **4.1.3**, kernel
  **6.8.12-1021-tegra**; native NvMultiObjectTracker library SHA256
  `68eb35cdd87c40b0f34d1810c5e16393a067a3fff180cc52c09357d7ef2f2a88`.
- Final read-only restoration check: original Jetson camera DeepStream, shadow
  controller, operator agent and recorder active; PC mode agent/camera UI and Pi
  protective GPIO/operator display active. No VPI fixture/live/replay owner, PC
  streamer or running `idcs-vpi-*` user transient remains. Physical controller,
  bridge, serial and HIL inactive throughout. Bench movement was not exercised.
  Normal camera return is what remains displayed, not an unbounded trial.
  Pi user journal was unavailable for a fresh cadence check; active display and
  mirrored RTP destination do not alone qualify its received-frame cadence.
- **Still pending:** exact displayed-frame ROI/cache and console mode/release
  integration, resident YOLO/VPI/NvDCF switching and memory/latency measurement,
  broader real-camera appearance/clutter/occlusion and native size-box fidelity,
  image-driven simulator motion control. Full VPI reference tracking remains a
  separately tested ~40.4Hz option; the measured ~59.44Hz result belongs to the
  one-time-VPI -> native-NvDCF mode with concurrent YOLO stopped. No production
  rollout, full60Hz guarantee or real control readiness claim.

## 2026-10-07 — Menu-only joystick vertical reversal

- User clarified that manual motion must retain forward = pitch down and
  backward = pitch up; only menu navigation should reverse. `PanelNavigator`
  now negates the normalized pitch value before the generic `JoystickNavigator`.
  This applies to both ordinary menus and the target picker. Forward browses
  up, backward browses down. Left/right, keyboard arrows and menu buttons are
  unchanged. Manual/E-stop suppression and repeat/hysteresis remain intact.
- No ADC mapping, `invert_pitch` configuration, motion authority, controller
  or outgoing `ManualControlState` changed. `runtime_control.py` changes are
  documentation only: PanelState preserves normalized motion signs, not a
  preconverted menu direction. Message/state mutation is explicitly tested.
- Evidence: local Windows workspace at HEAD `993ba89` plus existing dirty
  visual-lock work and this scoped patch. Deterministic injected PanelState
  tests cover both signs, unchanged manual rates, repeat/release, manual/E-stop
  suppression, ordinary menu cursor, picker browse/cancel/confirm/planner and
  unchanged horizontal/keyboard behavior. No GPU/model, GPIO or motor test.
  Focused suite: **69 passed /8 skipped** (optional Pi display dependencies).
  Windows-compatible regression: **761 passed /19 skipped /3 deselected /
  12 subtests**, 39.05s. Existing four GI-streamer and three environment-specific
  exclusions unchanged from the previous validation. `git diff --check` passes.
  Temporary test roots outside the repository:
  `C:/Users/Lab412/idcs-dev/test-tmp-menu-pitch-20261007-01` and `-02`.
- Local implementation only: **not committed or deployed**. Active Pi snapshot
  `IDCS-trials/target-20261006-01` still has the previous mapping. No process
  started, stopped or restarted; physical switch/joystick exercise remains a
  bench check. Future activation needs only the Pi display input module, not
  the unrelated experimental VPI work or a GPIO/manual-service restart.

## 2026-10-07 — Scoped Pi menu deployment and return-UI audit

- User authorized deployment and commit. A fresh copy of the active target
  snapshot plus ONLY `rpi/display/inputs.py` is active for Pi operator display:
  `/home/idcs/Desktop/project/IDCS-trials/menu-pitch-20261007-02`. No unrelated
  uncommitted VPI source was deployed. GPIO/manual and PC/Jetson services keep
  their previous paths and current SIM mode; source/mode/selection unchanged.
- Preflight found exactly one display owner. Config/GStreamer `--check`, four
  actual Pi menu unittests, injected PanelState sign/repeat/manual/E-stop/menu
  assertions and real Cairo composition (three nonempty status/menu/fire
  rectangles) passed before activation. Only display unit was changed/restarted.
  Final PID49362, active, zero automatic restarts; GPIO/manual PID47368 remained
  unchanged, active, zero restarts. Payload local/remote SHA256:
  `a9e607a21354aa13bf229a6a62538c70469912f9e04d9a1a77b89ed1e03161f0`.
  No physical joystick/GPIO/motor exercise or HIL activation. PC simulator and
  UI are active; inspected physical controller/bridge/serial/HIL units inactive.
- Initial snapshot copy (attempt01) encountered the active GPIO owner's named
  pipe `.lgd-nfy0`; it failed BEFORE unit mutation/restart. Attempt02 excludes
  runtime special files/bytecode and preserves source symlinks. Attempt01's
  partial copy and backup are retained, not referenced by a service. No source
  or user data deleted. Final scoped installer, before/after unit files, original
  input module, report and actual Wayland screenshots retained on Pi under
  `deployments/menu-pitch-20261007-02/`. Local installer is outside the repo at
  `C:/Users/Lab412/idcs-dev/deploy_menu_pitch_20261007.py`; report/screenshots:
  `C:/Users/Lab412/idcs-dev/menu-pitch-deployment-20261007/`.
  Rollback: restore the saved display unit, daemon-reload and restart ONLY that
  unit while the existing GPIO service is active; retain snapshots while used.
- UI diagnosis, not a parity implementation: actual Pi after-screen is
  1920x1080 (monitor), displaying the 720p30 return enlarged. Live video, drone
  NvDCF box/label, inference OSD, panel status bar (`30 fps`, SIM PLANNER REC)
  and fire-off chip are visible. `pc.ui` adds the operational V2 HUD locally
  AFTER receiving that RTP stream; it is not returned to Pi. Centre/aim cues,
  heading/elevation tapes, history/selection/range/threat/rank,
  parallax/controller/feedforward/freshness cues are consequently not rendered
  by Pi's panel compositor. This is an implementation gap, not a stream cutoff
  or a saved Pi display setting (settings file absent). Some cues also require
  fresh source/selection/pose data; presence in code does not guarantee each
  is drawn on every PC frame. MPC term overlay remains optional/separate.
- Additional confirmed data-path gap: current PC sim UI explicitly reads
  simulator perception5574, pose5572 and diagnostics15565 on loopback. Pi reads
  Jetson perception5564/diagnostics5565 and the source-aware operator catalog,
  but has no simulator diagnostics relay; actual Pi chip shows `ctrl --`.
  A common operational HUD plus source-scoped read-only sim pose/diagnostics
  relay is pending. Do NOT start a physical controller to fill this display gap.
  UI parity was not modified under the user's diagnostic question. Menu-only
  source/tests/docs are committed separately from the dirty VPI work.

## 2026-10-07 — Pi operational HUD: implement, deploy and verify

- User requested the missing overlays be added. Pi now draws reticle, smooth
  fractional heading/elevation tapes, target histories and selection/range/
  threat/rank cues, parallax aim, PID/feedforward rates/states and freshness.
  MPC terms remain excluded. Conditional cues require fresh available data;
  no absent range, threat, physical pose or controller output is fabricated.
  Existing menu/picker/alerts/fire overlays remain above the HUD and the
  committed menu-only pitch reversal is preserved. No GPIO authority change.
- Direct Jetson RTP to Pi is unchanged; no PC return-video encode hop. New
  `pc.hud_relay` reads only simulator loopback pose5572, perception5574 and
  diagnostics15565 and initiates 30Hz bounded JSON PUSH to Pi5594. It cannot
  issue controller/serial/operator commands and needs no fixed PC identity.
  Shared pure tape and feedforward geometry also replaces PC duplication;
  the PC UI refactor is local source only, not activated in this scoped rollout.
  Pi uses independent Cairo tiles rather than importing the OpenCV PC renderer.
- Contract guards: bounded64KiB JSON, finite/normalized geometry, source mode,
  matching simulator catalog/session, progressing component samples and video/
  agent freshness. Duplicate envelopes/samples cannot renew component age;
  source changes/restarts clear caches and old sessions are rejected. Diagnostic
  sample identity is `created_monotonic_ns`, not a restartable intent counter.
  Actual pose age uses measurement stamps, not publication stamps. Dynamic
  geometry disappears after250ms without progress. Camera pose additionally
  needs actual fresh measurements and hardware availability. Camera/SIM cannot
  share cached geometry; HIL cannot silently use software SIM data.
- Timing qualification is deliberately limited: Pi cannot join decoded return
  frames to telemetry frame IDs. On-screen `HUD latest telemetry; video frame
  join unavailable` and SIM `sample+rx age; transit unknown` disclose this.
  No cross-host clock subtraction/guessed bound or control-timing qualification
  added. These are latest-data visual aids, not frame-registered aim evidence.
- Controlled gates before live activation: 300 deterministic synthetic frames,
  actual Pi Cairo median2.121ms/p953.229ms/max4.380ms, below predeclared12ms
  build budget; inventory exercised at three resolutions. Contract tests cover
  stale/duplicate/out-of-order/retired sources, malformed/oversize/NaN/authority
  payloads, measurement age, controller counter restart, bounded real inproc
  ZMQ, source separation, camera fixtures and frozen trails. Final Pi18 tests
  pass (14HUD+4menu); PC14 actual-Cairo HUD tests pass. Windows-compatible full
  regression770 passed/24 skipped/3 deselected/12 subtests,41.51s. Existing four
  GI-streamer ignores and three environment deselections remain unchanged.
  Learned detection effectiveness was not the HUD acceptance dependency.
- Initial live build FAILED cadence: YUV/I420 composition ~19.835fps with
  build p9511.396ms. Failed artifacts retained, not counted as acceptance.
  Fix: hardware colour conversion to BGRx BEFORE tiled overlaycomposition,
  avoiding the large YUV blending path. First RGB pass30.087fps/p958.413ms;
  later pass30.063fps/p9510.027ms. Final read-only check29.995fps/p958.886ms,
  max11.760ms. Acceptance gates >=28fps and build p95<=12ms pass. Build timing
  includes rendering/submission, excludes downstream blending/transit/display.
  This does not reuse the older small-overlay CPU estimate or qualify latency.
- Intentional relay-only outage (~17s) kept Pi video30.315fps while removing
  stale attitude/selection/history/parallax geometry and showing unavailable
  control/FF. New relay session recovered these cues; source/controller/GPIO
  processes were not restarted. Live current SIM shows11 conditional inventory
  elements; threat/rank are fixture-verified where supplied, not currently
  present in the live truth stream. Actual screenshots visually checked: new
  tapes/panels do not overlap each other; pre-existing Jetson learned-detector/
  NvDCF box labels are encoded upstream and were not changed in this work.
- Activation is ONLY Pi display and new enabled PC user HUD relay, snapshot
  `/home/idcs/Desktop/project/IDCS-trials/panel-hud-20261007-01`. Pi display
  PID49897, PC relayPID1595624, both active/zero automatic restarts. Pi GPIO
  PID47368, PC sourcePID1546710 and SIM controllerPID1546786 unchanged. Current
  SIM mode/selection retained. Jetson physical `idcs-controller`, `idcs-bridge`,
  `idcs-serial`, `idcs-hil.target` all inactive in final read-only check. No
  motor/HIL/GPIO/manual-owner commands. Camera full HUD passes deterministic
  fixtures; a new live camera source switch/bench check was NOT performed.
- Provenance: local HEAD `c7141e5` plus scoped HUD changes and existing unrelated
  dirty VPI work (preserved, not deployed). Pi baseline menu-pitch02; PC baseline
  target01. PythonPi3.13/PC3.14. Resolved active config on both hosts SHA256
  `889f4c4b30bca867abb22b0f830b6ad5c9fecce981071b5994ea8142f5bdaa5d`.
  Complete resolved config/file hashes/runtime argv are in each host's
  `deployments/panel-hud-20261007-01/final-provenance.json`; detector/plant
  qualification is not evaluated or changed by this display-only patch.
  Initial scoped payload SHA256
  `ec3b93863fde524538af50dde7e738d03fcd3fdf81645e3a26f70211535fcf0e` was staged
  before the RGB and diagnostic/camera guard fixes; do NOT use it as final
  running-source identity. Final scoped source archive is
  `panel-hud-final-source-20261007.tar`, with external SHA256/source manifest;
  actual active per-file provenance distinguishes test-only copies and the
  unactivated PC HUD refactor. No unrelated VPI runtime source in that archive.
- Retained artifacts on PC/Pi: `deployments/panel-hud-20261007-01/` (installer,
  before/after units, stage/final verification, original payload, final source
  archive/provenance). Pi also retains synthetic PNG/benchmark, failed YUV
  report/screenshot, RGB after-screen, relay-loss report/screen and periodic
  runtime report. Local evidence/screens:
  `C:/Users/Lab412/idcs-dev/panel-hud-reports-20261007/`; installer and
  provenance helper are outside repo in `C:/Users/Lab412/idcs-dev/`.
  Pi installer preflight requires final sampler/test copies; PC uses unittest
  discovery because an installed `tests` namespace shadows package imports.
  Restore saved Pi unit, daemon-reload and restart ONLY display to roll back;
  stop/disable PC relay. Installer does not auto-rollback on activation failure.
  No trial video/GPU owner remains; intended relay/display remain active.
  Removed only our empty intent-to-add index entry at the earlier wrong unit
  path `scripts/systemd/idcs-hud-relay.service`; correct unit is under
  `deploy/systemd/pc/`. No user data removed. Journal/AGENTS updated; changes
  remain uncommitted (commit not requested).

## 2026-10-07 — Defer hardware/HIL mode handover until hardware is available

- User confirmed hardware is offline and not testable. Reviewed local and
  deployed target01 `jetson.operator_agent._transition`: current menu switches
  source/software services and waits for fresh metadata/return video; it has
  no hardware zeroing or pose-initialization handshake and refuses active
  motor/HIL ownership. Camera mode is shadow; menu SIM is software-only.
- Save hardware-camera <-> HIL handover for later. Keep current refusal guard;
  do not claim the software menu or HUD validation qualifies hardware switching.
  Future sequence: suspend tracking, confirm stopped/held hardware, invalidate
  old commands/targets/PID/Kalman state, require fresh calibrated hardware pose,
  initialize incoming HIL camera/controller from that reference, then require
  source/timing readiness before restoring authority. Homing/coordinate reset
  is distinct from pose synchronization and is needed only when the hardware
  reference is invalid, not on every source switch.
- Offline deterministic fake-bridge/pose/fault tests can establish software
  contracts later, but actual hold/stop acknowledgement, pose-reference
  continuity, no startup corrective jump and both switch directions need
  repaired/online hardware and separately authorized bounded bench validation.
  No implementation, deployment, source switch or motor command in this turn;
  documentation only. AGENTS pending list updated; no commit requested.

## 2026-10-07 — Authorized four-group release preparation

- User authorized commit/deployment of all four built groups: ROI reliability,
  live GPU transport and VPI->NvDCF handoff; capture/replay/scoring tools and
  scenarios; shared PC HUD geometry; Pi full HUD/read-only simulator relay.
  Hardware/HIL handover remains deferred, and no new console ROI integration
  is implied by source deployment.
- Before commit, full Windows-compatible regression again passes770/24skip/
  3deselect/12subtests in41.70s with the same documented platform exclusions.
  Release tag `deploy-75` and clean worktrees under `IDCS-releases/deploy-75`
  are planned on all hosts. Separate artifacts/build outputs remain outside
  source. Existing tagged runtime checkouts and tuned/video/GPIO owners must
  not be silently overwritten by the general-purpose bulk unit installer.
- Scoped activation plan: preserve existing unit arguments/configuration and
  backup unit files; migrate only PC viewer units/read-only HUD relay and Pi
  display. Jetson ROI native libraries/tools are installed and checked but not
  run as an unbounded competing GPU/video owner. Original source/controller,
  Pi GPIO/manual and Jetson video/operator/recorder owners remain unchanged.
  A final deployment receipt will record actual commit, source/config/build
  provenance, tests, active PIDs, live return cadence and rollback paths.

## 2026-10-07 — Four-group deploy-75 completion receipt

- Committed all44 built-group source/test/config/doc files as
  `24c824f10b9443dc7d2ad67c5f1434a52de71aa9` (Co-Authored-By Codex), tagged
  `deploy-75`; no origin push. Full-history bundle153,585,044bytes SHA256
  `a6241a420d676d8c2b228f7586bab316cb790c054e9533ed78b1d8c96246b83f` verified
  and fetched into all three hosts' existing git databases. Clean detached
  worktrees installed at `~/Desktop/project/IDCS-releases/deploy-75`, while
  old `IDCS-runtime` HEADs/checkouts and all rollback snapshots remain intact.
  No uncommitted/unrelated source bundled. Ignored baseline assets are linked
  only where missing; tracked source is never overwritten. Per-host stage
  records retain linkage/config/bundle/host/Python identity.
- The raw-file drift guard initially stopped staging on CRLF vs LF differences,
  BEFORE unit mutation. Confirmed formatting only; resumed after resolved-YAML
  equality checks outside operator/panel HUD additions. Final base config on
  every host SHA256889f4c4b30bca867abb22b0f830b6ad5c9fecce981071b5994ea8142f5bdaa5d,
  identical to the accepted HUD snapshot. PC SIM UI resolved config
  SHA256125b9083cfbdc11257d4668b2901f54292cb542b23b82203369fecdef42e3e49.
  No hardware tuning, detector engine, target scale or plant configuration change.
- Jetson compiled tracker ABI4, test uploader and live NVMM adapter from this
  exact commit (GCC13.3/CMake/GStreamer1.24.2). Build output is outside source,
  `deployments/release-75-20261007/native-build/`. SHA256:
  tracker62e0f1bfbb446b3482b7edef2c7d305386f875fd43e6830ea76d90450d95b87c;
  live adapterd6bdecb2fc73220fcd881fe9cb0076025069e26e3bf3dd407a49f0913fc6aed2;
  test uploaderaa829ef591faa84752d498cf191fc6152cc80fb208df15408b8d722d14275597.
  ABI query passes. After checking for no existing ROI trial/replay/fixture
  owner, rebuilt-library native GPU/lifetime tests pass3/skip3 in1.14s with
  early standalone EGL and normal process exit; skipped cases need additional
  opt-in CUDA/NVMM wrappers. Existing video service stays active. This is not
  a new performance, fixture-quality or full live ROI acceptance run; previous
  recorded/live qualification and its limitations still apply.
- Device-side preflight: Jetson108 pure/contract/Cairo tests pass; PC136pass/
  2skip including shared PC HUD and Pi Cairo; Pi18 actual HUD/menu unittest
  cases pass. Pi300-frame deterministic render p953.775ms/max5.632ms passes12ms
  budget. Tool module help/imports, PC viewer config and relay endpoints, Pi
  hardware decode/conversion/composition config all pass. Local full regression
 770pass/24skip/3deselect/12subtests in41.70s, with unchanged platform exclusions.
- Important activation incident, retained rather than hidden: PC SIM session
  Requires the viewer, SIM target Requires that session, and source/controller
  are PartOf SIM target. Restarting only SIM UI therefore cycled the software
  source/controller. First activation's strict unchanged-PID guard failed and
  restored/restarted backed-up PC viewer/relay units. Software source returned
  with new PIDs, zero automatic restarts and unchanged source/config. Final
  installer explicitly checks no HIL streamer, allows ONLY these software
  worker PID replacements, requires unchanged mode authority/config/path and
  explicitly recovers the same `idcs-sim.target`; subsequent read-only checks
  require the recovered PIDs remain stable. No motor service touched. This
  Requires propagation is a deployment constraint, not a tracker/HUD fault;
  future viewer restart plans must account for it. No new structural dependency
  rework was inferred under the commit/deploy request.
- Active release75: PC SIM UI PID1659336 and HUD relayPID1659398; Pi display
  PID50420. All active, zero automatic restarts. Inactive PC camera/HIL viewer
  unit paths also point to the committed release for future use, preserving
  all existing arguments. PC software sourcePID1659375/controllerPID1659444
  remain target01, active/zero automatic restarts after recovery. Capture/replay/
  scoring/scenario code is installed and usable from the release, not secretly
  enabled in the running source. PC mode agentPID1539162 remains unchanged.
  Pi GPIO/manualPID47368 unchanged. Jetson production videoPID1211306,
  operatorPID1208161, recorderPID1003181 unchanged; physical controller,
  bridge, serial and HIL all inactive. Source mode remains SIM, not a new ROI
  console mode. No homing, motor, encoder-zero or hardware test.
- Live final Pi return30.063fps, metadata30.210Hz, HUD-build p958.437ms/
  max10.962ms; source-aware HUD contains11 fresh conditional elements and FF
  active. Gates >=28fps and <=12ms p95 pass. PC committed shared HUD reports
  progressing decoded/metadata counts and expected operational inventory,
  MPC terms off. Actual final Pi screenshot saved and visually checked; exact
  frame alignment/transit qualification remains explicitly unavailable.
- Handoff artifacts: each host `deployments/release-75-20261007/` contains
  stage/preflight/activation (PC/Pi)/verification, before/after affected units;
  Jetson additionally native-build/native-build.json/native-test.json, Pi
  synthetic PNG/benchmark/runtime/after.png. Final outside-repo installer:
  `C:/Users/Lab412/idcs-dev/deploy_release75_20261007.py`, copied to each host's
  `deployments/` parent. Original first-pass console/journal evidence and
  backups retained. Local final reports/screens in
  `C:/Users/Lab412/idcs-dev/release75-reports-20261007/`.
  Rollback restores only saved PC viewer/relay or Pi display units, reloads
  user systemd, restarts previously active viewers/relay/display, and explicitly
  restores software SIM target when its required viewer cycles. No motor or
  GPIO rollback action. Keep releases/snapshots/builds while referenced.
- ROI source/libraries/tools are deployed opt-in; console ROI editing/exact
  displayed-frame cache/mode switching/image-driven SIM control are STILL
  unimplemented. Hardware/HIL handover remains deferred. Final receipt/docs
  are committed separately and shipped as read-only deployment notes; tagged
  runtime stays exactly24c824f. No extra live/GPU trial owner remains.

## 2026-10-07 — tracking reticle identity/state and retained ROI video

- User requested different reticle colours and asked about ROI SIM recordings.
  Implemented shared pure RGB semantics in `common.hud_geometry`: selected,
  observed detector/NvDCF targets green with YOLO label; detector-independent
  `visual` targets cyan with ROI label (also after NvDCF handoff); explicit
  simulator substitute truth green with SIM label. Acquiring/uncertain amber;
  idle/lost/stale grey. Text contains mode/state, not colour alone. This is a
  display indication, NOT tracking/motor permission or a safety lamp policy.
- PC/OpenCV and Pi/Cairo share the resolver; isolated ROI live trial GPU OSD
  uses its known ROI lifecycle. No V2 schema expansion. Empty V2 snapshots do
  not encode ROI mode/acquiring/lost; viewers therefore show neutral TRACK
  instead of inventing a mode. Console ROI activation/exact-frame integration
  remains pending. Lost/idle trial frames suppress ROI boxes while retaining
  a grey reticle. NvDCF backend ownership does not change ROI into YOLO mode.
- PC now renews perception residence freshness only for advancing sequence
  AND source frame within a source/session, not duplicate/backward/frozen-frame
  updates. After250ms, selected cues/history and aim geometry disappear. This
  measures receive residence, not qualified network transit or decoded-frame
  joining. Pi retains its existing telemetry/source/session freshness guards.
  Fresh selected target required for target-linked parallax; arbitrary visual
  ROI does not reuse detector target-size depth. Parallax stays a distinct cue,
  not a laser capability. No controller, GPIO or motor policy changed.
- Initial pixel tests found selection rays painting over the centre dot.
  PC and Pi now paint the reticle/label after dynamic target geometry. New
  deterministic tests cover mode identity including SIM versus ROI, lifecycle
  colour, stale/missed observations, progress watchdog, BGR/RGB conversion,
  command/diagnostic aim suppression and fake GPU OSD metadata. Fake OSD tests
  do NOT qualify native pyds rendering or live GPU performance.
- Pi verification: isolated source snapshot based on clean deploy75/24c824f,
  overlay payload SHA256
  `8be7ec86e9122d58c40df805504d62df6e274f16ed50c76cf947de91b2eca914`.
  First test snapshot01 failed an incorrect opaque-pixel expectation: Cairo
  antialiasing uses premultiplied BGRA. Corrected assertions check alpha-scaled
  colour (no rendering workaround). Final snapshot02:15 unittest cases pass;
  synthetic300-frame1280x720 build median2.264ms/p954.101ms/max4.944ms.
  This excludes video blending/transport/frame identity, not a live30fps claim.
  Preview covers YOLO/ROI tracking, ROI uncertain and stale; inspected with no
  centre-label overlap. Pi displayPID50420/GPIOPID47368 remained active and
  unchanged; no new video/GPU/GPIO/physical owner started. Reports/previews/
  source hashes at `~/Desktop/project/IDCS-trials/reticle-20261007-02/results/`;
  outside-repo verifier/payload in `deployments/`. Local evidence at
  `C:/Users/Lab412/idcs-dev/reticle-pi-results-20261007/`.
- ROI SIM video DOES exist on Jetson. Final fast control-free VPI initialize
  -> native NvDCF live trial annotated clip:
  `~/Desktop/project/IDCS-trials/vpi-nvdcf-handoff-fixtures-20261007-01/live-04/return.h264`
  (12,956,939bytes); corresponding unannotated `input.h264`16,940,294bytes.
  Report retained:30.0749s live video,1,754 decoded/verified frames,846 return
  encoded frames with30fps ceiling,1,737 selected/29.2038s/~59.44Hz. Camera was
  stationary, scene moving; control disabled. This is NOT closed-loop ROI SIM
  motor acceptance. Video predates this colour change. Local retrieved raw
  H264 clip: `C:/Users/Lab412/idcs-dev/release75-reports-20261007/roi-nvdcf-sim-live04.h264`.
  Fifteen/five-minute reliability raw inputs and return clips are retained in
  `visual-lock-reliability-v4-20261007/live-02` and `live-03`; long return files
  hit the~20MB cap, so they are excerpts, NOT full-duration annotated recordings.
  No encoder/tool package installation, new live test or service restart.
- Reticle source remains local pending commit/deployment. Active runtime stays
  release75; isolated Pi verification is not activation. Hardware/HIL wiring
  prohibition, console ROI workflow and real-camera qualification remain open.
- Final Windows-compatible regression:788 passed/26 skipped/3 deselected and
  12 subtests passed. Existing environment exclusions: four streamer/GStreamer
  modules plus person-mesh/stale-owner/low-range-fit platform cases (same scope
  as previous release checks). Cairo-only tests run on Pi instead. Local
  `git diff --check` passes; the new reticle test file is intent-to-add so branch
  review includes it. No commit, tag, push or operational rollout this turn.

## 2026-10-07 — fix nested target boxes in the live PC return

- User clarified that duplicates were in the live PC return, not the isolated
  ROI recording, then requested a fix. Passive12.28s survey reproduced nested
  green/amber rectangles with distinct IDs1/2710/2712 around the same drone.
  Jetson710 snapshots:696 single-track,14 two-track frames. GPU OSD drew raw
  native objects plus raw shadow boxes, even after V2 publishing deduplicated
  or coast-gated them. PC `pc.ui`/HUD does not draw bounding rectangles; its
  `tracks1` status is simulator-truth metadata, NOT the Jetson track count.
  Capture the actual active source before inferring a duplicate PC drawing path.
- Production tracked-mode OSD now hides native rectangles/background/text and
  draws exact accepted `snapshot.tracks` geometry/IDs once. Dropped duplicates,
  coast-rejected objects and raw shadow estimates cannot reappear through OSD.
  Missing verified headers produce no accepted target boxes. GPU display meta
  uses16-slot chunks; tests cover35 tracks and native allocation20, not first8
  truncation. Selected target red, detection-backed green, coasting amber;
  status line remains. Detector-only (`--tracker none`) verification preserves
  raw detection OSD; no CPU video copy or new GPU/control pipeline.
- Association fixes: same class required both for re-ID and duplicate merging;
  existing IoU>=0.4 gate retained. Additional near-concentric containment rule
  catches tight boxes inside expanded hypotheses even when IoU<0.4: smaller
  box>=90% contained, centres within quarter of its width/height, width ratio
  <=2 and height ratio<=3 (thin drone height varies more than width). This
  applies to matched/matched, coasting/coasting and mixed hypotheses. Prefer
  detector-backed then higher-confidence geometry, retaining the older stable
  ID and BOTH native aliases. Corrected stable-ID0 falsy inheritance. Tests
  preserve different classes, centre-separated nested targets, distant targets
  and excessive size differences. This is geometric duplicate suppression,
  not proof of identity for physically distinct objects with indistinguishable
  projections; crossing/occluding real multi-target qualification remains open.
- Iteration evidence: first contained-coast fixture passed, but frozen710-frame
  replay retained one thin-drone frame at2.63x coast height; adding constrained
  per-axis ratios fixed it. Snapshot04 passed initial20s/1185 updates with no
  duplicates, but subsequent12s/709 updates revealed2 same-provenance nested
  frames. That partial pass was NOT declared completion. Final rules resolve
  frozen pre-fix14/710 and intermediate2/709 duplicate frames to zero. No truth
  input is added to Jetson tracking; these are offline contract replays of
  recorded published tracks, not raw NvDCF pixel replay or detector recall.
- Test harness issues were isolated before activation. Target01 predates the
  new test helpers, and Jetson has an installed `tests` package; initial test
  collection failed. The new test is self-contained. Native CPU-meta test first
  compared a C text pointer against a Python string, then hit double-free from
  owning frame/object acquisition wrappers plus manual C batch destruction.
  Installed binding sources were inspected; empty borrowed batch normal exit,
  owning-frame baseline reproduced the double-free without OSD, and explicit C
  pool acquisition plus reference casts matches buffer-owned production meta.
  Correct `pyds.get_string()` inspection follows NVIDIA's
  [text-parameter documentation](https://docs.nvidia.com/metropolis/deepstream/dev-guide/python-api/PYTHON_API/NvOSD/NvOSD_TextParams.html).
  Corrected frame/object/OSD probes and final3 repeated metadata cycles exit
  normally, explicit batch destruction, no `_Exit`/teardown suppression. Tests
  allocate CPU metadata only; no extra GPU owner or display decoder. Production
  runtime shutdown behaviour was not changed by this test-harness correction.
- Final validation: Windows-compatible798 pass/26 skip/3 deselect/12 subtests
  (same established platform exclusions); Jetson38 focused tests pass. Real
  PyDS metadata3 normal-exit cycles hide2 raw objects and allocate20 accepted
  boxes across16+4 slots; synthetic fake-meta cases cover empty accepted state,
  selection colour, shadows, class separation, stable aliases and chunking.
- Scoped active deployment: final source
  `~/Desktop/project/IDCS-trials/nested-boxes-20261007-05` copied from the
  previously active target01 source/config/assets, overlaying ONLY production
  pipeline/metadata adapter and two focused test files. Reticle/VPI/PC/Pi
  pending source was NOT shipped or activated. Payload SHA256
  `2b64c76e71b65caedfa999bd592aa60143ac0730252ddc8e2006990671181b16`;
  per-file hashes, runtime `--check`, native/replay/test reports and source
  baseline hashes retained. Installer preflights physical/HIL inactivity,
  exact baseline source/drop-in bytes and one expected video owner; scoped
  restart has automatic rollback on readiness/performance/duplicate/PID gates.
- Final Jetson45.005s live canary:2679 updates/59.533Hz, one tracker session,
  max1 track, zero duplicate-track frames. VideoPID1272298 stable, NRestarts0.
  Subsequent actual PC return capture12.255s:711 snapshots, all single-track,
  13 window screenshots; inspected single target rectangle and unstacked label.
  Current health around57.9Hz pipeline/29.23fps return. Initial activation JSON
  `health` field is the STARTUP readiness sample (~0.447fps/zero return), not
  the later cadence; live survey and later health check are the actual evidence.
  No long-run endurance or real-camera/multi-target identity claim inferred.
- ONLY `idcs-deepstream-video.service` changed; drop-in:
  `/etc/systemd/system/idcs-deepstream-video.service.d/nested-boxes-20261007.conf`.
  PC SIM UI/source/controller PIDs1659336/1659375/1659444 unchanged and active,
  zero automatic restarts. Pi display/GPIO50420/47368 unchanged. Jetson operator/
  recorder1208161/1003181 unchanged. Physical controller/bridge/serial/HIL stayed
  inactive. Two video-only restarts (intermediate04 then final05); no other
  service, motor, GPIO or homing command. All isolated probes finished.
- Evidence: Jetson `deployments/nested-boxes-20261007-01/` (final stage/native/
  replay/tests/activation and intermediate `activation-04.json`), PC
  `deployments/pc-nested-boxes-20261007`, `pc-nested-boxes-after-20261007` and
  `pc-nested-boxes-final-20261007`. Local copies under
  `C:/Users/Lab412/idcs-dev/` with matching names plus
  `nested-boxes-jetson-evidence-20261007/`. Outside-repo final installer
  `fix_nested_boxes_20261007.py` is copied to Jetson deployments. Failed isolated
  snapshots01/02/03 and partial04 retained for reproducibility; only05 active.
  Do not delete05 while referenced. To restore original target01 video: remove
  ONLY this exact installer-created drop-in, daemon-reload and restart ONLY
  `idcs-deepstream-video.service`; original main unit remains backed up/unchanged.
  No commit/tag/push requested; new focused test intent-to-add for branch review.

## 2026-10-07 — commit and deploy reticle colours and nested-box fix (release76)

- User explicitly requested deployment and commit of both pending changes.
  Code commit `22f967370aaf6e59c9c6c479b701cf9d426d3c2b`, tag `deploy-76`.
  Bundle SHA256 `e9f20edb2140c47b3810479e0d9d4b8f119d3cfb236e86760514a9bae43a19e0`.
  Both source changes, tests, prior evidence and handover are committed. No
  origin push requested/performed; release bundles were fetched on all hosts.
- Scoped outside-repo installer `deploy_release76_20261007.py` creates clean
  detached `~/Desktop/project/IDCS-releases/deploy-76` on PC, Jetson and Pi.
  Ignored assets are linked only where missing, configuration identity checked
  against retained baselines, no tuned motor/video unit bulk installation.
  Base config digest `889f4c4b30bca867abb22b0f830b6ad5c9fecce981071b5994ea8142f5bdaa5d`;
  actual SIM UI resolved digest `125b9083cfbdc11257d4668b2901f54292cb542b23b82203369fecdef42e3e49`.
  Full provenance, source SHA256s, tests and original/updated units retained.
- Fresh local focused tests74 pass/7 skip. PC initial collection failed because
  an unrelated installed `tests` package hid the repository namespace. The
  outside-repo runner binds this repository's test namespace explicitly; no
  product workaround, suppression or source edit. Final PC194 pass/2 skip,
  Jetson166 pass; CLI/check-only validation starts no GPU/trial owner. Pi19
  Cairo/menu tests pass, synthetic300-frame build median2.40ms/p954.45ms/max5.82ms.
- Jetson initial byte-hash assertion failed because precommit Windows payload
  files have mixed CRLF/LF while Git stores LF. Provenance now verifies EXACT
  bytes after ONLY CRLF-to-LF conversion and records committed AND active byte
  digests; no arbitrary whitespace/code normalization. Nested-box05 video
  remains active unchanged/PID1272298/NRestarts0; no video restart needed.
  Updated opt-in ROI trial reticle/tools are installed in release76, not newly
  activated or operationally qualified. Native ABI4 libraries remain in
  `deployments/release-75-20261007/native-build/`; no rebuild was required.
- Active reticle consumers: PC `idcs-sim-ui` PID1808743 and `idcs-hud-relay`
  PID1808804 use release76. Inactive camera/hardware viewers have the same new
  source for later use but were not started. Viewer Requires/PartOf dependency
  restarts ONLY software SIM workers; explicitly restored `idcs-sim.target`.
  Streamer1659375->1808775 and controller1659444->1808862 remain on target01
  with unchanged config, active/zero automatic restarts. PC mode-agent1539162
  unchanged. Pi display51053 uses release76, GPIO/manual47368 unchanged.
- Live Pi report:30.227fps return,30.214Hz perception, overlay build p958.719ms,
  max35.629ms; SIM-ONLY and `tracking_mode` present. Current reticle and mode
  text visible in actual PC/Pi screenshots, one GPU target box. Screenshots do
  not qualify every dynamic label collision; centre-adjacent mode/target labels
  can still approach/overlap (Pi sample). Camera/ROI live colour switching was
  not exercised; deterministic fixtures cover all states. Return-frame join
  and network transit remain explicitly unqualified, unchanged.
- Post-rollout passive12.198s PC return survey706 updates, all single-track,
  zero duplicate frames,13 screenshots. This is a bounded single-drone SIM
  integration check, not multi-target/real-camera identity or endurance proof.
  Jetson operator1208161/recorder1003181/video1272298 unchanged; physical
  controller/bridge/serial/HIL stay inactive. No homing/motor/GPIO command,
  extra video decoder or GPU owner was started; all scoped probes exited.
- Evidence on each host: `~/Desktop/project/deployments/release-76-20261007/`;
  PC `pc-live/` contains screenshots, metadata and report; Pi `after.png` and
  runtime metrics; Jetson `active-video-provenance.json`. Local mirrors:
  `C:/Users/Lab412/idcs-dev/release76-idcs-{host,jetson,pi}-evidence-20261007/`.
  Installer copies in each parent `deployments/`. Source worktrees are clean.
  Restore ONLY the backed-up PC viewer/relay or Pi display unit files to roll
  back, reload/restart previously active viewers, recover software SIM target
  on PC. Never start HIL or motor units; nested-box drop-in rollback remains
  the prior exact-file procedure. Keep referenced sources/evidence.

## 2026-10-07 — consolidate deployments without losing useful progress

- User requested implementation of cleanup with no useful progress lost.
  All 27 installed IDCS units (22 services, five targets) now use the reviewed
  release76 source: `~/Desktop/project/IDCS-releases/deploy-76`, clean product
  commit `22f967370aaf6e59c9c6c479b701cf9d426d3c2b`, on PC/Jetson/Pi.
  All running process cwd values agree with their installed WorkingDirectory.
  Inactive camera/HIL units were migrated too, but never activated. Current mode
  remains software SIM; physical controller/bridge/serial/HIL remain inactive.
  The PC development checkout and runtime Git stores were not reset/advanced.
- Before migration, retained a complete installed-unit/override inventory,
  source comparisons and asset references per host in
  `deployments/consolidation-20261007/inventory.json`. Preserved all old trials,
  releases, model stores, native binaries, recordings, reports and rollback
  sources. The only removed material was the exact Jetson
  `idcs-deepstream-video.service.d/nested-boxes-20261007.conf`; its full bytes
  are backed up in rollback.json, and its source choice is now in the main unit.
  No trial directories or historical evidence were deleted.
- Added `tools/deployment.py` and explicit coordinator phases in
  `scripts/deploy.sh`: inventory/stage/plan/validate/activate/verify/rollback/audit.
  Units use rendered `@RELEASE@` paths, not runtime/trial paths. Installation
  preserves operational CLI flags; unknown units, overrides, unexplained config
  drift, dirty release source, changed owners or failed live gates block it.
  Native engine/labels/parser presence, hashes and parser dependencies are
  checked before activation without opening a new GPU pipeline. Activation
  backs up exact units first and recovers only the previously active software
  session. Physical/HIL owners block deployment. Audit never deletes trial data.
- Historical config differences were reviewed with exact before/after semantic
  hashes in `deploy/consolidation-20261007-config-review.json`, including older
  inactive runtime configs. No product config or hardware gain was edited.
  Pi report moved from a dated evidence folder to
  `~/.local/state/idcs/operator-display.json`; all other operational unit flags
  were retained. Ignored model symlinks now resolve to canonical external data.
- Migration found release76 missing the ignored native YOLO parser library.
  Earlier check-only CLI validation had not tested that prerequisite. Retained
  the exact known-good library in a hash-addressed external native-assets store
  and linked release76 to it. Parser SHA256:
  `48eaa5e916ee4835d3998cc63dab8f3b7e3801891b3f80c56df7a20cb81f7ee3`.
  Original parser source matches committed release76 after CRLF normalization;
  ldd dependencies resolve. No rebuild, altered binary or new ROI trial.
  Full evidence: `deployments/consolidation-20261007/parser-preservation.json`.
- Failed attempts are retained, not hidden: initial Jetson systemctl invocation
  lacked sudo (no unit changes); missing parser caused video restart failures;
  rollback encountered an exiting-process `/proc` race. Restored the known-good
  nested-box05 service, then added noninteractive sudo and race-safe snapshots.
  Later gates exposed historical restart-counter reset comparisons and a
  garbage-collected stopped recorder. Added a new software-only activation
  counter epoch, preserving historical counters in receipts, and reset only
  currently nonzero loaded counters. Initial Pi attempt lacked fresh upstream
  video/report and rolled back; health now waits for the periodic report.
  Failure receipts/rolled-back activations remain in managed evidence. The
  historical failed video counter reached16; final NRestarts0 describes the
  successful epoch, not an absence of earlier failures.
- Final rollback safeguards archive failure epochs rather than reusing a stale
  failure to bypass a successful activation. A rollback archives the old current
  manifest and writes `restored-unverified`, preventing stale PID/source claims.
  Verify checks exact installed unit hashes, source commit/cleanliness, inactive
  states, unique stable owners, overrides and fresh media/control health.
  A validation receipt must match BOTH the planned product commit and unit
  hashes; tests from an older commit cannot approve unchanged unit templates.
  Bootstrap tooling/templates are reviewed local UNCOMMITTED changes, outside
  clean product release source. No new commit/tag/push requested/performed.
- Final Windows suite:830 pass,26 skip,3 deselected,12 subtests pass,39.50s.
  Deployment boundary tests32 pass within that suite. Four GI/streamer test
  modules unavailable on Windows were excluded; three pre-existing
  mesh/session/low-range-fit cases deselected, not newly qualified here.
  PC176 focused tests and nine check-only CLIs passed; Jetson180 and four checks
  passed; Pi19 Cairo/menu tests and display check passed. Rendered systemd units
  passed verify; coordinator passed `bash -n`. No extra decoder, GPU tracker,
  serial owner, homing or physical motion test was started.
- Final live audit: PC software SIM UI/streamer/controller PIDs
  1846841/1846849/1846907, panel/recorder1846778/1846779, relay1846958,
  mode agent1846994. Jetson video/operator/recorder1316773/1316801/1316819.
  Pi GPIO/display51668/51690. All NRestarts0 in the successful epoch, unique
  owners, no remaining unit/process references to trial/runtime source folders.
  Jetson58.86fps pipeline/29.824fps return; Pi29.679fps return,30.216Hz perception,
  overlay build p958.583ms. PC controller tracking with invalid_messages0;
  cumulative63 missed periods in61965 ticks are recorded, not claimed zero.
- Passive actual PC/Pi screenshots inspected: SIM tracking reticle, one target
  box, feedforward/control/parallax/mode indicators and return video present.
  Final PC12.154s capture707 updates, all single-track,13 screenshots. An earlier
  pre-final12.161s capture had707 single-track plus ONE two-track sample: a fresh
  small drone box and a coasting larger box with height ratio about3.075, outside
  the existing deduplication ratio3 threshold. This residual edge case and its
  raw sample remain in evidence; no threshold was silently changed by cleanup.
  Mode/target labels can still approach/overlap in the screenshots. These bounded
  checks do not prove long-run, multi-target, real-camera or hardware readiness.
- Receipts and rollback files: each host's
  `deployments/managed/deploy-76/{pc,jetson,pi}/` (its own role). Authoritative
  live manifest: `deployments/managed/{role}-current.json`. Visual evidence:
  PC `deployments/consolidation-20261007/{pc-final,pc-after-final}/`;
  Pi `deployments/consolidation-20261007/pi-final.png`. Local final mirrors:
  `C:/Users/Lab412/idcs-dev/cleanup-final-evidence-20261007/`.
- AGENTS.md reduced to standing instructions and task pointers (70 lines).
  Its complete previous content, with only trailing spaces trimmed, is retained
  in `docs/archive/agents-20261007-before-consolidation.md`. New authoritative
  guide: `docs/deployment.md`; dated evidence stays here. Current cleanup
  source/docs/tools are also copied outside runtime source into
  `deployments/consolidation-20261007/handover/` on each host; they do not imply
  a committed release upgrade or automatic main-repo synchronization.

### 2026-10-08 — shared operational UI style (local, not deployed)

- Implemented backend-independent `common/ui_style.py`: canonical RGB colors,
  bundled font/typography tokens, status wording, scale rules and HUD regions.
  PC OpenCV HUD/receiver status, Pi Cairo HUD/menu/panel/fire/alerts, DeepStream
  accepted/native labels and isolated ROI trial OSD consume it. Updated inventory
  contracts include `source_status`. Mode badge is away from the center reticle;
  PC receiver status moved out of the lower controller-status region. Target
  label placement bounds text and avoids reserved regions/free rows without
  changing accepted target geometry or identities. Dense scenes/selection rays
  can still cross labels; no universal overlap guarantee or pixel-identical
  antialiasing claim. Engineering MPC terms remain excluded from operational UI.
- Added unmodified bundled DejaVu Sans regular/bold and Mono assets plus license.
  PC uses bounded cached TrueType masks and small-ROI blending (`Pillow` PC extra),
  not full-frame Pillow conversion. Pi/Jetson font startup uses a private
  process-local Fontconfig with exact file-match checks. Pi initially matched a
  DIFFERENT system font build; `pi-qa-01` retained as failed evidence. Bundled
  regular font SHA256 b4c632e3cdf9acc7f28758fb5a323c8524d7fc6660d46904d9b6cbe2809c419c
  now matches the Pi process. No system-wide font/config changes.
- Display-only: no control gains/authority, GPIO lamp policy, clocks, sample-age
  qualification, ROI lifecycle or detector behavior changed. Freshness wording
  retains receipt versus sample-age distinction and says latest telemetry is not
  an exact video-frame join. Parallax remains a geometric aim cue, not an effector.
- Added `tools/verify_ui_style.py`: CPU-only schema-valid guaranteed target fixtures
  for SIM/YOLO/ROI/coasting/stale/missing/manual/menu/emergency/edge, 40 PNGs per
  backend at 640x360/1280x720/1920x1080/800x600, source/font hashes and 300 dynamic
  measurements per resolution after warmup. Fake GPU metadata is painted into
  the fixture BACKGROUND, excluded from timing; this does not qualify native
  GPU OSD rendering. Pi measures overlay construction, not native compositor
  blend. PC includes frame copy, HUD and changing receiver status. No sockets,
  learned detection, GPU pipeline, extra decoder, GPIO/serial owner or motion.
- Final target contract runs `contract-tests-04`: PC190 passed (one existing
  GLib deprecation warning), Jetson194 passed, Pi19 Cairo/menu unittest passed.
  Final Windows focused UI/deployment regression129 passed,2 skipped. Broader
  Windows groups: a-m432 pass/2 skip; t-z167 pass/8 skip; isolated serial IPC2
  pass. n-s reports260 pass/17 skip/2 deselect/3 subtests but exits nonzero even
  after the passing summary. Monolithic attempts receive KeyboardInterrupt at
  IPC/thread teardown; full-suite exit success is NOT established. Preserve
  this unresolved local harness/test-order boundary instead of calling the full
  regression green. Four unavailable GI streamer modules and three established
  mesh/session/low-range-fit exclusions are not newly qualified here. A mistaken
  intermediate n-z run omitted the mesh exclusion and failed for missing trimesh;
  no mesh/control runtime change was made to hide this dependency limitation.
- Final render-cost p95(ms), under unchanged running operational load:
  PC360p5.351/720p9.713/1080p15.393/800x6008.465;
  Pi360p5.769/720p8.182/1080p11.289/800x6007.677.
  Pi all resolutions pass the15ms gate; PC1080p narrowly FAILS it. Earlier PC
  HUD-only measurements were lower; final result additionally measures receiver
  status and is authoritative for this scope. All final render p95 values fit a
  30fps frame period, but sustained frame rate/end-to-end latency/60Hz readiness
  are NOT qualified by a CPU-only microbenchmark. Keep earlier failed local and
  successful/failed target reports rather than selecting only favorable runs.
- Reviewed actual PC/Pi backend synthetic screenshots for matching layout/text,
  360p menu legibility, stale geometry suppression and 1080p screen-edge targets.
  Native target boxes can remain visible in the video while local telemetry is
  stale; local HUD suppresses its stale pose/aim cues and marks the reticle stale.
  This is not detector-quality or actual GPU/live-return acceptance.
- Final read-only owner audit: PC UI/streamer/controller1846841/1846849/1846907,
  relay1846958, mode agent1846994; Jetson video/operator/recorder
  1316773/1316801/1316819; Pi GPIO/display51668/51690. Active, NRestarts0, unchanged;
  no remaining benchmark process (pgrep matches were the audit command itself).
  All services remain consolidated deploy-76 at product22f9673; NO new service
  deployment, commit, tag, push, hardware/HIL activation or physical test.
- Evidence on each host: `deployments/ui-unification-20261008/`, offline source
  snapshot plus `contract-tests-04`; PC `pc-qa-02`, Pi `pi-qa-03`, earlier attempts
  retained. Local complete tar mirrors and previews:
  `C:/Users/Lab412/idcs-dev/ui-unified-evidence-20261008/`. All final benchmark
  source hashes match local UI source. Windows extraction cannot recreate Linux
  pytest `*current` symlinks; original tar archives remain complete, reports and
  screenshots extracted successfully. Baseline source is22f9673 plus explicitly
  dirty UI payload, not a committed release. Isolated Windows Pillow test deps
  are outside repo at `idcs-dev/ui-test-deps`; no global install.
- Added `docs/ui_style.md`, linked from operator display guide. Next acceptance
  gate: explicit approved commit/new clean managed release, then single-owner
  native GPU/PC/Pi live visual/cadence checks. Never install validation source
  through systemd trial overrides. Physical switch/motor acceptance stays deferred.

### 2026-10-09 ? resolved local regression interruption; UI release gates ready

- Resumed UI acceptance preparation without starting/restarting any live source,
  GPU pipeline, GPIO sampler, serial/bridge/controller or physical/HIL unit.
  Local HEAD7cd8211 descends from live product22f9673; deploy-77 tag does not exist.
  All cleanup/UI work remains uncommitted. The remote project directory is a
  workspace container, NOT itself a Git repository; no reset/pull into it was
  attempted. Running code remains the managed deploy-76 release.
- Reproduced the monolithic Windows interruption after624 passes; full trace
  showed KeyboardInterrupt during serial responder thread startup, not a UI
  assertion. Its original unbounded receiver could keep the pytest process alive.
  Stopped only positively identified offline pytest PID12512 after inspection;
  no unrelated owners or evidence/files removed. Changed test fixture only:
  create/use/close responder socket on its own thread, bounded poll/send/readiness
  waits, cancellation and join before context termination. Added no-command
  cleanup coverage. Production serial client/service behavior is unchanged.
- Root cause of the unsolicited signal was the preceding Pi active-owner lock
  test's real `os.kill(os.getpid(), 0)`. This is a harmless PID probe on POSIX but
  signal.CTRL_C_EVENT on Windows. Replacing real probes with explicit live/dead
  PID-state injection eliminated the interruption; stale-lock test is no longer
  excluded. Added mocked invalid/live/dead/permission-denied probe contracts
  (five subtests). Production Pi lock, GPIO authority and lamp code unchanged.
  References: https://docs.python.org/3/library/os.html#os.kill and
  https://pyzmq.readthedocs.io/en/stable/api/zmq.html#zmq.Context.destroy .
  This fixes test isolation, not cross-platform qualification of POSIX runtime
  PID helpers; no claim that Pi runtime control is a Windows-supported service.
- Two completed full Windows runs864 pass/27 skip/2 deselect/17 subtests pass,
  39.04s and37.88s, both exit0. Final JUnit receipt:
  `C:/Users/Lab412/idcs-dev/ui-unified-evidence-20261008/regression-20261009.xml`.
  Four GI-dependent streamer modules remain excluded; established person-mesh/
  trimesh and low-range-fit cases remain deselected, not qualified. Focused
  updated UI/deployment/IPC/GPIO gate84 pass/1 skip/5 subtests pass. Added shared
  UI/font/layout and bounded IPC tests to managed deployment validation; Pi
  unittest validation now includes fake GPIO/session-lock policy.
- Extended offline contracts on unchanged operational load:
  PC211 pass/5 subtests pass (one existing GLib deprecation warning),2.18s;
  Jetson215 pass,2.53s; Pi37 unittest pass,1.096s. Evidence on each host:
  `deployments/ui-unification-20261008/contract-tests-20261009/`.
  Updated test/tool payload `ui-validation-followup-20261009.tar` is in that
  parent directory and extracted ONLY into its non-running source snapshot.
  Older reports and failures preserved. No dirty validation snapshot became a
  service source or falsely approved a clean product release.
- PC/Pi display --check CLIs pass without creating display/receiver owners.
  PC resolved config digest125b9083cfbdc11257d4668b2901f54292cb542b23b82203369fecdef42e3e49;
  actual target return profile720p30,30fps,port5002,pull timeout50ms, no MPC terms.
  Styling render-cost results are unchanged from2026-10-08; PC1080p15ms gate still
  fails narrowly, while the configured720p profile passed. No sustained native
  GPU/transport/framerate/latency acceptance is inferred from offline contracts.
- Read-only live audit: PC SIM UI/streamer/controller1846841/1846849/1846907,
  relay1846958, mode agent1846994; Jetson video/operator/recorder
  1316773/1316801/1316819; Pi GPIO/display51668/51690. All active/NRestarts0,
  unchanged. Jetson bridge/serial/controller MainPID0/inactive. No motor or HIL
  command, commit/tag/push, unit override, activation or source mode switch.
- Updated UI guide and verification strategy. Managed stage requires a reviewed
  explicit commit and tag; requested user approval for commit plus software-only
  deploy-77 activation, with no push and no physical/HIL service activation.
  Until that approval, only offline validation and handover preparation proceed.

### 2026-10-09 ? deploy-77 approved; committing and staging

- User approved the requested cleanup/UI commit, deploy-77 tag and software-only
  rollout to PC/Jetson/Pi. No push authorized/performed. Only already-running
  software units may restart; motor/HIL services remain inactive. Stage/validate
  before activation, retain deploy-76 and exact unit backups for rollback.
- Product candidate includes the previously tested consolidation toolkit/templates,
  concise standing AGENTS instructions with preserved archive, shared UI/fonts,
  deterministic validation tools, and Windows test-isolation fixes. Full local
  final regression864 pass/27 skip/2 deselect/17 subtests pass, exit0; target offline
  PC211/Jetson215/Pi37 contracts pass. No new runtime config/controller gain change.
- Native parser/model/labels and display assets will be checked/prepared through
  ignored external-store links before clean-release validation. Preparation must
  not replace tracked files, reset development worktrees or delete useful trials.
  This entry records authorization/preparation, NOT completed live acceptance.

### 2026-10-09 - deploy-77 activated; shared UI live acceptance and receipt

- Approved product commit 3cdfefcccc8961bb0e6e81bc9b1742abec699597, tag deploy-77:
  managed consolidation, shared UI/fonts and deterministic test-isolation fixes.
  No push. Incremental Git bundle and exact installer/templates transferred to
  all three hosts; no development checkout reset. Detached clean releases staged
  at `~/Desktop/project/IDCS-releases/deploy-77`. Configuration comparison found
  zero differences on all roles. All previous trials, recordings and evidence
  preserved; exact installed unit backups/rollback plans retained outside source.
- Jetson ignored model link points to `/home/idcs/idcs-models/yolo`; parser link
  points to the preserved SHA256-addressed native asset store under
  `deployments/native-assets/48eaa5e916ee4835d3998cc63dab8f3b7e3801891b3f80c56df7a20cb81f7ee3/`.
  Targets existed, new destinations were absent, and no tracked file or old
  model/parser bytes were replaced. Plan captured links; validate checked hashes
  and native dependencies without creating another GPU pipeline.
- Clean-release validation: PC 222 passed/5 subtests, 8.45s/9 check-only CLIs;
  Jetson 226 passed, 10.30s/4 CLIs; Pi 37 unittest passed, 1.153s/1 CLI.
  Rendered systemd verification and inactive hardware/HIL gates passed.
  Sequential PC -> Jetson -> Pi activation preserved the active software subset.
  No rollback was needed. All installed units, including inactive units, were
  updated; only previously active software services restarted.
- Initial and repeated managed verification passed. Active PC UI/streamer/SIM
  controller 3481679/3481699/3481748, panel 3481623, recorder 3481624,
  relay 3481801, mode-agent 3481834; Jetson video/operator/recorder
  1792519/1792544/1792562; Pi GPIO/display 55836/55859. All NRestarts 0 with
  actual process cwd at deploy-77. Jetson serial, bridge and physical controllers,
  HIL/camera units, PC HIL streamer and swarm units remain inactive/MainPID 0.
- Repeated health: Jetson 10849 frames, 58.285 cumulative pipeline fps;
  5501 return frames, 29.553fps (includes startup). Pi video 30.0107fps,
  perception 30.2131Hz, overlay-build p95 9.579ms/max 13.559ms, SIM-ONLY,
  feedforward active, all 13 HUD inventory elements present. PC software SIM
  tracking, invalid messages 0; 11 missed periods/14099 ticks (~0.078%). This
  does not qualify scheduler/control performance or sustained 60Hz tracking.
- Passive live acceptance reused the existing PC window and subscribed to
  perception, without an extra decoder/controller/GPU owner: 12.243s,
  13 screenshots, 706 samples with exactly one track, no multi-track examples.
  Inspected PC frame00/frame06 and native Pi compositor capture: moving scene,
  native Jetson labels, one accepted box, readable shared mode/tapes/FF/status,
  parallax and fresh telemetry. No clipping/nested boxes seen in these frames.
  Native rectangular label backgrounds remain an API limitation, not a mismatch
  hidden by a new renderer. Menu/stale/emergency coverage is synthetic, not live
  interaction. No dense-scene, detector-quality or endurance claim.
- Read-only reference audits on all roles found only deploy-77 installed-unit/
  running-process source references; no trial source or unmanaged drop-in.
  Old folders intentionally retained for rollback/evidence/transitive assets.
  Authoritative manifests: `deployments/managed/{pc,jetson,pi}-current.json`.
  Role evidence: `deployments/managed/deploy-77/<role>/` including validation,
  verification, rollback and reference-audit JSON. PC capture/metadata evidence
  is `pc/live-visual/`; Pi screenshot `pi/live-display.png`. Local visual mirror:
  `C:/Users/Lab412/idcs-dev/deploy-77-evidence-20261009/`.
- Updated deployment/UI guides to reflect accepted running release, not candidate
  status. Documentation receipt is a separate commit; deploy-77 remains immutable
  product 3cdfefc. Latest-telemetry HUD still has no exact return-frame join or
  qualified transit latency. PC 1080p offline 15ms render gate still misses narrowly;
  current 720p30 passed. Physical switches, repaired wiring/RS485, HIL handover,
  production timing, real-camera ROI and console ROI integration remain deferred.

### 2026-10-09 - visibility-first HUD rework; offline verified, not deployed

- User rejected the intrusive shared-style layout and incorrect pitch tape.
  Implemented thin top/right edge instruments with a reserved, non-overlapping
  corner; heading spans remaining full width and pitch full height. Removed Y/P
  readout prefixes. Ticks are continuously rectilinear-projected from the full
  frame principal point/FOV, then clipped; no shortened-strip FOV compression.
  Pitch zero/center/cropping checks and comparison against the actual OpenGL
  view/projection matrices pass at zero roll, including +/-20deg pitch. Real
  lens distortion/roll/FOV calibration and exact video-frame joins remain gates.
- Explicit `common/ui_style.py` ownership contract: Jetson alone paints accepted
  boxes/identity/range/threat/rank; PC/Pi alternative receiver HUDs add pose/aim,
  provenance/state and compact control/FF/freshness. Removed receiver target
  trails, person crosses, range markers, extra selected rings/center-to-target
  rays and duplicate target facts. Pi no longer adds a persistent LOCK box;
  only an unselected menu candidate gets a temporary preview. No selection,
  detector, tracker, motor control or GPIO authority/lamp algorithm changed.
- Replaced interior mode badge/top performance banners/multi-line diagnostic
  stack with two bounded bottom rows. Source/state appear once; Pi console row
  carries only panel authority/fire, decoded fps, selection policy and recording.
  Fire state shares its row; emergency/fire-pressed alerts suppress duplicate
  normal chips. Jetson inference timings/rate stay in reports/health. FF has
  small signed yaw/pitch bars, no duplicate numeric rates. Added on-demand Pi
  `HUD telemetry` page for ages, command/FF rates and frame-join limitations;
  page navigation tests send no commands. Isolated ROI trial uses the same
  bottom regions without repeating lifecycle state. MPC engineering terms stay
  outside the normal HUD; compatibility ControlCmd mode remains truthful.
- New `tests/test_hud_design.py`: independent projection, corner, ownership,
  visibility, console/fire and compatibility contracts. Updated prior inventory
  tests to assert receiver-only elements, not removed duplicate decorators.
  Integrated design tests into managed validation, including Pi unittest.
- Final supported Windows regression 873 passed/32 skipped/2 established
  deselections/17 subtests,39.74s, exit0. Four GI streamer modules excluded;
  person-mesh dependency/low-range-fit tests are not newly qualified. Earlier
  runs/failures preserved; final local JUnit `hud-rework-evidence-20261009/regression-03.xml`.
  Target contracts: PC 242 pass/1 platform skip/5 subtests,2.26s;
  Jetson 249 pass,2.78s; Pi 51 unittest pass,1.917s. Earlier Pi fixture failure
  (pytest-only imported mock) fixed with dependency-free mock; menu breadcrumb
  expectation corrected. These were test harness errors, not live faults.
- Final PC/Pi CPU-only fixtures: 13 guaranteed scenarios x4 sizes, plus 300
  changing frames/size. PC p95 ms 360p/720p/1080p/800x600:
  2.437/3.989/5.779/3.095; Pi 3.960/4.913/6.967/4.642. All 15ms gates pass.
  PC includes copy/render; Pi excludes native video blend. Source/font hashes
  in both final reports match local candidate. Visually inspected actual PC/Pi
  backend fixtures for normal, +/-pitch, heading wrap, missing, menu/emergency.
  Normal 720p receiver-affected pixels 1.424% PC/1.692% Pi (existing Jetson annotations
  excluded), not a universal visibility/readability or latency qualification.
- Existing owners checked before tests. Verification source only outside runtime:
  each host `deployments/hud-rework-20261009/source/`, base product 3cdfefc plus
  explicit dirty delta. Final payload `delta-05.tar`, SHA256
  88a3d4378e0b26d4b1d760c4caaf54ee4ade54ba2bb19422f74ad0fb288ef9aa.
  Final role contracts `<role>-tests-05`; PC/Pi `<role>-qa-05`, earlier reports
  retained. Local mirror `C:/Users/Lab412/idcs-dev/hud-rework-evidence-20261009/`.
- Repeated managed verify passed on all three roles after offline testing;
  deployed source remains clean deploy-77/product 3cdfefc, no service restart or
  trial-source activation. Motor/serial/bridge/HIL units remain inactive. No new
  GPU decoder/controller/GPIO owner, physical command, commit/tag/push or release
  activation. New native GPU/live-return acceptance requires a separately approved
  clean managed release. Added `docs/hud_design.md`; updated shared UI guide.

### 2026-10-09 - visibility-first HUD release deploy-78 authorized

- User explicitly requested deployment and commit after clarifying that edge
  tick widening is rectilinear projection, not physical fisheye calibration.
  Commit the reviewed rework and stage a separate clean deploy-78 on all roles.
  Repeat clean-release validation before sequential activation and live visual
  acceptance. Preserve configuration, previous software mode, assets and rollback
  evidence. Motor/serial/bridge/HIL activation remains prohibited; no push requested.
- The preceding offline measurements remain evidence for the tested boundaries,
  not a claim that deploy-78 is already running. Activation receipt follows.

### 2026-10-09 - deploy-78 committed, deployed and live verified

- Product commit `b14a348eb7fe78708a0a927441df8dd93e8c0d8c`, immutable tag
  `deploy-78`, is active on PC, Jetson and Pi in `IDCS-releases/deploy-78`.
  Incremental bundle SHA256
  b5029d6e0f3c18c1f377bd29679c1a4c9917912468ece3f7c7b9b6c7d52349df.
  Transferred exact committed installer/templates; initial transfer wrapper
  attempted a nonexistent placeholder executable after successful extraction,
  before any staging/activation. Correct explicit stage commands then succeeded.
  No runtime owner was affected by that wrapper error.
- Stage/plan inventories: PC 15, Jetson 10, Pi 2 units. Configuration differences
  zero on every role; no gains, hardware authority or source-mode changes.
  New Jetson release links reuse the retained external YOLO store and canonical
  native parser (SHA256 48eaa5e916ee4835d3998cc63dab8f3b7e3801891b3f80c56df7a20cb81f7ee3).
  No model bytes, previous releases, recordings or rollback data removed.
- Clean managed validation: PC 253 passed,1 platform skip,5 subtests,8.63s;
  Jetson 260 passed,10.52s; Pi 51 unittest passed,2.365s. Check-only CLIs:
  PC 9/Jetson 4/Pi 1; systemd verification and native dependency checks passed.
  These managed suites include extra non-HUD contracts compared with the preceding
  isolated candidate run. No new GPU/video/serial/GPIO owner started by validation.
- Sequential activation PC -> Jetson -> Pi restored only each previously active
  software set. Automatic activation verification and subsequent repeated verify
  passed. Actual cwd, installed source, unique owner and unit-byte checks match
  deploy-78; zero automatic restarts and no drop-ins. All inactive physical,
  serial, bridge, HIL and camera units remain inactive with MainPID0.
- Repeated live health: Jetson 6089 frames,58.283 cumulative pipeline fps;
  3084 return frames,29.519fps (startup included). Pi video30.158fps,
  perception30.197Hz, overlay-build p95 5.027ms/max6.624ms, SIM-ONLY, FF active,
  all eight receiver-only HUD elements present. Earlier startup window had
  max17.528ms with p955.233ms; not hidden or treated as sustained 60Hz acceptance.
  PC software SIM tracking, invalid messages0,7 missed periods/7121 ticks.
  Panel authority and applied SIM control remain separate facts; displayed
  MANUAL panel authority is not rewritten to infer controller authority.
- Passive native live visual check reused existing PC window plus perception SUB:
  12.193s,13 screenshots,706 samples, exactly one track in every sample.
  PC frame00/frame06 and Pi Wayland compositor capture inspected: changing
  rendered scene, one native accepted box/label, no Y/P prefixes, full usable
  edge tapes with separate corner, compact bottom rows and active FF pair.
  Pitch zero visually meets the rendered horizon; no interior diagnostic banner,
  receiver target duplication or clipped status observed in those captures.
  Menus/stale/emergency/edge scenarios remain deterministic offline checks,
  not claimed live interactions; dense targets and long endurance are not qualified.
- Read-only reference audits on all roles show only deploy-78 installed-unit/
  running-process source references. Authoritative manifests remain
  `deployments/managed/{pc,jetson,pi}-current.json`. Device evidence is
  `deployments/managed/deploy-78/<role>/`: validation, activation, verification,
  rollback and audit receipts, PC `live-visual/`, Pi `live-display.png`.
  Local mirror `C:/Users/Lab412/idcs-dev/deploy-78-evidence-20261009/`.
- Deployment/UI guides updated in a separate documentation receipt commit;
  product tag remains immutable. Repository objects and receipt are synchronized
  to retained device Git stores without advancing/resetting development trees
  or restarting services for docs. No push requested/performed. Latest telemetry
  is still not frame-joined; real fisheye distortion/calibration, physical wiring/
  RS485, switch operation, HIL handover and production timing remain separate gates.

### 2026-10-09 - compact target labels and menu information audit (not deployed)

- User requested shorter target information and a list of useful HUD information
  versus always-visible readouts to remove from menus. Implemented display-only
  label format `TGT drone #7 ~12m R1 0.80`, shared across accepted/native/shadow
  GPU metadata. `COAST` replaces detector confidence when carried by tracker.
  Removed long threat words from default labels; full risk/range/rank/confidence
  assessments and control/selection semantics remain unchanged. Estimated range
  marked with ~; redundant .0 removed. No receiver target-fact duplication.
- Documented menu audit as a proposal, not a menu behavior change: remove only
  repeated healthy-state readouts, preserve actions/confirmations, transition
  progress, source-specific identities, diagnostic freshness/raw GPIO details,
  and access when the status bar is hidden. SIM and Jetson control status or IDs
  must not be treated as the same fact. No new permanent diagnostic stack added.
- Local deterministic regressions: 115 passed/11 optional-platform skips,2.58s.
  Tests cover compact length, selected/unselected/native/shadow paths, ID/rank0,
  missing facts, all threat levels and unchanged assessment metadata. Guaranteed
  synthetic PC fixtures13 scenarios x4 resolutions reviewed at720p and360p edge;
  60 changing CPU frames/size pass15ms gate (not device/native GPU/performance
  qualification). Evidence `C:/Users/Lab412/idcs-dev/compact-label-qa-20261009/`.
- Working-tree follow-up to product b14a348 and receipt f06e8c2; not committed,
  synchronized or deployed. Live deploy-78 remains unchanged. No service restart,
  new video/GPU/GPIO/serial owner or physical command. Journal updated.

### 2026-10-09 - rank corner badges, mandatory safety HUD and slow-return warning (not deployed)

- User approved the keep/remove audit with explicit persistent E-stop/fire state,
  approximate range, rank only with multiple targets, and a <20fps/>1s warning.
  Replaced all rank text with GPU-owned filled lower-right corner badges for
  multiple accepted V2 targets. Numeric rank (including0) inside green/amber/red
  assessment fill; unknown assessment gray. Separate bounded16-slot metadata
  chunks preserve accepted geometry/identity and cover35 ranks in tests. No rank
  for one accepted target or missing rank; <10px unreadable badges are omitted.
  Raw/rejected objects are not resurrected and no CPU frame copy is introduced.
- Compact label now `TGT drone #7 ~12 m 0.80`, with COAST on tracker-only updates.
  Range always explicitly estimated in GPU and Pi target-list text. User reports
  size-based estimate ~0.68 of real range before real-drone calibration; no
  compensating factor, ground-truth injection or calibration claim applied here.
  Risk/rank/range/confidence metadata and selector/control algorithms unchanged.
- Pi always draws authority, fire, E-stop clear/active/unknown, selection policy
  and recording (including REC OFF). Menu/notice layers cannot obscure the safety
  strip or emergency/fire alerts. Unknown/unreadable fire-arm contact is fire --,
  not switch-off inferred from darkness. E-stop overrides normal indication;
  raw contact/lamp validity and reason diagnostics remain available on Panel.
  Removed obsolete Display hide/detail options; old preference file preserved
  but values ignored. This is drawing only: no GPIO permissions/lamp policy changes.
- Removed System steady mode/completion repeat, Status panel-authority repeat,
  and steady decoded fps on PC/Pi HUD and Video menu line. Keep Mode/Recording/
  Target type/lock/Use planner actions, transition stages/errors, video age/loss,
  other producers' rates and source-specific diagnostics. Panel lamps are not an
  authority-readout substitute. Applied SIM catalog IDs/status remain distinct
  from Jetson tracker/controller data; do not collapse them to remove repetition.
- Shared ReturnVideoHealth uses same-host monotonic decoded callbacks, a fixed
  one-second counting window and one-second startup warm-up, followed by LOW VIDEO
  FPS when rate stays <20 for >1s. Healthy recovery clears; missing/lost video and
  reconnect reset slow-rate timer. Duplicate/out-of-order callbacks ignored;
  UI redraws of retained frames cannot inflate rate. Pi callback/UI sampling is
  lock-protected. Alert is display-only and does not measure controller latency,
  change source cadence, grant authority or qualify production timing.
- Final supported local regression881 passed/34 skipped/2 established exclusions/
  20 subtests,39.69s,exit0; four GI streamer modules excluded as before. Final
  local JUnit `rank-safety-regression-02-20261009.xml`. Device contracts final
  host-tests-03: PC251 pass/1 platform skip/8 subtests,2.30s;
  Jetson259 pass,2.88s; Pi61 unittest pass,2.261s. Includes rate threshold20/30/60,
  sustained10/15, transient dip, startup/loss/recovery/duplicate and menu z-order.
  Initial test missing missed_frames and fixture's unset border-color read for a
  filled badge were corrected; failed artifacts retained, not native failures.
- Controlled visual fixtures17 scenarios x4 sizes include multi-target ranks,
  slow video, fire pressed with menu and E-stop with menu. PC/Pi actual backend
  screenshots visually inspected; metadata GPU drawing is mocked, not a new
  native GPU live acceptance.60 changing CPU frames/size, all15ms gates pass:
  PC p95 ms360p/720p/1080p/800x600=2.466/3.696/5.230/2.694;
  Pi=3.802/4.313/6.905/4.677. Pi excludes native blend/decoder/cadence sampling;
  PC includes receiver frame copy/render. These are not end-to-end latency or
  sustained inference/control-rate qualifications.
- Owners checked before tests. Isolated source only at each host
  `deployments/rank-safety-20261009/source`, base receipt f06e8c2 plus dirty delta.
  Final tested code payload delta-03 SHA256
  966ea5d26b93ce41d90d50bacdf10a78a86f65b374193d4c9adcd11f01c37a6f.
  Device evidence host/jetson/pi-tests-03 and pc/pi-qa-02; local mirror
  `C:/Users/Lab412/idcs-dev/rank-safety-evidence-20261009/`.
  Later docs-only edits do not alter tested behavior. No extra GPU/video/GPIO/
  serial owner, service restart or physical command. Live clean deploy-78 is
  unchanged; motor/bridge/serial/HIL remain inactive. Not committed or deployed.

### 2026-10-09 - plain rounded range and authorized deploy-79 preparation

- User requested removal of the approximate range marker and authorized commit
  and deployment of the pending UI changes. GPU selected labels and Pi target
  lists/picker show whole metres, e.g. `12 m`, without `~`. This is formatting
  only: estimator, calibration, distance provenance and full-precision V2 data
  remain unchanged. The reported size-based bias remains unqualified.
- Supported local regression:881 passed/34 skipped/2 established exclusions/
  20 subtests,41.03s,exit0. Four GI streamer modules remain excluded on Windows.
  JUnit `C:/Users/Lab412/idcs-dev/deploy-79-local-tests-02-20261009.xml`.
  First run caught the old Pi decimal-range assertion; corrected expectation
  additionally verifies42.4m data survives display as42m. Failed evidence kept.
- Existing deploy-78 verified on all three hosts before staging: unique stable
  software owners, no restarts; hardware/bridge/serial/HIL inactive. PC SIM stays
  active. deploy-79 will include the offline-verified rank, mandatory safety,
  menu and decoded-cadence changes above; live acceptance follows separately.

### 2026-10-09 - deploy-79 activation and live display acceptance

- Code a98242889a0e941de0ee1561a5581fe8fa1e0493, tag deploy-79. Reviewed18-file
  product change includes the pending compact-label/rank/safety/menu/cadence work
  and the user's plain whole-metre range choice. Required co-author trailer.
  Committed source staged as clean detached releases on PC39.68, Jetson0.5 and
  Pi0.3. Retained model store/parser links reused, no asset overwrite/deletion.
- All-host managed plan reports zero semantic config changes. Clean-release
  validation: PC262 pass/1 platform skip/8 subtests,8.06s; Jetson270 pass,10.59s;
  Pi61 unittest pass,2.639s. Check-only CLI counts9/4/1; systemd unit validation
  and Jetson parser/model asset/dependency checks pass. No added runtime owner.
- Sequential activation PC -> Jetson -> Pi and repeated verification passed.
  All27 installed units and every active process use IDCS-releases/deploy-79;
  no drop-ins, duplicate module owners or automatic restarts. Actual active
  PC PIDs panel3644480/recorder3644481/UI3644540/streamer3644549/controller3644600/
  relay3644659/modeagent3644689; Jetson DS1858359/operator1858385/recorder1858403;
  Pi GPIO57320/display57343. Unit/process reference audits only name deploy-79.
- Post-warmup Jetson8293frames: pipeline58.252fps, return29.516fps. Pi video
  29.843fps/perception30.030Hz, overlay p95/max5.951/11.491ms, SIM-ONLY/FFactive.
  PC software controller9003ticks,5 missed periods, invalid messages0,tracking.
  These are bounded live media/owner checks, not endurance/hardware qualification.
- Passive12.30s PC capture:13screenshots and713Jetson snapshots, all exactly one
  GPU track; no extra decoder/control publisher. Existing Pi compositor capture
  visually confirms mandatory ARMED/fire off/E-stop clear/PLANNER/REC strip,
  SIM tracking and FF. Native compact labels appear once; no single-target rank.
  This canary's GPU track was unselected: selected range and multi-target native
  badge rendering are verified by deterministic contracts/previews, not claimed
  newly exercised by this live run. No forced target/source/panel-state change.
- Clean-release controlled fixtures17 scenarios x4 sizes,60 changing frames/size:
  all15ms CPU-render gates pass. PC p95ms360p/720p/1080p/800x600=
  2.452/3.480/5.774/3.133; Pi=3.852/4.900/5.501/4.076. Multi-target `12 m` and
  solid corner ranks plus E-stop above menu inspected. GPU drawing mocked; Pi
  excludes native blend/decoder. Not frame-joined or end-to-end latency evidence.
  First optional renderer invocation lacked release PYTHONPATH, failed before
  opening any runtime resource; corrected explicit import path. Harness report
  hardcodes dirty_source=true (not a Git measurement); managed source-cleanliness
  checks and per-source SHA256 are the provenance evidence. Earlier runs retained.
- Receipts/backups/screenshots/fixtures at each host
  ~/Desktop/project/deployments/managed/deploy-79/<role>/; selected evidence mirror
  C:/Users/Lab412/idcs-dev/deploy-79-evidence-20261009/. Current manifests updated.
  deploy-78 sources, trials, recordings and exact rollback unit bytes retained.
  Software SIM stays active; motor/bridge/serial/HIL/camera remain inactive.
  No physical command, hardware acceptance, calibration or network push.

### 2026-10-09 - Simulator Single/Swarm nested menu implementation (pending deployment)

- User requested a scene choice nested under Simulator and a live switch to
  Swarm. Added optional `scene=single|swarm` to Simulator set_mode commands;
  parser/agent reject scene values for other source modes. PC action allowlist
  now includes only the existing software Swarm target's start action.
- Internal sim_swarm variant shares ordered stop/start, unique fresh source
  frames, return-health readiness and rollback gates. Agent externally reports
  mode=sim plus actual sim_scene; Pi exposes System/Mode/Simulator/Single|Swarm,
  with current marker and Cancel-first confirmation. HIL/motor/offline/pending
  acknowledgement guards remain. Swarm rollback restores the exact scene.
- Existing Single preset consumes synthetic observations; existing Swarm preset
  consumes Jetson detections. Swarm therefore uses the matching visual catalog
  for locks, never similarly numbered simulator truth IDs. Locks clear across
  source/scene restart. No new controller tuning or GPIO authority.
- Local focused88 pass/9 optional Pi dependency skips,4.92s. Full supported
  regression889 pass/36 skips/2 established exclusions/20 subtests,41.67s,exit0;
  four GI streamer modules excluded on Windows as before. Local JUnit
  sim-scene-full-20261009.xml. Isolated native-device UI/menu contracts:
  Jetson261 pass,4.42s; Pi63 unittest pass,2.723s, including new nested scene,
  Cancel and current-state behavior. Jetson native agent/protocol/target-authority/
  deployment contracts88 pass,6.71s,agent-tests.xml. No runtime owner or service restart.
- Isolated source at deployments/sim-scene-20261009/source, base8897f69 plus
  reviewed dirty payload; delta SHA256
  bcec4d2f3385897444ab866321f8b013a73c4e1a70a3c92b532233377b396a6d.
  Explicit one-time deploy-80 config review added for the sole sim_swarm mode
  addition; full before/after semantic hashes reject any unrelated config drift.
- Existing deploy-79 all-host verification passed before tests: stable unique
  owners, no automatic restarts, PC single-target SIM active, physical/camera/
  bridge/serial/HIL inactive. Commit approval requested for managed deployment;
  running source was not edited in place and Swarm has not been switched yet.
  Target-ID display removal is a separate outstanding UI change, not claimed here.

### 2026-10-09 - approved deploy-80 and live Swarm canary follow-up

- User approved commit/deployment. Product62f13e1187d7c3120a88417fa05858e8cb5d230e,
  tag deploy-80, staged/validated/activated sequentially PC -> Jetson -> Pi.
  Exact full-config review accepted only operator.modes.sim_swarm addition.
  Native assets reused. Clean-release gates: PC270 pass/1 skip/8 subtests9.20s,
  Jetson280 pass11.43s, Pi63 unittest3.205s; check-only CLIs9/4/1. No physical units.
- Bounded operator command set_mode(mode=sim,scene=swarm) succeeded;52 request/
  status records, final mode Simulator / Swarm ready, no busy/pending/hardware
  authority. Live source units Swarm streamer/controller active; Single off.
  Actual source/unique owners/source cleanliness and Jetson/Pi media checks pass.
- Optional post-scene helper authoritative-manifest mutation was rejected by
  safety review. Removed those writes; evidence-only verifier leaves deployment
  activation/rollback/current manifests untouched. No indirect retry of manifest
  writes. Post-scene evidence is separate, not a claim that initial PIDs remain
  current. Helpers retained outside runtime source in release installer folders.
- Passive12.249s PC return canary:13screenshots,690Jetson snapshots, track-count
  histogram0:301/1:339/2:50. Native compact labels present. This is scene/transport
  evidence, not model quality or successful swarm-engagement qualification.
- Canary caught Pi missing attitude/control HUD: new visual target catalog's
  detector session was incorrectly used to validate simulator HUD pose session.
  Candidate correction publishes separate fresh sim_hud_session from PC catalog,
  keeps visual locks tied to their own identity and retains fail-closed missing/
  stale session behavior. No bypass of timestamp/freshness/session checks.
- PC passive checker rejected last_reason=coasting, although its active Swarm
  controller was valid (5561ticks, invalid messages0). Candidate media gate now
  permits coasting/idle_return/target_switch_hold, all normal dynamic scene states;
  it still rejects clock_unavailable and other timing/pose faults. Controller
  behavior, detector outputs, PID/FF tuning and all physical authority unchanged.
  Follow-up release81 will be clean-validated before activation; do not edit80.
- Corrective local supported regression:895 pass/36 skips/2 established exclusions/
  20 subtests,43.28s,exit0. Four GI streamer modules excluded on Windows as before.
  JUnit outside source:deploy-81-local-tests-20261009.xml. Regression covers separate
  SIM HUD identity, stale-session fail-closed behavior and dynamic media health;
  clock_unavailable remains rejected.

### 2026-10-09 - deploy-81 accepted, Swarm left running

- Product0ce7a110612b269de75d96bd45115c21300e5cbe,tag deploy-81. All three
  clean releases staged with zero config changes; retained native assets linked
  without overwriting existing paths. Native release gates:PC271 pass/1 skip/
  8 subtests9.12s,Jetson281 pass11.58s,Pi64 unittest2.907s;check-only CLIs9/4/1.
- Sequential PC -> Jetson -> Pi activation passed with automatic rollback ready.
  Swarm active set preserved; Single,camera,HIL,motor controllers,bridge and serial
  remain inactive. Installed units and actual process cwd all use deploy-81;
  tracked sources clean,unique module owners,no drop-ins,no automatic restarts.
  Active PIDs:PC streamer3702927/controller3702983/UI3702911/panel3702850/
  recorder3702851/relay3703034/mode-agent3703060;Jetson DeepStream1883572/
  operator1883600/recorder1883618;Pi GPIO58249/display58272.
- Bounded evidence-only Swarm verifier passed on all hosts after activation,
  without modifying activation/rollback/current manifests. Helper SHA256
  5e48526711fe46dea9c1780040e83b03f4b3c14352a465cc2253db24cd4f76c2,
  retained in each release installer/deploy81_scene_ops-readonly.py. Standard
  activation verification wrote current manifests normally for this release.
  Reference audits point only to deploy-81; no sources/assets/evidence deleted.
- Live Jetson4626frames56.625fps,2366returnframes28.961fps. Pi29.8975decodedfps,
  30.1514perceptionHz,overlay build p95/max6.201/10.426ms; inventory includes
  reticle,tracking,FF,attitude,control,parallax,source,freshness. PC5460ticks,
  5706snapshots,invalid0,missed periods2,last tracking; coast/idle return are normal
  loss states, not successful engagement. Brief startup clock/pose inhibition
  remains visible; this deployment does not qualify timing or controller tuning.
- Passive PC12.304s capture:13images,691snapshots,track-count histogram
  0:497/1:159/2:35. Multi-track samples use verified source identity and actual
  YOLO/NvDCF catalogs; no SIM truth injected into visual tracking. Detection
  loss is substantial in this short canary; no detector efficacy claim.
  Visual PC/Pi captures confirm restored tapes/control/FF and mandatory Pi safety
  strip; latest HUD is not an exact return-frame join or qualified transit age.
- Evidence:deployments/managed/deploy-81/{pc,jetson,pi}/ on each host, including
  validation/activation/verification/audit,swarm-verification-readonly.json;
  PC swarm-live-visual/;Pi swarm-live-display.png. Local mirrors outside source:
  idcs-dev/deploy-81-evidence-20261009/. Physical menu/lamp/motor acceptance is
  deferred. Target-ID presentation removal remains a separate pending UI task.

### 2026-10-09 - pending Swarm scoreboard, Single aim error and score-reset menu

- Implemented one receiver-owned upper-left metrics strip below the heading tape
  on PC and Pi, mutually exclusive by explicit SIM scene. Swarm shows HIT/BREACH/
  LIVE from simulator outcome counters (not accepted detector count); Single shows
  signed raw parallax-adjusted yaw/pitch bearing error in degrees. No KF prediction
  substituted. Diagnostic residence plus source capture-age upper bound <=250ms;
  missing/stale/non-tracking measurements display ERR --. Latest telemetry remains
  unjoined to return video and transit unqualified. GPU target text reserves this
  strip; no duplicated target labels/boxes or new controller input.
- Simulator CamState carries typed scene/score; existing display-only HUD relay
  forwards it with source-session/sample freshness guards. Camera/HIL cannot show
  synthetic score. Swarm population may exceed visible/recognized targets by design.
- System -> Clear Swarm score appears in Swarm only, Cancel-first confirmation
  frozen to the SIM producer session. Jetson refuses stale/wrong mode, busy/pending,
  offline or motor/HIL states; existing acknowledged PC polling channel delivers a
  narrow clear_score task. PC worker never executes that verb as a service action.
  Bounded2s loopback REQ/REP to current renderer, default127.0.0.1:5580 (optional
  operator.sim_score_endpoint), session/client/task identity and high-water receipts
  prevent stale/duplicate clears. Match epoch acknowledgement before claiming success;
  timeouts report outcome unconfirmed. No service restart/motion/serial/GPIO write.
- Clear starts a score epoch, zeros eliminated/breached and sets spawned to current
  active population. Preserves active objects/positions/dwell, RNG, schedule, next ID,
  camera pose, locks and recorder history; appends score_reset event. No data deleted.
- New files tracked in this work record:common/sim_score.py (contracts/formatter/
  render-thread reset handler),pc/sim_score.py (bounded loopback client),
  tests/test_sim_score.py (deterministic regression). Their final SHA256 respectively:
  0305f1309d8e3ca07cc5e224c1a3bf00c68a3e1e276decd9fd6ba6f4e2498fb9,
  f198b717407143e7b8d3e499db35c8280b1f5bb4642e307b0b83e1f8d7a45f03,
  f4e56e2f84721c255d5a78ce1c235bf0bfb930fc15c63fcdfbe3ba47d576099d.
- Full supported local regression907 pass/38 skip/2 established exclusions/
  20 subtests46.56s,exit0; four GI streamer modules excluded on Windows as before.
  JUnit swarm-score-final-full-20261009.xml outside source. Visual QA caught degree
  signs lost by Windows shell encoding; replaced with ASCII Unicode escapes.
  Post-fix local score contracts7 pass/1 optional Cairo skip1.24s; native full UI/
  agent/PC contracts PC317 pass/1 skip/8 subtests6.21s,Jetson322 pass7.54s,
  Pi73 unittest2.960s,all exit0. Native PC CPU renderer/streamer telemetry checked.
  Tests include reset acknowledgement/retry on thread-owned bounded loopback
  sockets, source-session mismatch, stale confirmations, no service calls, locks,
  raw-vs-predicted errors, measurement ages, stale wire and shared render ownership.
- CPU-only synthetic previews21states x4resolutions per receiver, including score,
  clear/error/menu. Final90frame p95 PC640/1280/1920/800 widths2.808/4.392/6.440/
  3.409ms;Pi3.732/5.014/6.437/4.347ms;all <15ms. After glyph correction30frame
  p95PC3.149/3.867/6.314/4.084ms;Pi3.794/4.694/5.885/4.378ms. This qualifies
  CPU HUD construction only, excludes native video blend/transport/control latency.
  Synthetic PC/Pi error glyphs and Pi scoreboard/reset-menu images visually inspected.
- Native work isolated at deployments/swarm-score-20261009-01/source on all hosts,
  baseline1267922bfd92ef26da9f4822e96704d834ff1f9c plus dirty test payload. Final
  pre-glyph payload SHA25601ab7f26531df35784cd60059aafb7afcc0c894a6595c91be8f02c820d5619fe;
  two glyph-corrected files above subsequently copied/tested. Receipts in
  {pc,jetson,pi}-{final,glyph}-contracts;PC/Pi-{final,glyph}-preview. Local inspected
  mirrors:idcs-dev/swarm-score-preview-20261009/. Managed validation tool now
  includes score tests; no config values or hardware tuning changed.
- Running owners audited before tests and passively reverified after:all still
  deploy-81,Swarm active,stable unique owners,no overrides/restarts,physical/HIL/
  camera/bridge/serial inactive. Jetson117966frames58.098fps,return29.707fps;
  Pi30.1321fps/displayPID58272. No score-clear command sent to live pipeline.
  Changes NOT committed/deployed; physical menu interaction and live new-feature
  canary await explicit commit/deployment approval. Journal/docs updated locally.

### 2026-10-09 - approved deploy-82, live score reset and Single error accepted

- User approved commit/deployment. Product753339ef3b6ed482da02b98dd8022f69bf207c98,
  tag deploy-82; all three hosts staged with zero config changes. Existing models
  and native parser retained through checked asset links, no overwrite/deletion.
  Clean-release validation:PC284 pass/1 skip/8 subtests9.56s,Jetson295 pass11.87s,
  Pi73 unittest3.366s; check-only CLIs9/4/1. Sequential PC -> Jetson -> Pi
  activation and final managed verification/reference audits passed. Installed
  units and actual process cwd use deploy-82, tracked source clean, unique owners,
  no drop-ins or automatic restarts. All camera/HIL/motor/bridge/serial units off.
- One live clear_swarm_score request used the same operator-command path as menu
  confirmation, frozen SIM session334ee4fcc6194c84a5b220a8b0ed7606. Matching
  acknowledgement advanced epoch0 ->1; captured active1/spawned1/eliminated0/
  breached0. All managed owners and producer session unchanged, including recorder;
  existing recordings/history retained. No source restart or target reset from
  this command. Subsequent score growth visible on both PC and Pi. Physical
  joystick/confirmation interaction remains bench-deferred; native menu tests
  cover visibility, Cancel-first confirmation and stale-session rejection.
- Bounded ordered operator scene switches Single then Swarm succeeded with44/52
  request/status records and no motor authority. Single passive8s acceptance:
  402 fresh numeric raw-error samples,0 unavailable; example yaw-1.54deg/
  pitch-0.42deg, capture-age upper bound125.833ms + diagnostic residence29.518ms.
  PC/Pi captures show signed yaw/pitch degree glyphs; Pi tracking_error inventory
  and30.67decodedfps confirmed. Source switches deliberately restart the SIM
  session/clear locks and begin a new scenario, unlike counter-only clear.
- Passive Swarm PC12.237s/13screenshots:692Jetson snapshots, track-count histogram
  0:188/1:333/2:123/3:47/4:1. Single12.269s/13screenshots:699snapshots, all one
  track. Both receiver strips visible once without tape/target-label overlap.
  These are scene/UI/transport canaries, not detector-quality, controller-tuning
  or successful swarm-engagement qualification. Single retains its existing
  synthetic-observation controller; its readout does not measure YOLO efficacy.
- Swarm restored before final standard managed verification. Final active PIDs:
  PC streamer3744280/controller3744335/UI3744278/panel3744214/recorder3744215/
  relay3737953/mode-agent3737977;Jetson DeepStream1897117/operator1895744/
  recorder1895762;Pi GPIO59012/display59035. Final Pi29.8584decodedfps,
  30.2114perceptionHz, overlay build p95/max7.067/8.868ms, swarm_score inventory.
  Jetson2419frames53.482fps/1231returnframes27.217fps. PC3079ticks/3314snapshots,
  invalid0/missed periods1/last coasting. Startup clock/pose/identity inhibition
  and dynamic tracking/coast/idle-return remain reported, not suppressed.
  Latest HUD is not exact return-frame joined; transit age remains unqualified.
- Standard tools/deployment.py verify writes current manifests with final owners
  as part of the authorized managed workflow; optional acceptance helpers write
  only separate evidence, never activation/rollback/current manifests. Helpers
  retained outside runtime source in deployments/managed/deploy-82/installer/:
  deploy82_score_acceptance.py and deploy82_scene_ops-readonly.py. Evidence under
  each host's deploy-82/{pc,jetson,pi}/ includes validation/activation/verification/
  reference-audit; PC score-clear-live.json,single-error-live.json,scene-switch
  receipts,swarm-live-visual/,single-live-visual/; Pi both live screenshots.
  Local inspected images:idcs-dev/deploy82-live-preview/. No useful assets,
  trial sources, recordings or rollback receipts removed. Target-ID presentation
  removal remains a separate pending UI task; hardware acceptance is not claimed.

### 2026-10-10 - target IDs internalized; native rank corner defect reproduced/fixed

- User corrected the previous unsupported live badge confirmation and requested
  both fixes. Internal IDs are retained in schemas/telemetry, cursor keys, stable
  tracker association and source/session-scoped commands; removed from native/
  accepted/shadow GPU labels, shared source text, Pi picker/preview/target-status/
  engagement alerts and agent lock/refusal/loss/release notices. Picker/status
  uses actual engagement_rank with multiple targets, never a renamed tracker ID.
  Presentation-only rank/range join requires fresh matching visual session;
  missing/wrong-session/SIM-truth data does not borrow detector facts. No control,
  perception, selection policy, recording semantics or hardware authority change.
- Passive12.279s current-return survey confirmed actual deploy-82 owners and
  rank publication:700snapshots, track histogram0:440/1:255/2:5. Multi-track
  frames included rank1; exact-size analysis found1eligible badge/4too-small/
  5unranked tracks. These suppression facts do NOT explain the missing fill
  when a numeral is visible, and are not native rendering acceptance.
  Evidence:PC deployments/rank-badge-survey-20261010-01/, copied locally outside
  source. No extra decoder/perception/controller publisher was created.
- New reusable source tool:tools/verify_target_osd_native.py. Control-free
  bounded GPU OSD fixture uses guaranteed accepted V2 tracks/ranks, no inference,
  camera, network or motor commands. Real PyDS metadata -> nvdsosd process-mode1
  -> captured RGBA pixels. Rejects an existing DeepStream/visual-lock/test owner;
  explicit output outside source. Diagnostic border override is test-only.
  Quantifies majority solid-color interior independently of dark glyph bounds;
  requires rank wholly inside fill. Native baseline1280x720 border_width0:
  green/amber/red fill fractions all0 despite visible numerals. Changing only
  border to1 gave.8875/.853125/.828125 and proved the fill cause.
- Product correction uses1px same-color border + opaque fill; native glyph's
  fixed inset/minimum raster height handled rather than proportional positive
  offsets that spilled below/right. Final direct candidate (no override):
  1280x720 solid fractions.859375/.834375/.828125; glyph bounds
  [305,308,310,319]/[625,308,630,319]/[947,308,950,319], all inside24x20fills.
  640x360 fractions.75/.666667/.520833, all numerals inside12x10fills. Small
  badge glyph/antialiasing occupies up to almost half its inner ROI, so majority
  solid-color gate is.50 plus independent whole-glyph containment. Actual before/
  after/accepted images visually inspected; not Pillow mocks. Single/unranked/
  tiny badges still omitted, including top-edge corners too small for a glyph.
  These fixtures qualify renderer pixels, not operational compressed-return
  join/transit, detector quality, controller tuning or hardware performance.
- Tests final:Windows focused161 pass/27platform skips6.54s; PC native CPU UI/
  agent/selection317 pass/1skip/8subtests5.82s,Jetson325 pass6.68s,Pi76unittest
  3.283s. Rank0, same-session presentation, cross-session/SIM/stale rejection,
  rank-only picker labels plus frozen original ID/session commands, internal
  selected/engaged IDs, ID-free alerts and unreadable corner omission covered.
  Obsolete native picker mock replaced with actual immutable TrackRow fixture.
  Initial Windows default temp ACL and remote wrong cwd/import failures retained
  as failed attempts; corrected with dedicated basetemp and explicit candidate
  PYTHONPATH/cwd, no product behavior bypass. New managed tests remain deterministic.
- Native testing isolated at deployments/rank-ui-20261010-01/source on all
  hosts, base12e68452a21e968081e6d84e51693b102e3eea51 plus reviewed test delta.
  Final tar SHA256b0ad4da0aa38017898b9e18fe1161ba2055056a32e5e9e37b27b4847ac34f6ef;
  native tool SHA256fabba5ccbe3a064f998f9d8518bb655eebaff46e187e04d79bf6dc0c9729cf36;
  final renderer SHA2569c68629dd3a3f1e6f4d4cb01738109a1911a9132a283e1a1ed6325c9e832a867.
  Native baseline/fixed/intermediate/final receipts and images retained on Jetson;
  final GPU dirs native-1280-accepted/ and native-640-accepted/; final CPU
  {pc,jetson,pi}-accepted-contracts/. Local inspected native images at
  idcs-dev/rank-ui-native-preview-20261010/accepted-{1280,640}.png.
- Each bounded native test paused only software idcs-deepstream-video.service
  after checking active units, then restored it in the wrapper's finally block;
  no second GPU owner stacked, no camera/HIL/motor/bridge/serial activation.
  Final restored DeepStreamPID2169549,NRestarts0,cwdIDCS-releases/deploy-82.
  Existing-release managed verification passed on PC/Jetson/Pi: unique stable
  owners, clean deploy-82 source, no drop-ins/automatic restarts, Swarm active;
  Jetson57.005pipeline/29.135returnfps,Pi29.9145decodedfps/p955.369ms.
  Standard existing-release verification refreshes normal host manifests after
  these intentional restarts; candidate source was never activated or edited
  into the running release. Trials/assets/recordings/rollback evidence preserved.
  Changes NOT committed or deployed; awaiting explicit approval for rollout.

### 2026-10-10 - deploy-83 target-ID/rank-corner managed rollout receipt

- User approved commit and deployment. Product commit
  eedb303180635c6fc20ad2a0ae976ec3077499b3, tag deploy-83, installed on PC,
  Jetson and Pi at IDCS-releases/deploy-83. Reviewed all16changed/added files;
  clean staged diff check. No push or development-checkout reset. Exact bundle
  and installer retained under deployments/managed/deploy-83/ on each host.
- Stage/plan captured15PC/10Jetson/2Pi units, zero config changes. Existing
  model store/parser retained and linked without overwriting assets. Clean
  immutable-release deterministic validation:PC284pass/1skip/8subtests,
  Jetson298pass,Pi76unittest. These managed suites differ from the earlier
  expanded candidate suites; counts are not a performance comparison.
- Sequential PC -> Jetson -> Pi activation and native managed verification
  passed. All installed/running unit source references audited to deploy-83;
  no trial override, duplicate module owner or automatic service restart.
  Swarm remains active; Single/camera/HIL/physical controller/bridge/serial
  remain inactive. No hardware commands or score-clear action issued. Software
  session restarts are normal activation, not score-preserving reset requests.
- Passive existing-window survey12.266s:697perception snapshots, histogram
  0:405/1:276/2:16,13screenshots. Additional bounded35.002s survey histogram
  0:1145/1:699/2:124/3:16,80multi-target-triggered screenshots. Neither adds a
  decoder, perception/control publisher or simulator-truth injection. PC
  ID-free labels and Pi HUD visually confirmed. Latest perception and return
  screenshots are NOT exactly joined; inspected images did not establish a
  clear compressed multi-target badge/glyph frame. That visual gate is not
  reported as passing, nor is this detector-quality/endurance acceptance.
- Reran guaranteed native OSD tests directly from immutable deploy-83, with
  ONLY existing DeepStream video paused, bounded child tests, finally restore.
  native-1280-accepted and native-640-accepted both passed, no border override:
  fill fractions.859375/.834375/.828125 and.75/.666667/.520833; every glyph
  inside its fill, actual images visually inspected. Renderer release SHA256
  63c773bd4408976894854d8884179aadaaf334de5896e59aaa86d8f0d5da3f01;
  candidate hash difference was solely Git-normalized line endings, confirmed
  with diff --strip-trailing-cr; tool hash unchanged. This is deployed native
  GPU pixel proof, not compressed operational-return/transit qualification.
- Restored DeepStreamPID2189964,NRestarts0,deploy-83 cwd. Post-native managed
  verification passed all3hosts and refreshed authoritative current manifests.
  Other owner PIDs:PC relay521481/mode521524/panel521304/recorder521305/
  UI521360/Swarm streamer521380/controller521429; Jetson operator2187445/
  recorder2187463; Pi GPIO61684/display61707. Pre-native final health:
  Jetson57.806pipeline/29.522returnfps,Pi29.9946decodedfps/p956.07648ms;
  PC14901ticks/16653snapshots/invalid0/12missed periods, tracking last reason.
  Cadence is a UI/media canary, not new controller/FF qualification.
- Evidence and helpers outside source:each host deployments/managed/deploy-83/
  {role}/validation.json,activation.json,verification.json,reference-audit.json;
  PC rank-live-visual/,rank-multi-live/; Jetson native-{1280,640}-accepted/ and
  native-acceptance-output.txt; Pi rank-live-display.png. Local inspected copies
  idcs-dev/deploy83-live-preview/. No useful trial/assets/recordings/rollback
  deleted. Current docs updated; physical menu interaction remains bench-only.

## 2026-10-11 — Local codebase review and documentation reconciliation

- Request: thorough code review, cross-reference documentation, update/remove
  stale entries and report issues. Reviewed local branch
  `v3-pid-hardware-verification` at initial HEAD `0818341` (deploy-83 receipt;
  product `eedb303`). Tracked tree initially clean. No SSH/service/GPIO/serial,
  motor or GPU activation; no runtime-code/config-value changes, commit or
  deployment. Last recorded host state remains evidence, not a new live audit.
- Checked process owners before tests. Windows Python3.14.4 baseline with the
  four GI/GStreamer-dependent streamer modules excluded: 909passed,2failed,
  39skipped,20passed subtests in49.10s. Failures: missing optional `trimesh`
  for the person-mesh test, and missing historical 20260908 plant-fit artifact
  for its validation regression. Neither was deselected to claim a green suite.
  Skips include native VPI/NVMM, Pi GI/Cairo and Torch; Linux/native/real-camera,
  physical-panel and motor qualification were not rerun.
- Static AST parse: all310tracked Python files passed (201production/tools,
  109test modules). Manually traced critical perception/selection, control and
  timing, bridge/serial, operator/panel/HUD, mode and deployment boundaries;
  spot-checked native parser/VPI lifetimes. This is not proof of every branch or
  a native compile. Reviewed current guides against templates/config/code and
  later journal evidence rather than treating old handoffs as current status.
- Six isolated deterministic defect probes passed (1.19s): R1bridge/serial
  missing overlays silently become empty config; R2slow Swarm score ACK hides
  fresh catalog and expires a valid operator lock; R3failed selector indefinitely
  reapplies old selection/range; R4controller converts loopback bind to0.0.0.0;
  R5deployment drift scan misses new config files; R6software SIM still inherits
  hardware gains and F6 quantization. These passes reproduce bugs, not corrected
  acceptance. Runtime fixes remain pending. Details/severity/source locations:
  `docs/codebase_review_20261011.md`. Also noted stale MKS parameter-file path,
  unused active-path ranging EMA setting and retained legacy helpers.
- Reconciled root/config/DeepStream overviews, perception/controller/config
  architecture, serial lifecycle/scheduling/IPC/inventory, Pi inventory,
  operations/deployment, operator/ROI status, camera calibration and tuning.
  Corrected NvDCF/ControlIntent ownership, implemented Argus metadata, later
  successful bounded FF trials, raw-step versus encoder pose, panel-only Pi,
  no automatic serial-service shutdown disable, internal IDs/rank UI and
  consolidated source paths. Explicitly documented open gaps rather than
  promoting desired behavior to implemented/qualified behavior.
- New tracked-intent documentation files: `docs/README.md` (current/history
  index), `docs/codebase_review_20261011.md`, and
  `docs/archive/controller-architecture-before-20261011-review.md`. The old
  controller document is preserved verbatim below an archive banner; other
  dated plans/handoffs are marked historical. Existing journal chronology,
  vendor PDF, historical DOCX files, trial sources/recordings/rollback data
  were not deleted or rewritten. Nothing was staged or committed.
- Post-edit targeted validation: 101passed in9.86s (95existing configuration,
  deployment, operator and tuning tests plus the six defect probes). All local
  Markdown link targets passed across38files; `git diff --check` passed.
  Documentation-only changes do not establish that the open runtime issues
  are fixed, or that native/camera/hardware gates now pass.
- Evidence outside source under `C:/Users/Lab412/idcs-dev/`:
  `review-20261011-tests-01.xml`, `review-20261011-repros-final.xml`,
  `review-20261011-postedit.xml`; harness
  `review-20261011/test_review_reproductions.py`. The first probe-development
  receipt includes an invalid range-provenance fixture, corrected before the
  final six-probe run; it is retained and is not a product failure. Existing
  external Pillow test dependencies were reused, no packages installed.

## 2026-10-11 — R1 strict bridge/serial configuration preflight follow-up

- User requested a fix for review finding R1. Local bridge and serial-service
  startup now load ordered YAML layers through `common.config.load_config_bundle`
  with required sections. A missing requested overlay, duplicate key or invalid
  YAML exits before runtime setup, rather than silently merging an empty layer.
  The legacy peer-sync helper is unchanged for its separate uses.
- The bridge's explicitly configured motor parameter file now fails if unreadable,
  malformed, missing its `motors` map or containing duplicate keys. The stale
  base reference to nonexistent `configs/mks_parameters.yaml` is now null; a
  persistent parameter write requires an explicit reviewed overlay. The
  checked-in `configs/bench/mks_parameters.yaml` remains available as reference
  data. Managed `bench/uncoupled.yaml` already set the parameter file to null.
- Moved bridge socket creation and signal-handler installation after `--check`
  validation. A successful check remains offline and cannot claim motor/serial
  readiness. No hardware service or serial bus was started in this follow-up.
- Added `tests/test_hardware_config_preflight.py`: actual managed check-only
  stacks, missing and duplicate overlays through both CLI paths, ordered merge,
  explicit parameter-file failure and offline-resource guards. Focused related
  suite: 54 passed in 1.82s.
- Wider Windows-supported suite with the same four GI/GStreamer-dependent
  modules excluded: 922 passed, 2 failed, 39 skipped and 20 passed subtests in
  48.02s. The two failures are unchanged from the review baseline: absent
  optional `trimesh` and absent historical 20260908 fit artifact. No new
  regression was observed. Receipt outside source:
  `C:/Users/Lab412/idcs-dev/p1-full-tests-01.xml`.
- Updated the review, config, serial and launch docs to mark R1 fixed locally.
  R2–R6 remain open. This is an uncommitted local source/config change; no
  release, remote sync, deployment or physical hardware qualification occurred.

## 2026-10-11 — R4/R3/R5 local follow-up (ranked first three P2 issues)

- User requested the first three issues by the previous priority order: R4
  controller bind isolation, R3 async selector expiry, R5 deployment config
  inventory. All work was local/offline; no service, GPU/video owner, serial,
  motor, SSH or hardware stack was started. No commit, sync or deployment.
- R4: `jetson.control.video_runtime._bind` now validates and preserves the
  configured TCP host/port. Loopback stays loopback; LAN and explicit wildcard
  addresses remain intentional. Added invalid-address and host-preservation
  tests. Live firewall/socket reachability was not audited.
- R3: `AsyncDeepStreamTargetSelector` now applies a completed result only for
  the same nonempty tracker session and clock domains, ordered frame/source
  times, and both source-observation and local-result ages within the existing
  `swarm_eval.learned_model.max_result_age_ms` limit (150 ms in base config).
  Worker error clears the cached result; stale policy selection and range
  assessments no longer transfer to fresh frames. Synthetic tests cover valid
  short reuse, expiry, source/session mismatch and error. Independent operator
  lock on the current frame is retained. Live DeepStream qualification remains.
- R5: deployment plan now scans the union of old/candidate `configs` `.yaml`
  and `.yml` files. An added file requires an exact review policy, removals
  fail closed, `.yaml` keeps semantic review hashes and native `.yml` uses byte
  hashes. Focused tests cover added YAML/native profiles, changed native
  profiles, removal and review mismatch. Effective ordered config arguments
  in changed unit text still need human review; no arbitrary command parser
  was added.
- Focused regression: 75 passed in 13.18 s, including the planner integration
  guard added after the wider run. Windows-supported wider suite,
  excluding the same four GI/GStreamer-dependent streamer modules as the
  baseline: 933 passed, 2 failed, 39 skipped, 20 passed subtests in 42.32 s.
  Both failures are unchanged: optional `trimesh` absent and historical
  20260908 fit artifact absent. Receipt outside source:
  `C:/Users/Lab412/idcs-dev/p2-top3-full-01.xml`. Updated current review,
  architecture, configuration and deployment docs. R2 and R6 remain open.

## 2026-10-11 — deploy-84 reviewed fixes, managed three-host rollout

- User requested commit and deployment. Product commit
  `9ae987accc5502b28f47a31aefcd84b011e21670`, tag `deploy-84`, was
  staged and activated at `IDCS-releases/deploy-84` on PC, Jetson and Pi.
  The older `IDCS` development checkout on the PC remained clean/untouched;
  managed release objects are in `IDCS-runtime`. No Git reset/push to that
  unrelated checkout, deletion, trial cleanup or hardware actuation occurred.
- Deployment plans inventoried 15 PC, 10 Jetson and 2 Pi units. On each host,
  the sole config-value drift was `gimbal.parameter_file` from the nonexistent
  implicit `configs/mks_parameters.yaml` to `null`. The exact semantic
  before/after hashes were approved in retained external
  `deployments/managed/deploy-84/installer/deploy84-config-review.json`.
  No unit template or ordered config-argument change occurred. Bundle,
  templates, installer, plan, rollback and validation evidence were retained
  per host outside source.
- Jetson's first validation attempt failed before tests because new immutable
  releases omit ignored native assets. The existing `idcs-models/yolo` store
  and hash-addressed parser library were linked into deploy-84 exactly as in
  deploy-83; no model or binary bytes were rebuilt/replaced. Revalidation
  then passed. Managed offline validation: PC 284 passed/1 skipped/8 subtests,
  Jetson 298 passed, Pi 76 unittest. Additional release-tree regressions:
  PC 88 passed (R1/R3/R4/R5 and authority), Jetson 37 passed (R1/R3/R4).
  The broader Windows suite's two pre-existing optional-dependency/artifact
  failures remain recorded above; they were not called passing tests.
- Sequential PC -> Jetson -> Pi activation passed automatic and repeat managed
  verification; all three reference audits found only deploy-84 unit/process
  source references. Swarm stayed active. PC controller final read-only health:
  8730 ticks, 8992 snapshots, zero invalid messages, five missed periods,
  last reason tracking. Jetson passive health:57.671 pipeline/29.256 return
  fps; Pi:29.632 video fps and5.938ms p95 overlay build. Post-activation PC
  `ss` showed controller listeners15559,5571,15565,15566 bound to127.0.0.1,
  not0.0.0.0. These are bounded operational canaries, not detector-quality,
  exact return-frame latency or motor/controller qualification.
- Jetson serial, bridge, physical controller and HIL services remained
  inactive. Previous releases, rollback sources, recordings and asset stores
  were retained. Current manifests and per-host receipts live under
  `~/Desktop/project/deployments/managed/`; R2 score-job/operator-lock
  interleaving and R6 SIM/hardware-tuning coupling remain open.

## 2026-10-13 ??Software-SIM panel GPIO authority bridge (local, not deployed)

- Found that the PC `idcs-sim-panel` service always sent a synthetic auto-armed
  `ManualControlState` to the SIM controller. The Pi's real GPIO/joystick state
  went to the Jetson only, so SIM ignored GPIO12 auto enable, GPIO5 manual,
  E-stop, GPIO16 fire-arm, fire-button and joystick state even when the panel
  was present. The controller safety assembler already consumes those fields;
  it did not need a second set of SIM-specific gates.
- Added a Pi PUB mirror of its existing sampled manual state at
  `tcp://192.168.0.3:5580` and a PC SIM-only bridge subscription. On Pi
  transport connection, physical state takes precedence. Missing or stale
  physical samples produce a disabled SIM state and never silently restore
  synthetic authority in that bridge process lifetime. A configured Pi that
  never connects also holds disabled: service failure cannot be mistaken for
  panel absence. Explicit panel-less runs omit the physical endpoint and use
  the prior synthetic auto behavior after a short startup guard. Freshness
  uses PC receive monotonic time, not Pi timestamps; the
  PC controller input remains loopback-only. Jetson's manual-state PUSH and
  motor/HIL paths are unchanged.
- Confirmed no safety-lamp bootstrap cycle: GPIO12 uses the target-availability
  fire-control lamp, whereas the applied-tracking safety lamp powers GPIO16
  (fire indication only). This preserves the specified lamp semantics.
- Software-only verification: 86 passed, 3 platform skips, 5 subtests passed
  across SIM panel, Pi GPIO, indicators, controller safety and display suites.
  A real local TCP/ZMQ integration test exercised physical precedence and
  stale-stream fail-closed behavior. No Pi GPIO, camera, GPU or motor was used.
- This entry records the pre-deployment software checks. Commit and rollout
  evidence follows below. Physical switch acceptance still requires the user
  at the bench.

## 2026-10-13 ??deploy-85 PC/Pi SIM panel authority rollout

- Scoped product commit `6e93b0c8b3162221bf6e2a25f1de0b830467b30e`
  and tag `deploy-85` contain only the Pi manual-state mirror, PC SIM panel
  bridge, matching service/config, tests and panel documentation. Unrelated
  ROI/Swarm worktree changes were not packaged. Jetson remains on deploy-84;
  no Jetson code/service changed. No push was performed.
- Corrected the SSH diagnosis: the PC's non-interactive default-key probe did
  not offer the dedicated `~/.ssh/id_ed25519_lan` key and lacked its desktop
  GCR agent environment. Both the dedicated key and explicit GCR socket were
  verified to reach Pi without password. The Pi and LAN were not at fault.
- Managed stage/plan accepted exactly one reviewed semantic config addition:
  `rpi.runtime_control.sim_panel_pub_endpoint=tcp://192.168.0.3:5580`.
  Review digests: before `edac7b579c6e4be93772e9f854693e74ded4309a7bd87de2c03a1e10b928f49f`,
  after `ffdeebc75f5ac9b3b36f203114d9cc699e66b3197af3b9727b2a3d8a6bd49622`.
  The exact policy, installer, plan, validation, rollback and verification
  evidence are retained under each host's
  `~/Desktop/project/deployments/managed/deploy-85/`.
- Clean release validation passed PC 284/1 skip/8 subtests and Pi 76 unittest;
  local isolated panel tests passed 86/3 skips/5 subtests. Pi was activated
  first, then PC. Both managed post-activation verification and reference
  audit passed; active software services run from `IDCS-releases/deploy-85`.
  Physical/HIL/motor services were not activated.
- A bounded PC subscriber received 20 fresh Pi manual-state samples in
  0.96 seconds. After PC activation, the panel bridge had an established TCP
  connection to Pi `:5580`, zero restarts, and the SIM controller consumed
  fresh manual states with zero invalid messages. A subsequent Pi sample
  reported `manual_active=true`, and the SIM controller's reason was `manual`;
  the old synthetic panel could never produce that state. PC and Pi video/UI
  health passed the managed checks. This verifies live software propagation,
  **not** a deliberate physical switch-transition or fail-closed wire-loss
  acceptance test. Those remain for a bench-supervised check.

## 2026-10-14 - Scoped target-selection/menu release candidate

- Prepared a clean release worktree from `c60db12`, carrying only the
  source-scoped nearest-eligible Operator selection, current-frame range
  qualification and parallax expiry, and the Pi menu/foreground layout. The
  unfinished exact-frame ROI panel trial, HIL handover and unrelated Swarm
  experiments in the development worktree are deliberately excluded.
- Planner selection off now acquires the nearest visible eligible target with
  a current positive non-held range, retains manual/automatic target identity
  until loss grace, then reacquires. It never silently falls back to Planner.
  Single SIM uses its truth catalog; camera/Swarm use visual tracker identity.
- The Pi menu separates Targets, Operations and Information; joystick-left
  opens a one-target picker. Information replaces only the ordinary HUD; the
  foreground status strip includes source, authority, recording, E-stop and
  fire state and remains in front of the menu. No physical actuation path was
  added or activated.
- Clean-worktree Windows regression: 88 passed, 18 platform skips due missing
  Pi `gi`/Cairo. Python compilation and `git diff --check` passed. Native
  validation, visual acceptance, commit/tag, and managed activation are still
  separate gates; this entry is not a deployment receipt.

## 2026-10-14 - deploy-86 validation and camera-target rollback

- Scoped product commit `0cb6226` / tag `deploy-86` staged on Jetson and Pi.
  Exact config review approved only `camera.known_size_ranging.quality` on
  both hosts and the already deployed Pi-panel endpoint addition on Jetson's
  older deploy-84 baseline. Jetson reused the same canonical YOLO engine,
  Swarm engine and native parser links; asset bytes were not changed.
- Native managed validation passed Jetson 305 tests and Pi 78 tests, including
  the new menu foreground safety test. No Pi service was activated.
- Jetson activation found an active `idcs-camera.target` (the live camera mode
  had changed since the previous deploy-84 manifest). The installer restarted
  its member services but not the target, so readiness timed out on the
  target state and managed rollback ran (`rolled_back=true`). The old deploy-84
  software services were restored; a separate explicit start restored the
  camera target itself. PC camera UI remained active. Serial, bridge,
  physical controller and HIL target stayed inactive throughout.
- Corrected `restart_previous` to restore previously active Jetson software
  targets before services and to refuse any previously active physical/HIL
  target. Deterministic deployment regression passed locally (98 passed,
  13 Pi-platform skips across focused suites). This fix requires a new release
  tag and full native validation; deploy-86 is retained as failed evidence.

## 2026-10-14 - deploy-87 scoped camera/Pi rollout

- Installer correction committed as `2e6082f` and tagged `deploy-87`; the
  scoped product commit remains `0cb6226`. Both commits are on the isolated
  `release/deploy-87` branch. The original development checkout and its
  unrelated uncommitted ROI/HIL/Swarm work were not modified or packaged.
- Managed stage and exact semantic config review passed on Jetson and Pi. The
  reviewed changes were only `camera.known_size_ranging.quality` on both hosts
  and the already-deployed Pi-panel endpoint on Jetson's older baseline.
  Jetson reused existing model/parser assets without changing their bytes.
- Corrected native validation passed 305 Jetson tests and 78 Pi tests. Managed
  activation and readiness verification passed on Jetson first, then Pi.
  Jetson's camera target, DeepStream, camera controller, operator agent and
  recorder were active from `IDCS-releases/deploy-87`; Pi manual GPIO and
  display services were active from the same release. PC camera UI remained
  on deploy-85; no PC activation was needed for this scoped change.
- Activation health reported Jetson pipeline 52.9 fps and return 25.9 fps;
  Pi display 30.0 fps and perception 30.2 Hz. A read-only post-activation
  reference audit passed on both hosts. Physical serial, bridge, controller
  and HIL units remained inactive. This is software camera/display validation,
  not physical switch or motor acceptance, nor visual confirmation of the new
  menu layout by an operator.

## 2026-10-14 - Scoped display-only ROI panel release candidate

- Created an isolated release worktree from the deploy-87 receipt. Ported only
  Pi ROI menu/edge handling, loopback joystick and auto interlocks, exact
  return-frame identity support, ROI seed schema/cache and corresponding tests.
  The original development checkout retains all unrelated uncommitted work.
- In the opt-in trial, GPIO12 OFF in Manual selects the box and removes
  controller-facing manual authority; a readable OFF-to-ON edge requests the
  exact displayed frame for VPI tracking. A deflected joystick cannot resume
  manual motion after a lock or lost display lease. The ROI-SIM auto-follow
  lease remains disabled, so visual tracking does not move the camera.
- Clean-release local software checks passed 108 tests, 17 Windows Pi-platform
  skips and 5 subtests. This is not native Pi, live exact-frame, switch, or
  visual acceptance. The managed display unit does not enable the ROI trial;
  its separate Jetson return owner and panel wiring are not qualified here.
- Tagged candidate `deploy-88` (`88d1c3f`) staged on Pi. Exact config review
  approved only four opt-in ROI endpoint additions. Pi-native validation
  exposed one obsolete test fixture that bypassed display initialization and
  lacked its new ROI editor field. No service was activated from deploy-88;
  this failed candidate is retained for audit. The fixture is corrected in
  the next candidate rather than moving the already staged tag.

## 2026-10-14 - deploy-89 Pi display-only ROI software rollout

- Fixture correction `e6d33da` was tagged `deploy-89` and transferred as an
  incremental bundle. Managed stage and full-config semantic review passed for
  only the four opt-in ROI transport/lamp endpoint additions against the Pi's
  active deploy-87 source. No old release or evidence was deleted.
- Local scoped regression passed 108 tests, 17 Windows platform skips and 5
  subtests. Pi-native managed validation passed 78 tests and display check-only.
  The new pytest ROI suite could not run natively because pytest is absent on
  the Pi; it was run locally only.
- Managed Pi activation, subsequent verify, and reference audit passed. Both
  `idcs-manual.service` and `idcs-operator-display.service` are active from
  `IDCS-releases/deploy-89` with zero restarts. Verification reported about
  29.2 fps return video, 29.9 Hz perception and 3.4 ms p95 overlay build.
- The managed display command has no `--visual-roi-trial`, so ROI selection,
  exact-frame VPI handoff and physical switch behavior were not exercised or
  qualified. Jetson and PC services were not changed; no motor/HIL service was
  activated. A separately managed return-frame identity/ROI owner and physical
  panel repair/acceptance are still required before live ROI use.

## 2026-10-14 - ROI return owner and panel activation candidate

- User reported repaired switches and authorized deployment. Passive Pi probe
  received 61 fresh panel samples in three seconds. Manual was OFF, E-stop
  inactive and joystick neutral. GPIO12/16 were unreadable with their lamps
  OFF, which is the expected shared-power state; physical transitions remain
  an operator acceptance check. All Jetson motor/HIL units were inactive.
- Added the exact-frame Jetson GPU copy/cache and return RTP identity owner to
  the scoped release. A fresh SIM-only receiver status now names its video
  session, so the Pi's opt-in ROI menu works while the normal operator agent
  is paused. The Pi independently subscribes to isolated ROI port5597; its
  ordinary detector feed remains unchanged. Reports expose exact join counts
  and ROI workflow state for validation.
- The exclusive guard now supports a Pi display replacement and restores the
  existing display afterwards; it leaves the GPIO runtime running. Existing
  camera/video workloads are paused before the alternative GPU owner starts.
- Deterministic local regression:169 passed,19 platform skips. Native build,
  managed validation and bounded live return/seed acceptance are pending.

- Deploy-90 (`363eb08`) managed activation passed on Jetson and Pi after311
  Jetson tests,40 new ROI contract tests and79 Pi tests. New native GPU-copy
  adapter compiled; normal camera/display health passed before the trial.
- First trial launch failed before pausing services because the retained
  `/tmp/idcs-visual-lock-jetson.lock` was root-owned. Confirmed no holder,
  acquired its exclusive lock and changed only that file's owner to idcs.
  GPU/session processes remain unprivileged; a broader root launch was rejected
  by automatic approval review and was not used.
- Canary `idcs-roi-canary-20261014-02` verified4412/4412 input frames and encoded
  2132 return frames but mapped0 return identities. Pi correctly kept ROI
  unavailable. No seed or motion was issued. All prior software owners were
  restored. The return pipeline used videorate before encoding; the next
  candidate removes this timestamp rewrite, retaining its30fps drop gate and
  adding source/encoded PTS and join-failure evidence. Native validation and
  another live canary are required before claiming the fix works.
- Deploy-91 (`d1b71a6`) passed311 Jetson/79 Pi managed tests and activated with
  no configuration drift. Canary03 showed healthy~30fps Pi return but still0
  source/return joins. PTS diagnostics isolated a second mismatch: decoded
  `NvDsFrameMeta.buf_pts` differs from the batch `GstBuffer.pts` inherited by
  the return encoder. The next candidate binds the verified metadata to its
  same batch's actual buffer PTS, retaining strict exact keys without offset
  estimation. Canary03 was stopped and prior owners restored.
- Deploy-92 (`8f5c30c`) activated after the same managed checks. Canary04
  produced146 exact return mappings among1595 encoded frames, with54 Pi joins
  at the inspected sample. Inspection found the return-payloader probe omitted
  `BUFFER_LIST`, so fragmented frames' markers were never processed; the PC
  sender already handles both forms. The next candidate handles every RTP
  buffer/list fragment and binds at the final encoder input using that buffer's
  retained native frame metadata. No source-order or timestamp-offset fallback
  is used. Added a fragmented-marker regression and bounded stage-PTS evidence.
  Prior software owners were restored after the canary.
- Deploy-93 (`7c20b2d`) activated after311 Jetson/79 Pi managed tests. Canary05
  mapped3338/3338 encoded return frames, zero withheld/ambiguous, with exact
  encoder-input metadata binding. Pi still missed headers arriving after its
  output callback. The next candidate receives headers on an independent
  socket-owning worker, and can resolve late metadata only for the still-current
  decoded output. Superseding/invalid outputs tombstone old RTP keys; image age
  remains its actual output time, not metadata arrival. A pending/accepted lock
  relies on the fresh same-session receiver status; a new seed still requires
  the exact current displayed image. Added late-header, stale/reused-key and
  worker-lifetime regressions. The prior software owners were restored.
- Deploy-94 (`5e3468d`) passed311 Jetson/79 Pi managed tests and activated.
  Acceptance fixture06 made an actual exact-frame seed, tracked29 accepted VPI
  observations (PSR~26,16 consistent features), and obtained55 Pi joins with
  zero unmatched outputs. The display then issued release despite healthy
  tracking: its start-of-tick clock sample could precede a new frame/status
  received concurrently, and two post-lock checks still required an exact
  image on every tick. The next candidate samples the clock inside the output
  lock, compares message age at consumption, and maintains initialized locks
  from fresh same-session status plus video/panel/E-stop gates. New seeds
  still require the exact current image. Added deterministic clock-race and
  stale-receiver regressions. Fixture input was software-only; actual GPIO
  transitions were not qualified. Prior owners were restored.
- Deploy-95 (`5e3e7c2`) activated after312 Jetson/80 Pi managed tests. Live
  software-switch fixture07 passed two exact lock/track/release cycles:
  302 selected display ticks,410 exact Pi joins and1 startup marker miss.
  Its second explicit selection used the visible tracked box after motion,
  never simulator truth. Pi guard exited0 and restored its normal display.
  Physical switch transitions remain an operator check. The final candidate
  adds Manual-OFF exit back to joystick menus and avoids drawing the Pi's
  fallback reticle/status over the GPU ROI overlay; panel, menu, E-stop and
  fire indications remain on top. Lock notices no longer expose frame IDs.

### 2026-10-14 — deploy-96 ROI panel acceptance and handoff

- Product commit `0b597f9` / tag `deploy-96`, isolated worktree
  `C:/Users/Lab412/idcs-dev/deploy90-roi`, branch `release/deploy-96`.
  The original dirty `idcs-dev/repo` and its unrelated work are preserved.
  Jetson and Pi now use `IDCS-releases/deploy-96`; PC ordinary services remain
  on deploy-85. PC trial source uses the clean `IDCS-build/deploy-96` snapshot.
- Managed native validation:314 Jetson tests and82 Pi tests passed. Final local
  focused validation:56 passed,17 platform skips. Sequential activation,
  final Jetson/Pi verify and reference audit passed. No motor, bridge, serial,
  homing or HIL owner was started. Prior software services were restored after
  acceptance; the Pi GPIO service remained the sole real input owner.
- Final acceptance `idcs-roi-acceptance-20261014-08` passed two explicit
  exact-frame lock/track/release cycles and Manual-OFF exit/menu restoration:
  303 selected display ticks,418 matched return identities,zero unmatched.
  The fixture injected software switch samples only; physical switch
  transitions remain unqualified. It selected real rendered pixels, then the
  visible tracked rectangle, never simulator truth. Pi guard exited0 and
  restored its display. Reports and guard receipts remain in each host's
  `deployments/idcs-roi-acceptance-20261014-08/` directory.
- Fixed verified integration faults across candidates90–96: return timestamp
  rewriting, encoder-input metadata association, omitted fragmented RTP buffer
  lists, late-header/current-output joining, UI-tick clock races, redundant
  post-lock frame gates, missing Manual-OFF menu exit and duplicate reticle
  ownership. New seeds still require the exact current displayed image;
  initialized locks require fresh same-session status and panel/video/E-stop
  gates. Loss never automatically reseeds. GPU owns ROI geometry/status;
  Pi retains panel, menu, E-stop and fire indications.
- Live physical-panel viewing session `idcs-roi-view-20261014-09` was started
  without a switch fixture, bounded1800 seconds. PC/Jetson/Pi each have one
  guarded transient unit named `<session>-<host>.service`. Initial healthy Pi
  sample:28.56fps video,29.19Hz observations,114 matched return identities,
  zero unmatched,source available,ROI enabled. Jetson mapped203/203 encoded
  frames at its earlier sample,zero withheld/ambiguous. Tracking was idle,
  awaiting operator selection. Return target is30fps at1280x720.
- Operation: Manual OFF opens joystick menu; Operations -> Visual ROI tracking
  (SIM); Manual ON enters selection. GPIO12 OFF moves the ROI,ON locks,OFF
  releases/reselects. Manual OFF exits the editor and restores menu navigation.
  This session is VPI-only/display-only: no camera controller or physical motion,
  no NvDCF handoff qualification. Real switch transitions, real-camera ROI,
  photon/transit latency, endurance and motor/HIL operation remain separate gates.
- Outside-repo helpers are retained locally under `idcs-dev/` and transferred
  to PC `IDCS-build/`: `roi_panel_session.py`, `roi_panel_probe.py`,
  `verify_roi_panel_display.py`, `prepare_deploy90.py`. Pi verifier/probe copies
  are in `deployments/managed/`. The coordinator defaults to deploy-96 and
  restores previous software owners on bounded expiry or stop. Explicit stop:
  `venv/bin/python3 IDCS-build/roi_panel_session.py stop --session
  idcs-roi-view-20261014-09 --release deploy-96` from the PC project directory.
  Native libraries are reused from `deployments/managed/deploy-90/native-build/`
  (unchanged source); model/parser bytes and all trial/rollback evidence remain.
  No GitHub push or deletion was performed.

### 2026-10-14 — ROI return smearing and status-row investigation

- Camera ROI integration deferred at the user's request. Investigation only:
  no product code, installed units, configuration, GPIO or motor authority was
  changed. The existing bounded viewing session09 continued tracking.
- Actual Pi Wayland screenshots01/03 confirm persistent coloured block/trail
  corruption around the moving target and speckling in static scene texture.
  These are pixel-quality failures despite healthy cadence/exact identities;
  prior acceptance qualified panel contracts, not clean displayed pixels.
- Independent CPU decoding of the Jetson's pre-network `receiver/return.h264`
  was clean. A12s passive outgoing capture while tracking saw4348 packets,
  359 markers,zero sequence gaps/incomplete fragments; decoded336 frames after
  mid-GOP startup, with clean boxes/text/scene. A separate12s Pi-ingress capture
  saw4320 packets,360 markers,zero sequence gaps/incomplete fragments; decoded
  355 frames after startup, again clean. Capture windows were not simultaneous;
  no byte-identical comparison or universal packet-loss claim is made.
- Pi UDP input/buffer-error counters stayed1195741 throughout these samples;
  they are historical totals, not current observed drops. Final Pi report:
  29.23fps video,30.20Hz observations,26230 matched return identities,zero
  unmatched,4.39ms p95 overlay build. This excludes neither application-level
  jitterbuffer drops nor decoder/converter/compositor faults. Smearing is
  localized after packet arrival on Pi; the exact downstream element remains
  unproven. No bitrate or jitter setting was changed on speculation.
- Confirmed overlap cause: `live_trial.decorate` burns quality text into
  `HudLayout.receiver_status`, while Pi `render._status_bar` puts Manual/fire/
  E-stop in that same rectangle. Screenshots show the panel row obscuring the
  quality line. Reticle ownership alone did not solve status-row ownership.
  Proposed correction: reserve the receiver row exclusively for Pi/PC panel
  state, give GPU ROI quality a separate bounded row, and verify their composite
  at multiple resolutions and with menus/alerts active.
- Next diagnostic gate: controlled single-owner Pi A/B, inspect actual
  jitterbuffer loss/late/drop counters and decoded pixels before conversion,
  then conversion/composition/sink output using this clean captured input.
  Compare hardware versus software decode and overlay disabled/enabled; do not
  stack an extra live decoder or assume more jitter/less bitrate is the fix.
- Evidence is preserved on PC under `IDCS-build/roi-return-*` and on source
  hosts under `deployments/idcs-roi-view-20261014-09/`; local PNGs and helper
  `idcs-dev/roi_smear_diagnostics.py` are outside the repository. Passive raw
  capture was bounded12s and never bound the video UDP port. All diagnostic
  capture processes ended; an input-waiting sudo attempt was explicitly
  terminated by its inspected PID. Existing GPU/video/GPIO owners stayed unique.

### 2026-10-14 — smearing workaround, UI ownership and bounded ROI catch-up

- Implemented in the isolated `idcs-dev/deploy90-roi` worktree on
  `release/deploy-96` (base receipt `17900c6`); original dirty `idcs-dev/repo`
  untouched. Changes are uncommitted. No installed unit, base configuration,
  compiled native binary, motor/HIL owner or production checkout was changed.
- GPU ROI quality now occupies `HudLayout.roi_quality` (the exclusive trial's
  unused upper-left SIM-metric region). The bottom receiver row belongs to
  Pi Manual/fire/E-stop; ROI mode/control-off remains on its separate bottom row.
  Multi-resolution geometry and actual tracking screenshots verify separation.
- Added Pi jitterbuffer loss/late/duplicate/pushed/jitter counters to display
  reports, distinguishing decoded cadence from packet integrity. Zero loss did
  not imply clean pixels. No permanent bitrate/jitter/decoder/QoS change on Pi.
- Controlled native stage tests (`pi-smear-isolate-20261014-01..05`) found clean
  decoded/converted/overlay CPU snapshots but failures in complete display
  graphs. Forcing converter mmap, software decode, disabling QoS, removing VUI,
  caps-only cadence and drop-only videorate were insufficient for clean real
  tracking. An idle clean screenshot was not promoted into acceptance.
  Failed candidates04..09, their native test logs and screenshots are retained.
- A guaranteed moving-colour GPU drawing fixture isolated video from learned
  detection/VPI acquisition. It emits no synthetic tracker observation or
  controller intent. Helper `roi_smear_fixture_receiver.py` lives outside source.
  Fixture/camera-only results were never counted as real ROI tracking acceptance.
- The trial encoder lacked nominal frame-rate caps after earlier videorate
  removal, producing invalid0/0 H.264 timing. `capssetter` now advertises the
  configured return fps while preserving original buffer PTS/NVMM properties.
  This corrects media metadata but alone did not solve active-tracking trails.
  The accepted visual-only workaround uses independent IDR pictures
  (`iframeinterval=1`, `idrinterval=1`), retaining hardware decode,720p30 target,
  20Mbps configured bitrate and exact native source/return identity binding.
  It removes dependence on inter-frame prediction; the exact internal codec/
  driver reference-handling defect is not claimed proven. Compression efficiency
  and fine-texture quality trade off against robust independent pictures.
- Independent pictures exposed a separate synchronous acquisition fault:
  trial21's cached replay spent170.57ms, then hit a measured184.84ms source gap
  and correctly lost tracking. `bounded_catchup` preserves the exact requested
  first image and latest image, sampling known intermediate images within half
  the existing gap budget. Real gaps, invalid identities/order/session/geometry
  remain visible to the unchanged tracker guard. No guessed timestamps, widened
  watchdog, interpolation, automatic reseed or simulator-truth input was added.
- Final candidate `IDCS-trials/roi-smear-20261014-10` is the same source snapshot
  on PC/Jetson/Pi. Trial `idcs-roi-smear-catchup-20261014-22` passed two explicit
  lock/track/release cycles and Manual-OFF menu restoration:302 selected display
  ticks,419 exact Pi joins,zero unmatched and zero lost/late/duplicate packets.
  Sampled6 of13 cached images across both seeds; first replay work61.35ms.
  Final sample27.92fps return (30fps target). Both actual tracking PNGs are clean
  of the observed coloured trails/speckles; quality/panel rows do not overlap.
  This is pixel/workflow acceptance, not object-extent accuracy or endurance.
- Local final contract suite59 passed/7 platform skips; nine bounded-replay
  tests cover exact first/last identity, real gaps, invalid intermediate frames
  and slow sources. Native candidate tests passed on all hosts; receipts are
  `IDCS-build/roi-smear-candidate-10-validation.{json,log}`. A direct pytest run
  without the required isolated `tests` namespace failed an import; the scoped
  validator rerun passed. Final native counts:104 PC passed/3 skips,106 Jetson
  passed/1 skip,49 Pi unittest tests passed. Earlier local Pillow/temp-directory and PC GstVideo
  availability failures were environment/test setup, not ignored product faults.
- Final acceptance used software switch fixtures only; actual GPIO transitions,
  production timing/photon latency, real-camera ROI, NvDCF repeated handoff and
  motor/HIL operation remain unqualified. Camera ROI integration is still next.
  Source/return timestamp claims remain exact identities, not a latency bound.
- Stopped trial22 and verified restored Jetson/Pi managed deploy-96 services.
  Started real-panel viewing session `idcs-roi-fixed-view-20261014-23`, bounded
  1800s, on candidate10, without synthetic panel inputs or drawing fixture.
  Each host has one guarded `<session>-<host>.service`; prior software owners
  restore on expiry/stop. PC ordinary viewer remains deploy-85. No permanent
  deployment or commit is implied. Stop via PC `IDCS-build/roi_panel_session.py`
  using `stop --session idcs-roi-fixed-view-20261014-23 --release deploy-96`.
- All reports/recordings/trials remain outside source. Final screenshots are
  PC `IDCS-build/pi-catchup22-{1,2}.png`, and local
  `C:/Users/Lab412/idcs-dev/pi-catchup22-{1,2}.png`. Updated outside-repo session,
  candidate preparation, capture, stage-isolation and acceptance helpers are
  retained under local `idcs-dev/`, PC `IDCS-build/`, and host
  `deployments/managed/`. No deletion or GitHub push was performed.

### 2026-10-15 — predictive-return investigation: receiver latency discards

- Investigated before camera ROI implementation. Original dirty `idcs-dev/repo`
  untouched; work remains in `idcs-dev/deploy90-roi` on `release/deploy-96`.
  Inspected actual PC/Jetson/Pi owners first. Prior bounded viewing had expired;
  ordinary camera services were running. All display/live tests used the
  exclusive bounded guards, preserved Pi GPIO and never activated motors/HIL.
- **Supersedes the earlier unproven codec/driver hypothesis.** The immediate
  demonstrated cause is local Pi `rtpjitterbuffer drop-on-latency` discards,
  not loss proven on the wire. Its `num-lost=0` does not count these discards.
  All-IDR prevents reference damage propagating; it does not fix packet delivery.
- Fixed-input Pi replay01 fed240 identical predictive AUs per variant through
  direct appsrc, hardware/software decoding, conversion, overlay and Wayland.
  All variants decoded240; screenshots were clean. Three aligned hardware YUV
  samples matched software decode exactly in the normal hardware-convert graph.
  The all-software-convert graph changed some upstream sample pixels and is not
  claimed byte-identical. Replay02 included local RTP/jitter/depay;240 hardware
  and239 software pictures decoded, clean screenshots. Fixture timestamps are
  explicitly synthetic; these are not source identity or latency qualifications.
- Live03 used unchanged trial source candidate10 with an outside-repo explicit
  GOP15 encoder wrapper, still720p30/20Mbps/no B frames. Two software panel
  cycles passed but pixels were corrupt. Exact VCL hashes showed receiver
  pictures matched sender bytes, while24 internal missing pictures were all
  IDRs. Sender had IDRs every15 pictures; receiver's refresh sequence had holes.
  A workflow pass alone was not promoted into video acceptance.
- Live04 traced simultaneous UDP-source/jitter-output sequence numbers and
  enabled jitterbuffer drop messages:10057 packets in,9866 out,191 explicit
  `reason=drop-on-latency` messages, yet `num-lost=0`, `num-late=0`. This exposes
  application-local loss after arrival, explaining clean passive captures and
  corrupted live pictures. Sparse CPU readbacks/traces add diagnostic overhead;
  no steady-state processing or photon-latency claim is derived from these runs.
- Causal A/B live05 changed only the receiver latency-drop policy to false.
  It passed two exact-frame lock/track/release cycles and menu restoration:
  353 matched returns,zero unmatched,301 selected UI ticks,28.15fps final sample
  (30fps target),17.39s fixture duration. No latency-drop messages. All435
  compressed pictures matched consecutive sender indices0..434 with no internal
  omissions, including29 IDRs at15-picture spacing. Live and software-reference
  decoding each produced435 pictures. Three same-PTS YUV comparisons had peak
  difference0,0,1 and no pixel difference above2. Tracking screenshots are clean.
  A short clean A/B is NOT permission for an unbounded production queue policy.
- Bounded alternatives were tested and rejected:60ms jitter with discards still
  enabled (live06) reported238 latency drops; a256-packet/1MiB non-leaky queue
  separating jitter delivery from identity/decoder work (candidate11/live08)
  still reported98 and failed the fixture's release gate. Its spurious145fps
  final sample is not an acceptance metric. The queue prototype was removed
  from working source; the candidate archive and failed evidence are retained.
  Live07 failed diagnostic graph setup before qualification (renaming a parented
  element did not redirect constructor lookup); not counted as a runtime pass.
- Retained source change only adds explicit local latency/too-late discard
  accounting through jitterbuffer element messages and the existing application
  bus watch, with regression tests. No larger jitter, extra queue, software
  decoder, encoder GOP change or disabled drop policy is retained. Existing
  tested all-IDR return remains the candidate fallback. Camera ROI is unstarted.
- Next safe replacement: preserve compressed reference-picture integrity,
  discard obsolete complete decoded images, and bound overload with explicit
  stale-pipeline recovery/keyframe reacquisition rather than arbitrary RTP
  fragment deletion. It still needs fault injection, queue/age measurements,
  end-to-end delay comparison and endurance acceptance before promotion.
- Local regression52 passed/8 GI-platform skips; `git diff --check` passed.
  Final telemetry-only snapshot `roi-smear-20261015-12` native validation:
  PC104 passed/4 skips, Jetson107 passed/1 skip (including new GI drop-counter
  tests), Pi49 UI/HUD/menu unittest cases passed. PC emitted the pre-existing
  GLib signal API deprecation warning. Receipt:
  PC `IDCS-build/roi-smear-candidate-12-validation.json`. No validation activated
  this source as an installed service.
- Evidence: PC `IDCS-build/pi-predictive-replay-20261015-{01,02}/`,
  `IDCS-build/idcs-predictive-live-20261015-{03,05}/`,
  `IDCS-build/predictive{04,06,08}-taps.json`, and source-host
  `deployments/idcs-predictive-live-20261015-03..08/`. Source/receiver byte and
  pixel comparison helpers plus all bounded session helpers remain outside the
  repo under local `idcs-dev/`, PC `IDCS-build/` and host `deployments/managed/`.
- Stopped the final trial. Read-only checks confirm Pi display/GPIO and Jetson
  camera/shadow-controller/operator restored active; bridge/serial/controller/
  HIL remained inactive. No installed unit/config, managed release or permanent
  deployment changed; no commit/push/deletion. Physical panel transitions,
  motor operation, camera ROI, endurance and transit/photon delay unqualified.

### 2026-10-15 — native GStreamer return loss recovery and RTCP feedback

- Implemented in the same uncommitted `release/deploy-96` worktree, base17900c6;
  original dirty `idcs-dev/repo` untouched. Checked current owners before each
  bounded guarded live trial. No hardware/HIL activation, GPIO input driving,
  driver/package update, native tracker rebuild, installed-unit edit or commit.
- New `common.return_rtp` shares AVPF RTP/RTCP sender/receiver builders between
  ordinary DeepStream, isolated visual-lock return, PC UI and Pi display.
  Receivers retain bounded jitter and decoded-frame dropping, enable `do-lost`,
  and use native `rtph264depay wait-for-keyframe=true request-keyframe=true` with
  explicit complete-AU caps. PLI feedback is implemented; RTX/FEC are not enabled.
- RTP stays5002; PC/Pi PLI feedback goes to Jetson5003 and Jetson RTCP sender
  reports go to receivers5004. Ports are configurable, validated and documented.
  No PC IP assumption is added beyond existing configured return/mirror hosts.
  Pi now reads `video.return_jitter_ms` (retaining the historical net fallback).
- Installed NVIDIA encoder exposes `force-IDR`; initial native RTCP requests
  reached the encoder but output remained predominantly periodic. Added a thin
  `NvidiaKeyframeBridge`: standard requests become pending native actions, applied
  on the encoder input owner only after its first output, coalesced to at most
  one action per100ms. No custom H264 recovery/bitstream mutation or tracker
  reseeding. Native-action output/counters verified; SDK background:
  https://forums.developer.nvidia.com/t/nvv4l2h264enc-nack-pli-fir-event-handling/319543
- Exact return identity is probed AFTER `rtpbin` sender SSRC handling, never from
  pre-session packet assumptions. Pi's probe extracts only12 header bytes and
  skips redundant same-key/same-PTS non-marker fragments. Distinct/conflicting
  timestamps and all markers still enter the existing fail-closed join. This
  reduces redundant Python allocations/locks, not identity checks. All original
  source/observation clock domains, tracker guards and motor interlocks remain.
- Receiver telemetry separately counts native latency discards and PLI requests.
  Drop messages aggregate over100ms to bound notification load. PC manually
  drains a bounded batch of bus messages per read; element messages never imply
  EOS. Pi uses its existing GLib bus watch. No extra compressed-frame queue,
  disabled latency bound or larger default jitter is retained.
- New `tools.verify_return_rtp` is a bounded CPU-only loopback canary using an
  explicit recorded Annex-B fixture, synthetic PTS and dedicated25002..25005
  ports. A UDP relay injects one missing packet, a three-AU packet burst loss and
  a200ms downstream stall. Native elements alone gate output and generate RTCP.
  It verifies complete byte-identical VCL pictures, IDR-only recovery across
  output gaps, continued decoding and feedback arrival at the sender. It does
  not claim that a file appsrc can create a requested IDR or qualify photon age.
- Loopback01 (candidate13) passed180 supplied/126 decoded, all three output gaps
  resumed on IDR,22 latency discards,14 receiver keyframe requests,zero errors.
  Final loopback02 (candidate17) passed180 supplied/116 decoded, all gaps resumed
  on IDR,14 latency discards,13 requests,zero errors. These are combined-fault
  canaries, not a zero-loss benchmark or isolated per-fault recovery-latency SLA.
  Fixture SHA256 `bbcc7c8109fc1cac6be3860c2e971e11e7d95704f2ad61e243a281b6fa27fc85`.
- Failed live09..12 are retained and not qualified. Initial native-event-only
  integration, an80ms comparison and early startup ROI attempts failed readiness
  or selection. Adding feedback properties alone was insufficient. Diagnostic
  live11 localized suppression at depay; it did not establish clean sustained
  video. No failed run was promoted and no watchdog was relaxed.
- Candidate16/live13 PASSED two explicit15s ROI lock/track/release cycles and
  Manual-OFF menu restoration at original20ms jitter,720p30 target/20Mbps,
  predictive GOP15. Fixture first requires2s of continuously fresh exact-frame
  transport before selecting; this changes only test startup, not runtime guards.
  Result:905 selected UI ticks,978 matched returns,one startup marker miss,
  final one-second sample27.89fps,38.29s fixture duration. It still recorded184
  local latency discards and118 receiver requests: recovery handles damage;
  it is not a claim that transport loss/overload was eliminated. A later sender
  health sample recorded56 requests/34 native force actions/22 coalesced,
  132 keyframes in1571 encoded buffers. Both actual tracking screenshots were
  inspected clean of the previous trails/speckles and status-row overlap.
- Final candidate17/live14 extended the first lock to45s with1358 selected UI
  ticks and1466 matched returns (two initial misses), final sample29.93fps.
  The SECOND explicit seed was refused by VPI quality gates, so this is NOT a
  two-cycle or tracker-endurance pass. Its57.50s report remains `passed=false`.
  No reseed/quality bypass added. This separate repeated-initialization finding
  remains for visual-lock work; the short two-cycle acceptance above stands in
  its own scope. No recording-wide pixel-perfect/no-freeze assertion is made.
- Final native contracts (candidate17): PC94 passed/5 GI skips, Jetson98 passed/
  1 skip, Pi49 UI/HUD/menu unittest cases passed. PC emitted an existing GLib
  deprecation warning. Local final79 passed/9 platform skips; diff check clean.
  Initial local PC UI collection lacked Pillow and was rerouted to native PC,
  where its tests passed. Key contracts cover native loss config, port/host
  validation, NVIDIA startup/coalescing, RTP conflicts/marker-without-PTS,
  post-session identity placement and PC recovery-message handling.
- Source archives/candidates13..17 remain outside installed releases under
  `IDCS-trials/roi-rtcp-20261015-N/`. PC validation receipt:
  `IDCS-build/return-rtcp-candidate-17-validation.json`; loopbacks:
  `deployments/return-rtcp-loopback-20261015-{01,02}/`. Actual source-host live
  evidence: `deployments/idcs-rtcp-live-20261015-09..14/`; copied Pi artifacts:
  PC `IDCS-build/idcs-rtcp-live-20261015-{13,14}/`. Local clean screenshots:
  `idcs-dev/rtcp-track13-{1,2}.png`. Session/fixture/probe/staging helpers remain
  outside source; no trial folder or useful previous work was deleted.
- Trial14 stopped and original PC mode-agent/camera-viewer, Pi display/GPIO and
  Jetson camera/shadow-controller/operator confirmed active. Physical bridge,
  serial/controller/HIL stayed inactive. Default isolated interval1/all-IDR
  fallback is preserved; GOP15 is explicit and tested. Ordinary camera return
  builders are integrated/tested but not live-qualified or permanently deployed
  this turn. Camera ROI integration, real GPIO acceptance, long repeated ROI
  initialization, target-extent accuracy and transit/photon delay remain pending.

### 2026-10-16 — exact-frame repeated ROI selection and first-failure preservation

- Implemented the approved repair without changing panel authority, source-time
  rules, VPI gates or motion safeguards. In the previous long trial14, the
  second fixture rectangle had been copied from a selected observation about
  2.089s before confirmation and then attached to a newer image. That does not
  constitute a frame-matched moving-target selection. The particular original
  VPI rejection remains unknown: a subsequent update on the already-lost session
  replaced it with `explicit new seed required`.
- Added `jetson/visual_lock/acquisition.py`: one explicit cached seed plus bounded
  catch-up, stopping at the FIRST lost output. Removed the extra current-image
  update (the replay already ends on that image). Panel replies now identify
  `seed:` versus `catch-up:` and preserve the actual rejection/backend/gap reason.
  No automatic retry, reseed or threshold relaxation was added.
- The GPU cache retains decoded PTS alongside each owned image, with the same
  eviction/clear lifetime. `roi-acquisitions.jsonl` retains original request,
  gates, separate Jetson receipt/processing times and each processed source
  frame/decoded PTS, decision, feature counts, PSR and processing time. A failed
  seed's proposal is retained. `frames.jsonl.result_frame` distinguishes that
  rejected older image from the current rendered image.
- Added the versioned, isolated moving-texture source/operator fixture
  `tools/roi_relock_fixture.py`. The outside-repo Pi display fixture chooses its
  one-shot test-operator rectangle using the EXACT requested source timestamp,
  never a previously tracked rectangle. Only explicit seeds see fixture geometry;
  production VPI updates receive pixels only. Unlabelled scene trials now test
  one fixed selection rather than claiming repeated moving-target selection.
  The controlled scenario includes a deliberate blank-region seed, refusal,
  a fresh switch OFF/ON and corrected explicit selection; no production editor
  following, switch-semantic changes, detector or motor owner is introduced.
- Candidate `IDCS-trials/roi-rtcp-20261016-18` was freshly staged on PC, Jetson
  and Pi from outside-repo `roi-jitter-candidate-18.tar`, SHA256
  `239b8ed1ca054867dab7a77353e020cc4f69e7241b788f400efc85f4c6e64e15`.
  Native contracts: PC138 passed/5 GI skips, Jetson142 passed/1 skip,
  Pi49 UI/HUD/menu tests passed. Final local99 passed/1 GI skip. Existing PC
  GLib deprecation warning remains; no package/driver/native-library changes.
- Short live trial `idcs-roi-relock-20261016-01`: Pi workflow passed three
  15s locks, one expected `seed: seed lacks texture` refusal, corrected lock,
  releases and Manual-OFF/menu restoration. Four acquisition joins had exact
  request identity and decoded PTS; zero unexpected loss. Offline1774 selected
  samples, centre error p95=0.03051px/peak=0.03192px on this synthetic texture.
  The independent scorer's minimum1800-sample gate was NOT met, so its retained
  `score.json` is `passed=false`; the software-workflow result alone is a pass.
  No sample or quality gate was lowered; a longer three45s run follows below.
  Pi1671 exact matched returns, zero unmatched/lost/latency drops, final sampled
  return rate30.95fps (target30). Screenshots were retained and inspected.
- Aggregate receiver `tracking_sustained`/exit status is not acceptance for this
  fault-injection scenario: its deliberate blank rejection increments `lost`,
  and selection-off periods remain in its denominator. Use the explicit Pi
  workflow, acquisition audit and offline score; do not silently call the
  generic receiver a sustained-tracking pass. Native processing on the short
  case remained about40Hz, not sustained60Hz qualification.
- Longer live trial `idcs-roi-relock-20261016-02` PASSED the same offline gate:
  three explicit45s locks, expected blank seed refusal, corrected explicit lock,
  all releases and Manual-OFF/menu restoration;146.07s Pi fixture. Offline5295
  selected samples, no unexpected loss, centre error p95=0.02968px and
  peak=0.03121px against the generated moving-texture pixels. All four seed
  request/source identities and cached decoded PTS joined exactly. The refused
  seed has ONE recorded step, zero seed features and preserved original reason;
  no later update/reseed occurred before the next explicit request. This is
  repeat-acquisition/workflow evidence on a controlled texture, not real-target
  localization, timing or sustained60Hz qualification.
- Longer run native tracking-processing p50=17.83ms/p95=19.67ms and frame-work
  p95=20.11ms; these exclude return encoding/display/network. The unannotated
  input capture retained8978 whole AUs/16.15MB without hitting either capture
  cap, so the retained acquisition PTS provenance is within the capture window.
- Pi longer run:4375 exact returns, one withheld `rtp_marker_missing` frame,
  zero RTP lost/late/duplicate or drop-on-latency packets, final sampled rate
  30.35fps at30fps target. Native PLI/IDR recovery remains enabled with the
  explicitly tested GOP15, not all-IDR forced as a workaround. Physical switch
  states were substituted INSIDE the test display; real GPIO service stayed
  untouched and is not qualified by this test. No physical motion was enabled.
- Retained actual host evidence:
  `deployments/idcs-roi-relock-20261016-{01,02}/`; PC copies, acquisition traces,
  screenshots and scores: `IDCS-build/idcs-roi-relock-20261016-{01,02}/`.
  Native contract receipt: `IDCS-build/return-rtcp-candidate-18-validation.json`.
  Outside-repo `roi_relock_run.py`, `roi_panel_session.py`,
  `verify_roi_panel_display.py`, `score_roi_relock.py`, inventory/staging/package
  helpers are preserved locally and transferred to PC `IDCS-build/`; the Pi
  fixture's pre-change version is backed up as
  `deployments/managed/verify_roi_panel_display.before-relock18.py`.
- Both trials stopped. Post-trial process/unit checks show original PC
  mode-agent/camera-viewer/HUD relay, Pi display/GPIO and Jetson camera,
  shadow-controller/operator/recorder restored, with no trial children. Physical
  bridge/controller/HIL and simulated-panel services remain inactive. No commit,
  push or permanent release activation was requested/performed; deploy-96
  Jetson/Pi and deploy-85 PC installations are unchanged. Existing dirty work and
  all earlier trial artifacts remain intact. Real-camera ROI mode, physical
  panel acceptance and sustained60Hz remain separate pending work.

### 2026-10-16 — deploy-98 committed, activated and verified on all three hosts

- User requested commit/deployment of the completed return-video/ROI repairs.
  Product commit `0ce2ab5` contains native RTP/RTCP recovery, UI ownership,
  bounded exact-frame catch-up and first-failure acquisition diagnostics with
  their controlled verification evidence. Full managed validation then caught
  two stale tests asserting the old direct `udpsink`/unquoted client layout.
  Commit `362b5a1` corrects them to check mirrored RTP, AVPF, feedback wiring,
  sender reports and a single encoder. It changes tests only, not product code.
- `deploy-97` was staged but NOT activated. Its failed validation, immutable
  sources and tag are retained; no retag, dirty-checkout reset or rollback was
  needed. Fresh tag `deploy-98` points to full product/validation commit
  `362b5a171b80397bf8ea09477c1e0119767bba91`, installed on PC, Jetson and Pi
  at `~/Desktop/project/IDCS-releases/deploy-98`.
- Exact config reviews cover only the two new UDP RTCP ports5003/5004 on
  Jetson/Pi. PC catches up from deploy-85: those ports, the prior three ROI
  endpoints, two Pi ROI lease endpoints and previously deployed known-size
  range quality guard. The existing control.yaml edit is a comment-only change.
  Full config-file union review passed with exact semantic hashes; no gains,
  timing bounds, controller authority or camera ROI enablement changed. Existing
  YOLO/swarm engines and parser library were linked to their unchanged bytes;
  no package, driver, model or native VPI library was replaced.
- Clean managed validation: PC294 passed/4 GI skips/8 subtests, Jetson317
  passed, Pi82 unittest cases. Focused return/ROI suites: PC138 passed/5 GI
  skips (existing GLib deprecation warning), Jetson142 passed/1 skip. Local99
  regression cases passed/1 GI skip; corrected pipeline assertion suite41 passed.
  Service check-only CLIs, systemd definitions and Jetson native dependencies
  passed before activation. Native tests did not start another video/GPU owner.
- Sequential software activation Jetson -> Pi -> PC passed, followed by a
  separate repeat verification and source-reference audit on every host. All
  installed unit source references, including inactive units, now name deploy-98;
  active processes have matching cwd, unique owners and zero automatic restarts.
  Unit backups, plans, config reviews, validation and rollback receipts are under
  `deployments/managed/deploy-98/{pc,jetson,pi}/`; each host's current manifest
  records the actual verified owner/health state. Previous releases, trials,
  recordings and all rollback sources remain intact. No GitHub push was requested.
- Source mode remains Camera. Repeat live health: Jetson pipeline59.07fps /
  return29.45fps; Pi video30.09fps, perception29.89Hz and overlay-build p95
  2.50ms. Pi observed44 latency discards and six native keyframe requests with
  zero RTP lost/late/duplicate packets: do NOT call this a zero-discard run.
  A retained Pi compositor screenshot shows a clear camera image and readable
  console overlay; it is a single visual sample, not recording-wide no-smear
  qualification. Summary: PC `IDCS-build/deploy98-final-summary.json`;
  screenshot `IDCS-build/deploy98-pi-return.png` and Pi managed evidence folder.
- Camera ROI is still not implemented: the ordinary camera path has sensor
  frame/SOF metadata and YOLO/NvDCF, but no panel ROI seed/cache/return-frame
  join. Its Pi report correctly has ROI disabled, no identity headers and no
  exact displayed-source join. The isolated SIM trial uses actual PC pixels,
  verified source RTP identity, GPU cache and explicit VPI seed/catch-up; it does
  not feed simulator truth to updates. Camera can reuse that tracker core, but
  requires native-camera identity/cache/seed/release integration and validation.
  Neither this release nor the SIM trial enables automatic ROI motor following.
- The outside-repo `roi_panel_session.py` now defaults to deploy-98 and uses
  installed `IDCS-releases/<release>` for PC as well as Jetson/Pi, rather than
  silently launching the old PC deploy-96 build. Controlled candidate replay
  remains an explicit `--candidate` override. The updated helper is on PC
  `IDCS-build/`; no new ROI trial was started during rollout. GPIO restarted
  only as part of its normal Pi software deployment; physical switch operation
  remains bench-unqualified. Physical serial/bridge/controller/HIL stayed off;
  only the already-active camera shadow controller was restored. No motors,
  homing or calibration were commanded.

### 2026-10-16 - merge main documentation history into deploy-98

- Local documentation-only merge on `codex/merge-main-docs`: first parent
  `0c7e7fc` (`release/deploy-98`), second parent `39750e8` (GitHub main docs),
  common ancestor `5cdc27f`. Used a normal non-squash, non-rebase merge.
  Initial worktree was clean. Product code, configuration values and tests
  remain byte-for-byte unchanged from the first parent. No lab hosts, serial,
  bridge, HIL or motor interfaces were contacted; no deployment, activation,
  tag, push or pull request was performed.
- Ten conflicted files and their resolutions:
  - `README.md`: retained deploy-98 ownership, SIM/HIL boundaries, managed
    deployment and qualification gaps; restored operator-agent/display details
    and engine preparation notes. Replaced incoming master-arm semantics with
    GPIO12 automatic tracking, independent GPIO5 manual (fresh panel, valid
    gimbal, no E-stop), GPIO16 fire-button-only `fire_arm`, shared lamp power,
    unreadable/off distinction and E-STOP > MANUAL > SAFE > ARMED priority.
  - `configs/README.md`: combined current modes/source/session/PC/HUD contents
    with the incoming recorder and lock-timeout description of `operator.yaml`.
  - `docs/perception_architecture.md`: retained deploy-98 V2, timing, PID/FF,
    source identity and display boundaries; incorporated NvSORT selectability,
    class filtering and visible operator-lock override. Described current
    nearest-ranged-target Operator mode, loss grace and no Planner fallback;
    replaced master-arm wording and corrected the detector engine name.
  - `docs/controller_handoff.md`: retained the newer historical banner with
    superseding evidence, current architecture/deployment links and bench gate.
  - `docs/controller_overhaul_plan.md`: retained the newer historical banner
    identifying already-implemented work and pointing to the current review.
  - `docs/rpi_manual_control_inventory.md`: retained the rewritten current
    managed panel inventory and explicit legacy-loop warning; an entire-page
    historical label would incorrectly describe this updated inventory.
  - `docs/rpi_manual_control_split_boundary.md`: retained the more specific
    historical banner separating panel state from bridge/serial commands.
  - `docs/serial_io_execution_feedback_plan.md`: retained the newer historical
    banner identifying implemented events and removed predicted-pose paths.
  - `docs/serial_io_inventory.md`: retained the updated current inventory,
    ControlIntent/IPC ownership and protocol descriptions; the incoming
    partly-out-of-date banner described the previous, replaced content.
  - `docs/serial_io_service_definition.md`: retained the updated current
    lifecycle, preflight and shutdown contract; the incoming partly-out-of-date
    banner no longer applies to this rewritten document.
- Non-conflicting incoming content retained: the historical banner on
  `docs/estimator_feedforward_plan.md` and production TensorRT build notes in
  `docs/tensorrt_engine_build.md`. Qualified the seven-point detector improvement
  to its recorded clip and clarified that a different frame size requires a
  matching mask/engine/configuration; preparation hard-codes 1280x720.
- Dropped from incoming docs: safety-as-master-arm statements (contradict
  current authority), Pi video mirrored through PC (Pi receives Jetson RTP
  directly), the old runtime-checkout/tag deployment recipe (superseded by
  explicit managed release stages), duplicate/less specific historical banners,
  and the older README/perception structure that omits current timing, SIM and
  source/session boundaries. Accurate operator, engine and tracker details were
  carried into the current structure instead. Existing current warnings were
  preserved; no historical report, trial, recording or rollback was removed.
- Verification host: local Windows, Python 3.14.4, pytest 9.0.3; merged worktree
  before the merge commit. No models, plant configuration or runtime gains were
  changed. Test logs are outside the source tree in the local temporary folder:
  `idcs-merge-main-docs-pytest.txt` and
  `idcs-merge-main-docs-pytest-continued.txt`.
  - `python -m pytest -q -ra`: exit 2, stopped with nine collection errors
    (four missing `gi`, five missing Pillow/`PIL`); no tests executed.
  - `python -m pytest -q -ra --continue-on-collection-errors`: exit 1,
    **981 passed, 9 failed, 49 skipped, 9 collection errors, 20 subtests passed**
    in 34.23 s. This follow-up retained every collection error while executing
    available tests; no tests were edited or excluded.
  - Five failures require missing Pillow (`test_hud_design` x2,
    `test_sim_score` x1, `test_ui_style` x2); one requires missing `trimesh`
    (`test_opengl_renderer`); two missing-overlay assertions in
    `test_hardware_config_preflight` compare `pytest-of-lab412` against the
    filesystem-resolved `pytest-of-Lab412`; one `test_validate_gimbal_fit`
    case requires the absent external
    `artifacts/gimbal_fit/controller_sysid_step_timed_unloaded_20260908/fit_report_external_selected.json`.
  - Environment skips: unavailable GI/GStreamer, Cairo/Linux display support,
    optional matplotlib and torch, and native VPI CUDA/NVMM libraries/opt-ins.
    These results do not qualify native graphics, detector quality or hardware.
    A fully green suite cannot be claimed on this machine. Base was not rerun;
    code/tests/config values are unchanged, and the observed failures identify
    environment, path-casing and missing-artifact prerequisites.
  - `git diff --check` / staged equivalent: passed; no unresolved index entries.
- Remaining mismatches/gaps left outside this task: the module docstring in
  `jetson/deepstream/target_selection.py` still names NvSORT as the supplied
  tracker, while `configs/base/deepstream.yaml` defaults to NvDCF. The documented
  stable-SIM independence requirement remains unmet: PC SIM units still load
  bench gains and the streamer applies F6 quantization (already acknowledged in
  README, controller architecture and verification strategy). No new hardware
  testing is needed for this docs merge; electrical/panel/motor qualification
  and the repaired-wiring/all-motors-answer gate remain separate bench work.

### 2026-10-16 — camera ROI integration candidate (delegated Windows development)

- Branch `codex/camera-roi`, based on deploy-98. No lab hosts contacted, no
  hardware interfaces opened, no services/deployment/activation/push/tag/PR.
  All development/verification here used local files and deterministic fakes.
- `jetson.visual_lock.live_trial --source camera` owns one Argus source as an
  alternative to the detector runtime. The new locked/bounded camera identity
  index joins camera-pad sensor frame/SOF to exact mux metadata PTS; missing,
  conflicting, duplicate or backward identities stop explicitly. Camera source
  and observation clocks are both `jetson_monotonic`; no PC header input or
  native frame-counter fallback is accepted.
- Reused the NVMM GPU clone cache, exact panel seed, bounded catch-up, VPI
  lifecycle/V2 publication and encoder-metadata/final-RTP return join. Camera
  V2 defaults to isolated5597 and refuses ordinary5564 even for fixed seeds.
  Pi now accepts fresh control-disabled camera status only with matching source
  clock/session. Seed/release commands remain visual only; no controller or
  automatic follow authority was added. Ordinary camera/YOLO units are unchanged.
- Texture refusal keeps the original `seed:`/`catch-up:` reason on Pi and
  suggests OFF + Select/Enter to resize. Direct editor Select toggles bounded
  joystick movement/size while selecting; no new GPIO mapping. Existing Manual,
  fresh OFF-to-ON, emergency/stale/release behavior remains. Panel + NvDCF
  handoff explicitly refuses; native release/reset is not implemented by this
  candidate. Fixed-seed handoff trials remain separate.
- Added validated `--gates-json` to live trial and file verifier; resolved gates
  and digest are retained. Defaults remain ABI4/min_points8/PSR6 and the normal
  acquisition/loss/gap thresholds. No quality gate was relaxed. The supplied
  real-drone clutter evidence still predicts frequent texture refusal/loss;
  larger boxes may track background. Quality must be decided from paired
  held-out clutter/sky truth replay, not SIM successes or YOLO detection.
- Deterministic camera tests cover Argus metadata, ambiguity/order/capacity,
  cache -> return RTP -> actual displayed frame -> panel seed -> VPI/V2,
  unchanged acquisition gates, texture refusal, explicit reseed, release and
  disabled follow lease, plus CLI refusal/configuration. Final command:
  `python -m pytest -q -rs tests/test_camera_roi.py tests/test_visual_lock.py tests/test_visual_lock_acquisition.py tests/test_visual_lock_live_trial.py tests/test_visual_roi_seed.py tests/test_return_frame_identity.py tests/test_roi_panel_workflow.py tests/test_roi_editor.py tests/test_operator_menu.py tests/test_visual_lock_replay_tools.py tests/test_visual_lock_return_identity.py tests/test_deepstream_metadata_adapter.py`
  **132 passed,18 skipped** (one Gst fixture and17 Pi menu cases need `gi`).
  `python -m compileall -q common jetson/visual_lock rpi/display rpi/operator_display.py tools/verify_visual_lock.py`
  and `git diff --check` passed. Python3.14.4 on Windows; no native C++ changed.
- Full `python -m pytest -q` stops at9 collection errors (`gi`/Pillow absent).
  `python -m pytest -q --continue-on-collection-errors` completed **988 passed,
  49 skipped,9 failed,9 errors,20 subtests passed** before four final CLI cases
  were added. Failures in unchanged files: two Windows path-case assertions,
  five missing-Pillow cases, missing trimesh and a missing retained gimbal-fit
  artifact. No unrelated code/dependency/artifact changes made to mask these.
- **Needs Jetson:** native ABI4/live-surface build, Argus qdata/PTS propagation,
  NVMM cloning and cleanup, source/drop/fault paths, return encoder/RTP join,
  normal process exit and real-footage quality. **Needs Pi:** native menu/render
  checks, visible refusal/resize/release session. Physical panel/wiring checks
  belong to the user at the bench; no motor test is part of this increment.
- Raw Argus compressed input capture is explicitly unsupported (empty
  `input.h264` is not replay evidence); bounded return video and frame/acquisition
  traces remain available. Recorded clips use the existing independent verifier.
  Detailed data flow, limits, exact reviewer commands/pass criteria and lead
  decisions: `docs/camera_roi_validation.md`. No managed release is staged.

### 2026-10-16 — fractional-rate file return candidate (separate commit)

- A60000/1001 file cannot satisfy drop-only videorate negotiation to60/1.
  File-only return construction now uses an identity element and capssetter to
  supply nominal encoder cadence; its existing arrival-time gate remains.
  Real buffer PTS/metadata are preserved, with no synthetic/duplicate frames.
  Ordinary live Argus and RTP return tails are unchanged.
- Added deterministic30/60fps arrival/caps construction regressions and two
  optional CPU-only Gst fixtures exercising fractional input, NVMM caps features,
  reference metadata, no duplication and exact PTS preservation. No GPU or
  network is opened by these fixtures.
- `python -m pytest -q -rs tests/test_return_fractional_fps.py tests/test_deepstream_metadata_adapter.py tests/test_visual_lock_live_trial.py tests/test_visual_lock_return_identity.py tests/test_camera_roi.py`:
  **68 passed,3 skipped** (the two new Gst fixtures and one existing Gst fixture
  require unavailable `gi`). `python -m compileall -q jetson/deepstream/pipeline.py tests/test_return_fractional_fps.py`
  and `git diff --check` passed.
- **Needs Jetson:** run both Gst fixtures and the retained finite59.94fps MP4
  through the real decoder/OSD/encoder at return limits60 and30. Exact commands
  and pass criteria appended to `docs/camera_roi_validation.md`. No native
  negotiation/encoder or real-camera claim is made from Windows tests.
  No lab hosts, services, hardware, model files or managed releases touched.
- Final combined focused camera/ROI/return suite (the camera command above plus
  `tests/test_return_fractional_fps.py`): **140 passed,20 skipped**. All20 skips
  require unavailable `gi` (three Gst fixtures and17 Pi menu cases).

## 2026-10-17 - local dead-configuration removal and reader audit

Branch `codex/config-dead-removal`, based on `0bdff18`. Removed the unused MPC
configuration/schema/overlay path, other dead control and camera/serial keys,
base simulator scene, old Pi return-video module and standalone serial control
entry point, config-sync networking/markers/locks, and five unused trial configs.
Aiming now uses camera intrinsics; simulation vertical-FOV behaviour is covered.
Tuned bridge caps and controller acceleration are the remaining configured sources.
The tuning output and deployment tooling were not changed.

The reader re-check found live keys in the proposed removal list:
`control.sign_convention`, `sim.freeze_frame`, and controller `local_clock` /
`source_clock`. They are retained in the final tree. The strict parser requires
the base controller rate cap for untuned shadow startup, so its tuned/base
rate-cap duplicate remains for a separate contract decision.

[Full report](config_dead_removal_20261017.md) includes item-by-item dispositions,
removed-file release review requirements, all unit stacks and reproducible local
before/after evidence. The audit covers 21 config-loading units (16 explicit,
five CLI defaults), confirms only allowlisted removals in raw merged maps, and
compares identical effective aiming/laser/signs/limits/planner settings, clock
configuration, bridge caps and active streamer scenes. Shared GPIO/ADC helper
source and the merge-semantics test are unchanged. Historical artifacts and
journal entries were preserved.

Full-suite final results after code steps 1/2/3/4: 1021 passed, 50 skipped,
1 failed, 4 collection errors, 20 subtests passed each. After step 6 and final
documentation/evidence: 1025 passed, 50 skipped, 1 failed, 4 collection errors,
20 subtests passed. Commands used `python -m pytest -q
--continue-on-collection-errors --basetemp=.task-tmp/pytest-<step>` with task-local
Pillow/trimesh dependencies. The failure is an absent pre-existing external fit
report; the four collection errors are missing Windows `gi`/GStreamer imports.
No environment failure was silently skipped. Merge semantics: 1 passed;
new pure camera geometry tests: 3 passed, plus one passing runtime override test.
Full logs are retained beside the report. No lab host, hardware interface,
serial/RS485, HIL, deployment or activation was contacted or run. No hardware
acceptance is claimed; wiring/RS485 readiness and bench gates remain unchanged.

## 2026-10-17 - local tiered live configuration

Branch `codex/live-config`, based on reviewed cleanup `245d103`. Added explicit
field schemas/tiers, a host-local final overlay, atomic writes and append-only
journal, config CLI, agent REQ/REP and update publication, service receipts,
controller safe-point reconfiguration, DeepStream metadata-probe/worker updates,
config digests in diagnostics/health/recordings, and deployment's explicit
nonempty-overlay decision gate. PC commands use local IPC and retain the
outbound mode channel. No config synchronization was restored.

Nine groups (29 authored leaves) moved to named constants/model metadata with
unchanged effective values. Hash-bound model metadata includes the checkpoint,
ONNX and external tensor data; existing Jetson engines need reviewed binding.
The complete [operator guide](live_configuration.md),
[key table](live_configuration_keys.md) and
[implementation report](live_configuration_report_20261017.md) cover the design,
deviations, folding, safety and exact target checks. Bridge/serial receive no
overlay or live subscription; physical/HIL/current-agent restarts are reported
for explicit reviewed handling. Software/HIL source conversion and remote PC
intent output are rejected by the live change path.

`python -m tools.audit_live_config`: 21 stacks, zero effective map changes from
the baseline. Final full suite with task-local Pillow/trimesh dependencies:
1,076 passed, 50 skipped, one unchanged missing external fit-report failure,
four unavailable Windows gi/GStreamer collection errors, and 20 passed
subtests. There are 51 dedicated live-config contract cases; the final probe/
transport subset passed 59 tests, including separate fake detector/metadata
threads. Compileall and diff whitespace checks pass. Full evidence is ignored
under `.task-tmp/`, not committed. No lab-host, serial/RS485, bridge, HIL, motor,
deployment or activation operation was run. Jetson GPU/IPC/systemd qualification
and all existing physical bench gates remain with the reviewer/operator.

## 2026-10-18 — live configuration follow-up (local software only)

Branch `codex/live-config-followup`, base `79c6b6c`; worktree changes tested
before commit. Reviewer Orin evidence motivated this change: rebuild/validation
64 ms median / 110 ms maximum on the owner, plus roughly 1 ms per probe poll.
`LiveSettings` now owns one background preparation/IPC/persistence worker per
service. Owner ticks accept complete epoch/base-matched objects without waiting;
controller/DeepStream typed parsing and policy construction also moved off the
owner. Idle gating, measured-origin travel checks, PID/stitch history and
ACK-only application journaling are preserved. Atomic Windows writes retry the
newly observed reader-sharing race with a bounded 250 ms deadline.

Restart authorization is a literal host-scoped allow-list, enforced again after
SIM dependency expansion. Future/unlisted units cannot bypass it. Jetson
perception restarts are vetoed by refreshed motor ownership or controller
engagement, with `cannot_restart` / `motors live` and the overlay left pending.
Missing/stale active-controller health and failed owner refresh fail closed.
The history comparison skips explicitly without `245d103`, remaining strict
when it exists. Schema, tier table, bridge/serial exclusion and release gate
are unchanged.

Targeted contracts passed 225 tests before the final two dependency-expansion
cases were added. Full verification and the exact commands are recorded in the
[follow-up report](live_configuration_report_20261017.md#follow-up-2026-10-18).
Final full suite: 1,124 passed, 50 skipped, one known missing fit-report failure,
four Windows gi/GStreamer collection errors, and 20 passed subtests; the new
dependency-expansion cases pass. No new live-configuration failure remains.
The guarded ready-controller swap measured 0.0275 ms median / 0.0413 ms maximum
over 20 changes in the final full run. The 21-stack audit still reports zero
effective changes; compilation and whitespace checks pass. Evidence and reused
local dependencies are ignored under `.task-tmp/`; no generated files are
committed.

The documented 22 s software-controller timing helper completed 1,100 shadow
decisions per run and one changed-run gain swap. Call cost stayed below 0.3 ms,
but Windows scheduling around the edit had a 34.08 ms maximum interval versus
21.26 ms unchanged (deadline lateness 16.48 ms versus 1.39 ms). Unchanged jitter
is therefore not established by the local microbenchmark. The report includes
the raw-trace locations and Jetson commands to repeat the same passive file
replay with an edit at about 12 s: no frame gap above twice the source period
and unchanged controller jitter remain target acceptance requirements. No lab
hosts, serial/RS485, bridge, HIL, motors, deployment or unit activation were
used; target software timing and existing physical bench gates remain open.

### 2026-10-18 — delegated panel-config-menu candidate (local, no deployment)

Based on `9023faf`, branch `codex/panel-config-menu`. Added the Pi Settings
workflow, fixed numeric editing policy, USB exact entry, Cancel-first changes,
selective reverts and guarded calibration preview/Save/atomic Discard.
ConfigAgent now supports validated `set_many` (including CLI sets/unsets) and a
single calibration-save journal summary. Config traffic shares the existing
nonblocking command client, one request in flight, with its unchanged timeout.
Requested values remain separate from applied receipts; matching fresh receipts
advance pending results. Fire-control authority is checked again at actual send.

No tier/schema, bridge/serial exclusion, restart allow-list, motor veto or
deployment gate changed. Agent-side raw fire-control enforcement cannot be
implemented from its current inputs: Pi PanelState is local; controller manual
state carries an ROI-suppressed enable bit and drops the undeclared validity
field. The PC polling task format has no config payload/receipt path; no protocol
extension was added. Affected laser/threat-zone results say PC not updated.
Full findings, file inventory, step/band table and exact reviewer-only Pi/Jetson
checks: [panel report](panel_config_menu_report_20261018.md).

Final dedicated command `python -m pytest -q tests/test_panel_config_menu.py`:
**60 passed in 8.00 s**. Initial existing contracts (`tests/test_operator_display.py
 tests/test_operator_menu.py tests/test_live_config.py`): 118 passed, 25 skipped.
Full final command, with optional Pillow 13.0.0/trimesh 5.1.1 isolated under
`.task-tmp/deps` via PYTHONPATH:
`python -m pytest -q --continue-on-collection-errors --basetemp=.task-tmp/pytest-panel-final --tb=short`:
**1,184 passed, 50 skipped, 1 failed, 4 collection errors, 20 subtests passed
in 91.75 s**. Failure remains the absent external gimbal fit report; collection
errors remain the four streamer modules needing Windows-unavailable gi/GStreamer.
No new failure remains. The initial missing basetemp parent was created; an
intermediate test's leaf count was corrected from 28 to 29. Syntax compilation
and whitespace checks passed. Raw logs/temp overlays are retained, ignored under
`.task-tmp/`. No lab hosts, hardware interfaces, serial/RS485, bridge, HIL, motors,
deployment, service activation, push, tag or PR were used. Target rendering,
real input usability, reticle application and response timing remain unqualified;
reviewer steps require inactive motor owners and no motor commands.

### 2026-10-18 - panel-config-menu responsiveness follow-up (local only)

Base `0550f2b` is unchanged; branch `codex/panel-config-menu-followup`. Config
requests now use one worker per host, with deferred ROUTER replies preserving
REQ envelopes. Jetson operator requests and local CLI requests share its bounded
FIFO. Publication/reply sockets and LiveSettings safe points remain on the owner;
a worker-owned notification sender wakes the operator poller. PC mode polling
inherits the same asynchronous config channel. Single-writer locking, journal
intent/result order, validation, restart authorization and safety vetoes remain.

Validated bundles and flattened/default values are cached by overlay digest and
the ordered unit/module/file-path/size/mtime_ns stack fingerprint. File changes
invalidate both caches; warm mutations validate only the candidate. Panel actors
skip receipt collection/wait, initially returning awaiting_service for active hot
consumers. Settings polls cheap status, loads full values only when needed, and
advances results from matching fresh receipts. Menu policy and authority are
unchanged. Files: common/live_config.py, jetson/operator_agent.py,
rpi/display/config_menu.py, three associated test files and the live guide/report
plus this journal. No source configuration or model files changed.

Windows/Python 3.14.4 local handler timings on all eight Jetson stacks: cached
get, ten samples, 12.37 ms median / 12.46 ms maximum; warm panel hot mutation
408.82 ms with temporary durable files and fake service state. With one-second
bundles calls, the production operator loop kept selection publish gaps at most
0.252 s (panel) / 0.251 s (CLI), operator replies at most 0.003 s and PC replies
at most 0.002 s. These use local monotonic/perf_counter clocks; no model or
hardware runs. Runtime versions and all eight resolved release digests are in
ignored `.task-tmp/followup-provenance.json`.

Final focused command:
`python -m pytest -q -s tests/test_config_agent_responsiveness.py tests/test_panel_config_menu.py tests/test_live_config.py tests/test_operator_agent.py tests/test_pc_mode.py tests/test_operator_display.py tests/test_operator_menu.py --basetemp=.task-tmp/pytest-followup-notify`:
**248 passed, 25 skipped in 53.34 s**. The subsequently added explicit owner-wakeup
test passed separately (**1 passed in 0.65 s**) and in the final full suite.
Final full command:
`python -m pytest -q --continue-on-collection-errors --basetemp=.task-tmp/pytest-followup-full-final --tb=short`:
**1,164 passed, 49 skipped, 7 failed, 8 collection errors, 20 subtests passed in
82.66 s**. Five failures/four collection errors need missing Pillow; one failure
needs missing trimesh; four collection errors need Windows-unavailable
gi/GStreamer; the remaining failure needs the absent external gimbal fit report.
The initial default-temp full run had two additional Windows path-case assertion
failures; all 13 unchanged hardware-config preflight tests pass with a workspace
basetemp, as does that boundary in the final full run. Compilation and whitespace
checks pass. Raw logs and all trial data remain under ignored `.task-tmp/`.

Mechanism, cache boundaries, limitations and exact reviewer-only Jetson commands:
[follow-up report](panel_config_menu_followup_20261018.md). Acceptance remains
cached handler get well below 50 ms, a warm hot mutation below 0.8 s, and selection
gaps no greater than 0.4 s while Settings polls and while a mutation is processed.
Installed-host/Pi timing and display usability need reviewer qualification; no
hardware actuation qualification is claimed. No lab hosts, serial/RS485, bridge,
HIL, motors, deployment, service activation, push, tag or PR were used.

### 2026-10-18 - coordinated shared overlays and strict panel state (local only)

Base `8caf074`, branch `codex/config-cross-host`. Jetson now coordinates shared
live keys derived from deployed stack consumers. PC initiates a dedicated config
DEALER/ROUTER link on net.zmq_config_link (restart, TCP 5598); no inbound PC port
or config data in PcModeTask/PC_ACTIONS. Per-host digests, durable prepare/commit,
offline pending/reconciliation, conflict adoption/drop and host/unit receipts are
implemented. Lost commit ACKs retain a durable pending decision; recovery is
idempotent, including a simulated crash after PC overlay replacement. Staging on
every role requires fresh reconciled PC/Jetson evidence; Pi takes an explicit
mirror. No staging or activation was performed.

Raw control_cmd_enabled/control_cmd_valid/local-receive age now reach existing
controller-health.json every 100 ms. Rules/Calibration require readable OFF with
combined evidence age <=350 ms, or a fresh query proving no controller active
with an explicit reply notice. Jetson rechecks after remote prepare before any
write. Config restart reservations exclude mode jobs on both hosts; Jetson unit
state publishes one snapshot. Restart allow-lists, motor/engagement vetoes, tiers,
schema ranges and menu contents/steps/bands are unchanged.

Dropped fields found: ManualControlState.control_cmd_valid (declared, default
false), and unused pc.streamer CamState.origin (removed only from CamState;
source/RTP headers keep origin). ControlCmd, CamState and ManualControlState now
forbid extras. Every common Pydantic message family and concrete producer was
audited; tests construct the actual producer expressions without hardware imports
and exercise the actual single/swarm CamState dictionary builder.

Final Windows 10 / Python 3.14.4 fake handler measurements: shared mutation n=3,
201.28 ms median / 203.72 ms maximum, PC prepare+commit 120.18 ms median; cached
Jetson get n=10, 9.81 ms median / 10.49 ms maximum; Jetson-local hot mutation
75.51 ms. Immutable authored-stack caching removes repeated YAML parsing while
retaining candidate validation and file-fingerprint invalidation. These are local
monotonic/perf_counter timings; real Jetson/LAN and Pi display checks remain
unqualified.

Nine directly affected test modules: 323 passed in 82.52 s; the final additional
raw-authority recheck passed with adjacent contracts (3 passed) and is included
in the final full run. Final full command:
`python -X utf8 -m pytest -q --continue-on-collection-errors --basetemp C:/Users/Lab412/AppData/Local/Temp/idcs-config-cross-host-complete-20261018-checked --tb=short`:
**1,219 passed, 49 skipped, 7 failed, 8 collection errors, 20 subtests passed in
107.13 s**. Five failures/four collection errors need Pillow; one failure needs
trimesh; four collection errors need gi/GStreamer; one failure needs the absent
retained external gimbal fit report. Skips cover optional/platform facilities.
No task regression remains. Final isolated timing tests: 3 passed in 3.05 s.
Syntax compilation and whitespace checks pass.

Full log and all earlier trial logs are retained under the external temp prefix
`C:/Users/Lab412/AppData/Local/Temp/idcs-config-cross-host-`; provenance JSON
records all 21 release-stack digests, runtime versions, base/dirty state and the
empty overlay digest. No learned model or plant was used. No lab hosts, units,
serial/RS485, gimbal bridge, HIL or motors were contacted; no deploy, push, tag,
PR, recording/model deletion or history rewrite occurred. Design, failure
semantics, field audit and exact reviewer-only Jetson/PC/Pi commands/pass criteria:
[cross-host report](config_cross_host_20261018.md).

### 2026-10-18 — shared-config recovery follow-up (Codex)

Base `7e04eb2`, branch `codex/shared-config-recovery`; source changes were dirty
during verification. Added host-local `tools.idcs_config recover_shared` with
required `--action complete|abandon`, dry-run default and `--yes` execution.
Status exposes exact local overlay previews and transaction state; coordinated
completion previews/revalidates the PC candidate before writes. Divergent
Jetson startup now retains evidence and leaves the recovery agent available.
Completion revalidates saved overlays/current stacks and fire-control proof;
abandon preserves Jetson truth and durably requests full PC reconciliation.
PC-local leaves survive abandonment reconciliation. Recovery intent/results
record actor, original transaction, action and before/after overlays on involved
hosts, including deferred PC reconciliation. Panel Settings shows
`shared config needs recovery (use CLI)` and offers no recovery action.
Operational instructions are in [live configuration](live_configuration.md#recovering-a-stuck-shared-transaction).

Deterministic fake-agent coverage includes: lost commit, lost commit reply,
Jetson drift, PC drift, drift on both hosts, undecided/lost prepare, both recovery
actions on each applicable host, startup rejection against changed stacks,
validation/fire-control refusal on either host, offline PC abandonment,
offline Jetson completion refusal, repeated completion without publication,
lost recovery reply, newer-decision/stale-receipt protection, CLI transport and
dry-run behavior, and original transaction provenance after coordinator evidence
loss. An undecided Jetson prepare has no durable decision to complete and
explicitly refuses complete; abandon reaches ready after PC reconciliation.
Ready-state tests also verify that the existing staging gate accepts fresh
both-host evidence only after reconciliation. Added 37 shared-config cases and
2 panel cases; no learned model or plant was involved.

Windows / Python 3.14.4, local fake systemctl/peer transport and temporary overlay
fixtures only. Final source verification:

```powershell
$recoveryTestRoot = Join-Path $env:TEMP ('idcs-shared-recovery-' + [guid]::NewGuid().ToString('N'))
if (Test-Path -LiteralPath $recoveryTestRoot) { throw 'Refusing to reuse an existing test artifact directory' }
python -m pytest -q tests/test_shared_config.py tests/test_panel_config_menu.py tests/test_live_config.py tests/test_config_agent_responsiveness.py tests/test_hardware_config_preflight.py --basetemp $recoveryTestRoot
```

**261 passed in 117.70 s.** CLI `recover_shared --help` and `git diff --check`
also pass. Earlier four-module focused run: 243 passed; final standalone retry
and stale-receipt checks: 6 passed.

Full command, followed by the final focused verification above:
`python -X utf8 -m pytest -q --continue-on-collection-errors --tb=short`:
**1,255 passed, 49 skipped, 9 failed, 8 collection errors, 20 subtests passed in
158.00 s**. Five failures/four collection errors require Pillow; one failure
requires trimesh; four collection errors require gi/GStreamer; one failure
requires the absent retained external gimbal fit report. These match the base's
documented environment gaps. Two additional missing-overlay preflight assertions
compare `pytest-of-lab412` with Windows-resolved `pytest-of-Lab412`; both pass
with the fresh explicit basetemp in the final 261-test run. The full run preceded
the final transaction-origin audit adjustment, which is covered in that final
focused run. No remaining failure is in the changed recovery contracts.

Linux agent IPC permissions, systemd integration and target-host checks remain
for the lab reviewer; they were not run here. This feature requires no motor
test. No lab host, serial/RS485, bridge, HIL or motor interface was contacted;
no deploy, unit activation, push, tag, PR, history rewrite or deletion of retained
data/models/rollback sources occurred. Test artifacts remain in temporary
directories. Local commit only, as requested.

### 2026-10-19 - ROI seed tightening candidate (delegated Windows work)

- Based on e43a3a0; read the reviewer Harris0.5/CLAHE trial evidence. No lab
  hosts, network sources, services, hardware, models or deployments contacted.
  Work remains on `codex/roi-seed-tightening`; no push/tag/PR/history rewrite.
- Added deterministic Python seed geometry from native Harris candidates and
  scores. A new additive seed-only probe runs before DCF/reference learning;
  existing ABI4 result/process/commit layouts and lifetime semantics stay intact.
  Single dominant connected support gets bounded4..12px margins on clearly
  loose axes, contained by the operator box and12px floor. Weak, compact or
  competing support refuses. All existing Gates defaults, Harris0.5, CLAHE off,
  exact identities, isolation and no-reseed/no-YOLO behavior remain unchanged.
- Camera/SIM/shared sessions and verifier initialize from refined geometry.
  Additive reports retain operator/refined boxes, evidence and reasons. Each
  evidence-bearing operator seed writes its actual VPI gray crop plus corners,
  scores, source frame and decision to a64-slot seed ring. Only explicit seeds
  read back gray/write diagnostics; update images remain GPU-resident. Capture
  replay uses the preserved operator box, avoiding a second tightening of an
  already refined seed. Copied the two supplied hand PNGs and their README to
  `tests/fixtures/camera_roi/`, preserving originals.
- Added `tools.review_roi_seeds`: one trial guard for six unchanged fixtures,
  loose/tight frozen hand repeats, wall refusal and six local-manifest clutter
  clips/captures, with serialized owners and bounded children. Baseline/candidate
  tables include seed/refined geometry, coverage, p50/p95 error, false tracking
  and first loss. Unlabeled errors/false tracking remain explicitly unavailable;
  absent baseline evidence is marked incomplete. No baseline/clutter paths were
  available locally, so native replay quality is not claimed.
- Final focused command:
  `python -m pytest -q -rs tests/test_seed_refinement.py tests/test_roi_seed_review.py tests/test_visual_lock.py tests/test_visual_lock_acquisition.py tests/test_visual_lock_retention.py tests/test_camera_roi.py tests/test_visual_lock_replay_tools.py tests/test_visual_lock_live_trial.py tests/test_visual_lock_capture.py tests/test_vpi_visual_lock_native.py`:
  **115 passed,11 skipped**. Ten skips require native VPI/NVMM/CUDA setup,
  one requires unavailable `gi`. Pure tests cover loose/corner/edge geometry,
  competing blobs, weak/noisy evidence, deterministic ordering, seed-before-learn
  ordering/refusal, ring bounds, report geometry, replay operator provenance,
  one-guard orchestration and old/unlabeled report comparison.
- `python -m pytest -q` could not collect nine modules: unavailable `gi` and
  Pillow. Broader run excluding those nine modules:
  `python -m pytest -q --ignore=tests/test_streamer_frame_ids.py --ignore=tests/test_streamer_gst_video_writer.py --ignore=tests/test_streamer_hil_pose.py --ignore=tests/test_streamer_sim_mount.py --ignore=tests/test_tracking_reticle.py --ignore=tests/test_ui_overlay.py --ignore=tests/test_ui_return_video.py --ignore=tests/test_v2_hud_attitude.py --ignore=tests/test_v2_ui_hud.py`:
  **1024 passed,55 skipped,9 failed,20 subtests passed**. Failures in untouched
  files: two path-case assertions in hardware_config_preflight, five missing
  Pillow imports (hud_design2, sim_score1, ui_style2), missing trimesh mesh loader,
  and absent retained gimbal-fit artifact. No unrelated fixes/dependency installs
  made to hide environment limits. This broad run preceded the final three
  focused regression cases; all final focused cases pass.
- `python -m compileall -q jetson/visual_lock tools/review_roi_seeds.py tools/verify_visual_lock.py tools/replay_visual_lock_capture.py tools/visual_lock_replay_gpu.py tests/test_seed_refinement.py tests/test_roi_seed_review.py tests/test_vpi_visual_lock_native.py tests/test_visual_lock_capture.py`
  and `git diff --check` pass. Native compilation/kernels cannot be qualified on
  this Windows machine without Jetson VPI SDK/runtime.
- Exact Jetson commands and pass criteria: `docs/roi_seed_tightening.md`.
  Reviewer must rebuild, pass the unchanged six fixture gates, confirm loose
  thumb/open seeds initialize and retain at least as long as tight controls,
  refuse wall200,180,120,100 and inspect identical-input labeled clutter A/B.
  Frozen120-frame PNG repeats are initialization/retention evidence only; moving
  hand footage and live cadence remain unqualified. No motor test is required
  or authorized by this increment.

### 2026-10-19 - ROI seed tightening review fix (delegated Windows work)

- Based on4819f41 on `codex/roi-seed-tightening-fix`. No lab hosts, services,
  network sources, serial/bridge/HIL interfaces, motors or deployments touched.
- `jetson/visual_lock/seed.py` now keeps the operator box and records a
  refinement-skipped reason for divided, competing, compact or under-supported
  refinement. Only insufficient original in-box texture refuses. The existing
  target-scaled connectivity radius is a tightening eligibility check; separate
  multi-corner satellite clusters are preserved, avoiding body-only tightening
  of a drone with separated propellers. Only isolated outliers may be trimmed.
  Tightened geometry retains every dominant-support corner after the3px border
  exclusion and at least `min_points` after native-style4px suppression.
- `jetson/visual_lock/backend.py` probes a changed Harris window before any
  learning, because resizing can change detected features. Insufficient usable
  points restores the operator box before the single native initialization.
  Original diagnostic crop/corners/scores remain intact. No reseed after loss,
  gate defaults, Harris0.5, CLAHE-off default, native ABI or isolation changes.
- Fixed both review runner bugs: guard owner scanning excludes only its own
  invoking `tools.review_roi_seeds` parent, retaining unrelated-owner refusal;
  `run_suite` creates missing output parents. Tests cover both paths with local
  fake process trees and stubbed serialized children, without service commands.
- Final focused command:
  `python -m pytest -q -rs tests/test_seed_refinement.py tests/test_roi_seed_review.py tests/test_runtime_process_guard.py tests/test_visual_lock.py tests/test_visual_lock_acquisition.py tests/test_visual_lock_retention.py tests/test_camera_roi.py tests/test_visual_lock_replay_tools.py tests/test_visual_lock_live_trial.py tests/test_visual_lock_capture.py tests/test_vpi_visual_lock_native.py tests/test_visual_lock_egl_lifetime.py`:
  **139 passed,11 skipped** on Python3.14.4/Windows. Ten skips require native
  VPI/CUDA/NVMM setup; one requires `gi`. New pure coverage includes drone
  body/four-propeller and open-hand/finger layouts, small satellite clusters,
  compact/divided fallback, thin native support, strict border filtering,
  thumb-like tightening, accepted fallback through the session, and actual-window
  probe fallback before exactly one initialization while retaining diagnostics.
- `python -m pytest -q` stopped at **9 collection errors**: unavailable `gi`
  in four streamer modules and Pillow in five HUD/UI modules. No unrelated
  dependency/code changes made. `python -m compileall -q jetson/visual_lock tools/review_roi_seeds.py tools/run_visual_lock_trial_guard.py tests/test_seed_refinement.py tests/test_roi_seed_review.py`
  and `git diff --check` passed.
- Updated `docs/roi_seed_tightening.md` and `docs/visual_lock.md`. The former
  contains the exact outer-mode Jetson command, retained baseline comparison
  and review criteria: all baseline seeds preserved; clutter coverage no worse
  than baseline minus0.02 (rounded floors0.06/0.11/0.22/0.01/0.50 for
  seg1159/1920/2520/5155/6565); seg470/wall refuse; zero false tracking;
  thumb-loose retention >= baseline; open hands seed; fixtures unchanged.
  Native/recorded replay and those quality criteria remain **unverified here**;
  the pure layouts are analogues, not recovered clip measurements. No physical
  hardware testing is needed or authorized; the reviewer must run offline VPI
  replay on the Jetson and inspect the baseline comparison beyond internal
  runner acceptance before accepting this candidate.

### 2026-10-19 - camera ROI bench runs and Harris threshold (reviewer, camera only)

- Live camera ROI trials `deployments/idcs-camera-roi-live-20261019-0{1..4}`
  (Jetson `live_trial --source camera` and Pi `--visual-roi-trial` under the
  trial guard, ports 5595-5597, CONTROL OFF; return video recorded on the PC
  because the trial caps `return.h264` at 20 MB). No motors, bridge or serial.
- Run 01 used default Argus flip/white balance (upside down, red cast); later
  runs use `--argus-flip-method 2 --argus-wb-mode 3` as in
  `configs/controller/local_camera.yaml`.
- Runs 01-03 refused hand/desk seeds as textureless. Recorded frames with the
  hand inside the box confirmed the seed geometry was correct. A suspected
  Harris view-offset bug was tested (full-frame detection) and **retracted**:
  counts were unchanged and VPI python reproduced them. Cause: the absolute
  Harris `strengthThresh` 2 is too high for IMX219 contrast (hand 1 corner,
  desk 10). At 0.5: hand 21, desk 43, wall/ceiling 0 (commit e43a3a0).
- Offline replays at 0.5 (`IDCS-trials/camera-roi-harris-fix-20261019`):
  clutter 5/6 seed (was 1/6), coverage 0.03-0.52, no false tracking, the six
  fixture gates unchanged. Per-frame diagnostics: surviving points track well
  (FB median ~0.02 px); runs end on corner depletion (replenishment adds 0-3)
  or background points inside loose boxes.
- CLAHE A/B (`camera-roi-clahe-20261019`, clip 2 and 4): about twice the
  target corners but also background corners; runs end on "inconsistent
  feature motion". No net gain; kept as an off-by-default trial switch. Cost
  ~0.2 ms native, ~0.7 ms per frame total.
- Run 04: hand tracked 6.7 s with a snug box (159x135, 11-30 points), lost
  abruptly (30 -> 0 points, likely motion blur). Live processing ~20 ms per
  frame (~35 fps) against ~12 ms offline.

### 2026-10-19 - seed tightening review, tightening switched off, LK wait reduction

- Reviewed Codex 4819f41 (rejected: refused all clutter seeds) and 23e368d
  on the Jetson with `tools.review_roi_seeds` in one guard (~70 s instead of
  ~40 s per replay). 23e368d preserved every clutter seed with identical
  metrics but did not tighten the loose thumb box (lost at frame 3 on spread).
- The tight open-hand box 438,299,124,91 is refused with tightening off too:
  fewer than 8 corners at threshold 0.5. It is not a tightening regression.
- Decision: keep the seed probe diagnostics and review tool; refinement only
  with `IDCS_VPI_SEED_REFINE=1`, default off. With it off, the review table is
  identical to the threshold-0.5 baseline (only seg470's refusal wording
  differs). Snug operator boxes remain the way to seed hands.
- Per-stage profiling switch `IDCS_VPI_PROFILE=<jsonl>` (syncs after each
  stage; overhead measured negligible, 12.08 vs 12.14 ms per frame). Offline,
  real footage, ~10 ms native per frame: 4 LK passes 6.5 ms, gray+pyramid
  1.8, DCF 0.9, Harris replenishment 0.6 (97% of frames), template update 0.3;
  Python adds ~2 ms (fusion ~1.7 ms).
- Native benchmark under the guard (`camera-roi-lk-pipeline-20261019/lk_bench*`):
  one LK pass waits ~1.4 ms but costs ~0.1 ms when queued; size, points and
  iterations do not matter; ~0.35 ms per pyramid level; VPI starts work only
  on sync unless `vpiStreamFlush` is called. With DeepStream running the same
  pass waits ~4 ms, so live GPU sharing likely dominates the live gap.
- Queueing forward and backward passes together changed results (submission
  reads input keypoints on the host), so it was dropped. Interleaving the
  adjacent backward and reference forward passes (3 waits for 4 passes) is
  bit-identical on every replay and gives 12.1 -> 11.4 ms per frame offline.
- Open: profiled live bench run; replenish cadence and reference-check cadence
  would save ~0.6/~0.8 ms but change behaviour and need clip validation.

### 2026-10-19 - deploy-99 tooling preparation (local, not deployed)

- Dry review of a deploy-99 rollout from deploy-98 found three refusals in
  `tools/deployment.py`: removed config files had no review path, the shared
  config gate required evidence on hosts that never ran live configuration,
  and the Pi stage applied the PC/Jetson shared gate.
- Fixes: a removed file passes only with a policy entry `{"removed": true,
  "before": <hash>}`; a host with neither `live.yaml` nor `config-shared.json`
  passes as `bootstrap`; the Pi records the gate as not applicable unless
  `--shared-status` is given; `scripts/deploy.sh` passes `IDCS_CONFIG_POLICY`
  to stage/plan on every host. Three new deployment tests; 111 deployment and
  shared-config tests pass.
- All hosts were verified running clean from `IDCS-releases/deploy-98`. No
  tag, stage or deployment was made; deploy-99 waits for the integration of
  live-config with the camera ROI line.

### 2026-10-19 - unattended live camera ROI timing (camera only, CONTROL OFF)

- `integrate-99` 039a836 built in `IDCS-trials/camera-roi-live-profile-20261019`;
  two 60 s live runs (`deployments/idcs-camera-roi-live-profile-20261019-{profiled,plain}`)
  under the trial guard with a fixed seed 140,440,120,140 on static desk
  equipment, return video to Pi and PC. No operator, Pi trial display, motors,
  bridge or serial. Normal camera services restored after each run.
- Both runs tracked the full 60 s (33 seed corners, ~32 points). Processing
  p50 19.1 ms, so 35.4 of 60 fps are processed; the LK wait reduction did not
  change the live rate (run 04 ~20 ms). Profiling did not change the timing.
- Live native ~13.9 ms against ~9.8 offline: input wrap/convert/pyramid 4.5 ms
  (1.8 offline), the three LK waits 7.9 ms (6.8 offline), template update
  1.25 ms (runs every frame on a static target; 31% of frames offline).
  Python session/V2 work ~5 ms against ~2 offline.
- To process every frame (16.7 ms) about 2.5 ms must go. Next measurements:
  split the wrap stage (wrapper vs convert vs pyramid) and sample the live
  Python process; both can run unattended.
- Second unattended run (`deployments/idcs-camera-roi-live-profile2-20261019-sampled`,
  build with the wrap stage split, Python sampled by the new dependency-free
  `tools/sample_python_threads.py` because pip has no py-spy for this Jetson):
  processing p50 19.4 ms (sampler overhead ~0.3 ms). Input stage live: EGL
  wrapper 1.0 ms, RGBA->gray convert 2.6 ms, pyramid 1.1 ms. Python worker per
  frame: native process ~13 ms, commit ~1.7, fusion ~4 (robust_similarity:
  einsum/quantile/norm/stack/partition/unique on small arrays), NVMM
  borrow/release ~1, publish ~0.4.
- Processing is never under the 16.7 ms frame period, so the session works
  through a backlog: consecutive frames 1220 times, gaps of 2-6 frames 865
  times, and results lag the camera by 60 ms p50 (78 ms p95).

### 2026-10-19 - fusion restructuring (no behaviour change)

- `robust_similarity` applies the 96 similarity hypotheses with explicit
  arithmetic instead of `einsum` (generic path was 40% of fusion time; two-term
  sums are exact in either order), caches the spaced pair indices per point
  count, and `_similarity` reuses its means. `common/perception` finite-number
  validation takes exact-type fast paths before the slow `typing.Mapping`
  check; the original checks remain as the fallback.
- Equivalence: every top-level `VisualLock` call (init/seed/fail/check_frame/
  evaluate/snapshot) was recorded on the Jetson during a full review run
  (fixtures, hand frames, six clutter clips; review table unchanged) and
  replayed. On the Jetson the new code reproduces the recording exactly
  (results and object state after every call); on the PC old and new match
  exactly (x86 differs from aarch64 in the last float bit, so cross-CPU
  comparison is not exact). Full PC suite: same environmental failure set.
- Timing per evaluate: PC 2.2 -> 0.72 ms; Jetson offline 2.15 -> 1.29 ms
  (real-footage clips ~1.1 -> 0.78). Live 60 s unattended run
  (`deployments/idcs-camera-roi-fusion-opt-20261019-plain`, same fixed seed):
  processing p50 19.1 -> 18.2 ms, 35.5 -> 36.9 fps; still above 16.7 ms, lag
  unchanged at ~60 ms. Next target: live RGBA->gray convert (2.6 ms live).

### 2026-10-19 - live input as registered CUDA pointer (trial switch, camera only)

- Cause of the 2.6 ms live convert (bench `IDCS-trials/camera-roi-convert-20261019`,
  under the trial guard): the RGBA->gray kernel itself is 0.16 ms; a VPI
  EGLImage wrapper costs ~2.3 ms each time it is created or re-pointed, even
  at the same buffer. A wrapper kept per pool buffer is fast but returns
  **stale pixels** (36/40 frames, for CPU and VIC writes alike), so VPI
  EGLImage wrappers cannot be cached. Live frames are pitch-linear (VPI cannot
  convert block-linear RGBA at all).
- Registering each NVMM pool buffer with CUDA once (`cuGraphicsEGLRegisterImage`)
  and wrapping its device pointer as CUDA pitch-linear matched a fresh EGL
  wrapper on 40/40 VIC-written frames at 0.67 ms vs 4.0 ms.
- Change: `vll_cuda` (live surface) registers a pool buffer on first borrow,
  keeps its EGL mapping, and attaches the registration to the GstBuffer as
  qdata, undone when the buffer is freed (before its memory). It refuses if
  the EGL mapping was not made by this borrow or the frame changed under the
  registration; Python then uses the EGLImage path and counts the fallback.
  The tracker keeps one CUDA wrapper per (pointer, pitch), bounded at 16.
  Opt-in `IDCS_VLL_CUDA_INPUT=1` (default off); `IDCS_VLL_CUDA_VERIFY=N`
  compares the full-frame gray of every 10th live frame via both paths
  (separate never-seeded backend). Report: `gpu_input`, `cuda_input_fallbacks`,
  `cuda_input_verification`.
- Offline review (EGL/host paths): comparison table identical. PC suite: same
  environmental failure set; new `tests/test_visual_lock_live_surface.py`.
- Live, unattended, fixed seed, 60 s each (`IDCS-trials/camera-roi-cuda-input-20261019`,
  `summary-v2.txt`; first round without the wrapper cache in `runs-v1`):

  | | EGL (same session) | CUDA input |
  |---|---|---|
  | processing p50 / p95 | 17.9 / 20.0 ms | 12.9 / 15.1 ms |
  | frames processed | 2224 (37 fps) | 2872 (48 fps) |
  | consecutive frames | 62% | 78% |
  | result lag p50 / p95 | 57 / 77 ms | 46 / 64 ms |

  Native live input: wrapper 0.72 -> 0.01, convert 2.6 -> 0.33, pyramid 1.1.
  Verification: 2 x 100 live frames byte-identical, 0 fallbacks in 6 runs.
- One profiled run lost the target 57 s in on "source frame gap" (150 ms):
  all GPU stages slowed together for ~20 frames. It coincides to the second
  with the hourly RustDesk service relaunch (17:42:20, 18:42:23), not with
  the input change. The same hiccup can cost a lock in normal use.
- Remaining above 60 fps: per-frame work outside native processing (borrow,
  publish, GStreamer), LK waits ~8 ms, learn ~1.1 ms.

### 2026-10-19 - RustDesk restart contained (Jetson system change, user-approved)

- RustDesk's `--service` respawns its `--server` child every hour (~:42,
  drifting +2-4 s per hour; journal "cannot open display"). Measured across
  the 21:42:36 restart (`deployments/idcs-camera-roi-rustdesk-window-20261019`,
  tegrastats 100 ms + top): all six cores rose to 50-81% for ~1 s, GPU stayed
  ~1%. So the earlier lost lock was CPU starvation of the tracker's
  submit/sync threads, not GPU contention. (The tracker itself was not
  exercised: room lights off, seed crop mean 19/255, seed refused.)
- Installed `/etc/systemd/system/rustdesk.service.d/idcs-low-priority.conf`:
  `CPUSchedulingPolicy=idle`, `Nice=19`, `IOSchedulingClass=idle`,
  `CPUWeight=1`, `AllowedCPUs=5`; all RustDesk processes confirmed IDL on
  core 5. Undo: remove the file, `daemon-reload`, restart rustdesk.
- Pending: an unattended run across a :42 restart with the room lit.

### 2026-10-19 - CUDA input made the default (user decision)

- `IDCS_VLL_CUDA_INPUT` now defaults to on; `IDCS_VLL_CUDA_INPUT=0` restores
  the EGLImage path. Basis: six live runs with 0 fallbacks and 2 x 100
  byte-identical verified frames (previous entry). No deployed unit runs the
  visual lock (it runs only through `live_trial`), so deployments do not
  change behaviour.

### 2026-10-19 - deploy-99 tagged, activated and verified on all three hosts

- User approved: `main` fast-forwarded to `integrate-99` (`11cf19e`, local
  only, not pushed) and tagged `deploy-99`. Stage with the reviewed config
  policy (`IDCS-build/deploy-99-config-policy.json`, copied from the session
  scratchpad): all 13 config differences per host matched reviewed entries.
- Jetson validation first refused on the missing detector engine: release
  assets are outside git. The three deploy-98 asset links were recreated in
  the deploy-99 release (detector engine in `~/idcs-models/yolo`, swarm engine,
  YOLO26 parser in `deployments/native-assets/48eaa5e9...`) after confirming
  the parser source and swarm ONNX are unchanged since deploy-98.
- Validation: PC 294 passed/4 skipped/8 subtests, Jetson 317 passed, Pi 82.
- Jetson activation and verify: services from deploy-99, pipeline 57.96 fps on
  repeat verify, 0 automatic restarts; bridge/serial/controller inactive.
- Pi activation first refused before changing anything: `idcs-operator-display`
  had restarted itself (NRestarts 42 -> 43) when the Jetson restart cut its
  return video. Re-plan, re-validate, then activation and verify passed:
  video 30.1 fps, 0 restarts. Note: the display had restarted 42 times under
  deploy-98; it exits on video loss and relies on systemd restart.
- PC (only hud-relay and pc-mode-agent active): plan, validate, activate,
  verify passed. Audit: every installed unit on all hosts references deploy-99.
- Rollback receipts and plans: `deployments/managed/deploy-99/{pc,jetson,pi}/`.
  deploy-98 release and all trials kept.

### 2026-10-19 - py-spy survey of running services (read-only)

- py-spy 0.4.2 binaries (from the PyPI wheels; an aarch64 wheel exists) in
  `~/idcs-devtools/py-spy/` on Jetson and Pi; service venvs untouched. Jetson
  needs sudo (ptrace_scope 1); Pi has no Yama; the PC has ptrace_scope 1 and no
  passwordless sudo, so PC services were not attached. `--native` costs several
  ms per sample on the Jetson (67 of 500 samples in 5 s) and was not used live.
- 60 s, 100 Hz, per thread, deploy-99, room dark (no detections, tracker
  idle): Jetson `IDCS-trials/pyspy-20261019/`, Pi `~/pyspy-20261019/`.
  DeepStream held 59.7 fps during sampling. Samples on `time.sleep` lines are
  counted as busy on these hosts, so busy shares are upper bounds.
- DeepStream runtime: 94% CPU, of which Python only ~6% of a core; the metadata
  probe is ~0.8 ms per frame (socket send, pydantic dump/validate). The rest
  is native (GStreamer/nvinfer/OSD/encoder); needs GStreamer tracers or perf.
- Shadow controller (`jetson.control.video_runtime`): 14% CPU with nothing to
  do. Main loop drains each ZMQ socket with NOBLOCK (exception per empty
  socket) and sleeps <= 2 ms, ~500 wakeups/s; 42% of its samples sit on the
  sleep line (297). A `zmq.Poller` with the tick deadline would idle and react
  without the up-to-2 ms delay.
- Pi operator display: 59% CPU, Python ~16% of a core; the return-RTP pad
  probe (`rpi/display/video.py:_on_return_rtp`) runs per RTP packet (~1,800/s
  at 20 Mbit/s all-intra) and keeps its streaming thread ~9% busy, competing
  for the GIL. Rest is native decode/compositing.
- Pi panel runtime (`rpi.runtime_control`): 20% CPU; timed loop sleeping to the
  next switch/publish tick, plus ADC and lgpio polling threads (~5% and ~4%).
- Operator agent 7%, recorder 1% of a core: no issue.
- Not representative of: lit scene with detections, live visual lock, motors.

---

This journal is closed as of 2026-10-20. New entries go in
[docs/journal.md](journal.md).


### 2026-11-16 ? live queue policy (Codex; offline candidate)

Base a2e60d1b, isolated branch codex/queue-policy. Added depth-one leaky raw
handoffs through PC/Jetson/Pi live graphs, directly isolated every live decoder,
and replaced compressed FIFOs/120-AU leakage with native bounded complete-AU
mailboxes and SPS/PPS+IDR recovery. Native streaming/loss events/feedback do not
acquire the GIL. Added PC uplink AVPF feedback5001/SR5005, next-input encoder
keyframe handling, exact buffer-list identity probes and resident GPU epoch
fences. Bounded header/evidence histories; latest telemetry conflates; command
ACK/expiry and deterministic file replay retain their own rules.

Inventory: docs/live_queue_policy_inventory.md (67 reviewed entries). Report:
deployments/handoff/codex-queue-policy-report.md, also copied to the canonical
parent-project handoff. Evidence: parent-project deployments/handoff/
queue-policy-20261116/. Final reproduction65 passed. Full RTP/CPU decoder
consumer stall1669.901ms: all10871 packets/64 decoded frames continued;
newest source age6.639ms and recovery1.088ms (<16.667ms).
Pixel hashes match pristine decode after fragment-loss/keyframe resync; native
jitter also drains while Python holds the GIL for350ms, including packet loss.

85-file regression:1414 passed,5 skipped,11 subtests, one panel-status failure
also reproduced unchanged on clean a2e60d1b. Final affected focused set253 pass.
New permanent graph/source guards and native tests join the deployment test
selection. Native engine requires target build/preflight/hashes before later
activation; no Python streaming fallback. No push, stage/install, service action,
live window, remote Jetson/Pi contact, motor/serial/HIL or external network use.
Claude authorization remains required for all live validation in the report.

## 2026-11-17 - Physical-panel ROI waiting/menu flow (r165 hotfix candidate)

Handoff: deployments/handoff/codex-roi-panel-flow-20261117.md. Branch
codex/roi-panel-flow starts at r165 source 02f51918. Manual OFF may open ROI;
its dim waiting box leaves every stick direction with the ordinary menu.
Manual ON uses readable FIRE CTRL OFF for editing, and the unchanged fresh
OFF-to-ON edge for exact displayed-frame locking. Manual OFF clears the
unsubmitted edge/cache lease; explicit resident locks retain their prior rules.
FIRE CTRL ON/unreadable have persistent actionable hints. The editor box is
always visible, dim when it cannot move. Physical sizing uses the existing
Box size menu presets; Enter remains the keyboard free-size shortcut.

Deterministic affected suite: 361 passed, 1 warning (18.06s).
New panel-only Camera/SIM sequences use no menu buttons/keys, exercise toggles,
unreadable contact and E-stop, verify exact frame/box seed geometry, and traverse
every software operator menu entry and confirmation using only four stick
directions. Older closure/refusal fixtures were updated for the requested
waiting state. Workflow lock/release, movement, E-stop and identity rules are
unchanged. No motor/HIL/serial activation or push. Sealed install/live evidence
will be recorded in deployments/handoff/codex-roi-panel-flow-report.md.
