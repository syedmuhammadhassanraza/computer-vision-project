# PitchVision dashboard and feature audit

This status distinguishes code that is present from estimates and future work. No benchmark values are invented.

## Dashboard checklist

| # | Dashboard | Status | What it does now | Limits / next work |
|---|---|---|---|---|
| 1 | Home | Implemented | Upload, public video link, auto-detected browser/direct stream URL, media details, green-area and resolution checks, calibration checklist, processing controls, mini pitch. | Clip-quality check is heuristic; it does not predict model accuracy. |
| 2 | Video analysis | Implemented | Paces frame reading at a chosen rate when inference can keep up, displays annotated frames during processing, keeps timestamps, supports browser playback speed and single-frame stepping, and plots analyzed detections. | Actual rate depends on inference speed; the video is not guaranteed to stay synchronized to wall clock. |
| 3 | Tactical pitch | Implemented | Four-point homography in metres when calibrated; otherwise player/ball detections are normalized into an explicitly labeled image-space map. IDs, team clusters and sampled trails are shown. | Fallback geometry is not metric; one manual homography is used for the clip; camera pan/zoom is not compensated. |
| 4 | Offside analysis | Implemented with estimates | Select an analyzed frame, choose team and direction, compare against defender and ball, apply halfway rule when calibrated, show a bright line and close-call band, manually set defender/ball x, click the ball, and review active involvement. A manual defender coordinate can replace an unavailable second defender. | Without calibration, uses image-space x comparisons only and cannot apply halfway rule. Defender/keeper roles and exact pass instant are not automatic; ground projection does not measure all playable body parts. |
| 5 | Player analytics | Partial | ByteTrack track IDs, detections per player, confidence, approximate speed/distance, route chart, individual heatmap, optional shirt OCR and manual shirt-number verification. | OCR is best effort; no re-identification model, sprint classification, fatigue trend, or pose/foot-keypoint comparison. |
| 6 | Team analytics | Partial | Team color clusters, nearest-player possession estimate with unknown/contested states, team heatmaps, manually confirmed passes and a pass network. | Possession is proximity-based; team IDs may change; formation and attacking/defensive-third analysis are not implemented. |
| 7 | Ball analytics | Partial | Detected ball trail, approximate projected speed, and possession timeline. | Airborne ball projection is unreliable; automatic pass/shot detection and smoothed trajectory filter are not implemented. |
| 8 | Camera and performance | Partial | Measured processing throughput, per-inference latency, CPU snapshot, CUDA availability/memory and calibration-input status. | Camera pan/zoom, GPU utilization, stage-by-stage timing, and independently measured calibration error are not implemented. |
| 9 | Classical view | Implemented as a view-only tool | HSV grass mask, morphology, Canny edges and Hough line segments for the selected frame. | Classical lines are not matched automatically to pitch landmarks or used to update homography. |
| 10 | Evaluation | Partial | Manual reference labels for selected offside frames; reports accuracy/precision/recall with sample count. | Detection mAP/precision/recall, IDF1/HOTA, position RMSE and broad offside benchmarks need annotated ground truth. |
| 11 | Export | Implemented | Annotated MP4, all detections/tracks CSV, player stats CSV, confirmed passes CSV, JSON, PNG snapshot, text report and complete ZIP. | Export size depends on input length and number of detections. |

All dashboards except Export include a 2D pitch view or preview. Without four calibration corners, analyzed detections still populate a clearly labeled normalized image-space map; these coordinates are approximate and are not pitch metres.

## What counts as measured, estimated, or unknown

- **Measured in the run:** frames processed, elapsed time, processing FPS, model inference latency, model confidence outputs and manually labeled evaluation metrics.
- **Estimated:** team cluster, player ground point, pitch coordinates, speed/distance, possession, ball trajectory and offside candidate.
- **Unknown unless separately annotated:** official offside offence, actual active involvement, detection ground truth, tracking IDF1/HOTA, surveyed-position error and camera motion.

## Validation performed

- Python 3.12 syntax compilation: passed for `app.py` and `vision.py`.
- Source and geometry tests: 3 passed. They verify the eleven dashboard routes, expected core CV module functions, synthetic right/left attack, close-call, manual-line cases, and image-space fallback projection.
- Runtime launch was attempted but stopped at `No module named streamlit`; none of the project runtime packages are installed here. Video/model smoke tests therefore could not run. Install `requirements.txt` before running the app.

## Recommended next milestones

1. Run the app on the target computer with local model weights and a short sample clip; tune model confidence, frame stride and player-ID stability.
2. Add saved frame annotations and ground-truth clips, then measure detector, tracking, homography and offside metrics.
3. Add a goalkeeper/manual player-role control and temporal team-ID stabilization.
4. If the term timeline permits, add camera-motion compensation, pose keypoints, sprint segmentation, formation recognition and automatic pass candidates.

