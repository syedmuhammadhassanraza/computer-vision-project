# PitchVision

Interactive football computer-vision project for real-time processing of prerecorded footage, offside-position review, and homography-based pitch reconstruction. It includes eleven dashboard pages and labels estimates separately from measured results.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Run the project checks with `python -m unittest discover -s tests -v`. They check Python parsing, all eleven dashboard routes, the core CV module surface, and synthetic offside geometry cases. A real video/model smoke test still needs the packages and YOLO weights installed.

The first analysis may fetch YOLO model weights (`yolo11n.pt`). You can enter an existing local weights path in the sidebar.

Optional shirt OCR needs the Tesseract OCR application installed separately from the Python packages. Install Tesseract for your OS, enable **Try shirt-number OCR** in the sidebar, and enter its executable path if it is not on PATH.

## Use

Upload an MP4/MOV/AVI/MKV/WebM, paste a public video-page link (including a supported YouTube replay) and select **Load video from link**, or choose **Auto-detect link** and paste a browser URL or direct MP4/HLS/RTSP URL. Browser pages are passed through yt-dlp and downloaded to a temporary local file; direct streams are opened through OpenCV/FFmpeg. A page with only text, scores, or statistics has no match frames to analyze. The provided Score808 how-to URL is one such article. Click four visible pitch corners in order (top-left, top-right, bottom-right, bottom-left), choose the attacking team cluster and attack direction, then select **Analyze video**. During processing, annotated frames and the mini pitch update. Use the sidebar to switch among all eleven dashboards. Select an analyzed frame near the pass for offside review.

## Eleven dashboards

1. Home: source, clip details and calibration quality checklist; if corners are not calibratable, still shows an explicitly approximate image-space pitch.
2. Video analysis: playback controls, frame stepping and detection timeline.
3. Tactical pitch: projected players, IDs, trails, ball and line.
4. Offside analysis: pass-frame selection, clear line, close-call band, manual ball/defender corrections and explanation. An image-space fallback avoids blank results when calibration is unavailable; it is not metric and cannot enforce the halfway-line rule.
5. Player analytics: track statistics, route, heatmap and shirt number review.
6. Team analytics: possession estimate, team heatmaps and manually confirmed pass network.
7. Ball analytics: approximate trajectory and speed plus possession timeline.
8. Camera and performance: measured frame rate, inference latency, CPU/GPU availability and calibration status.
9. Classical view: grass mask, Canny edges and Hough segments.
10. Evaluation: user-labeled offside frame metrics and a table of metrics needing external ground truth.
11. Export: MP4, CSV, JSON, PNG, pass list, report and a ZIP bundle.

The first ten pages show a 2D pitch preview. Export focuses on files and does not show the pitch.

## CV pipeline

- YOLO person and sports-ball detections (COCO classes 0 and 32), with persistent ByteTrack IDs.
- Median upper-torso HSV features and two-cluster k-means for frame-level team grouping.
- Four-point planar homography to a 105 × 68 m canonical pitch.
- Player bottom-center points as approximate ground-contact coordinates.
- Second-last defender line in pitch coordinates, projected into the camera image.
- CSV records with frame index, timestamp, track ID, team cluster, confidence, bounding box and projected coordinates.
- Optional shirt-number OCR and reviewer-entered identity verification.
- Ball and halfway-line constraints, opponent-half check, and a ±0.75 m uncertainty band.
- Manually confirmed passes and a nearest-player possession estimate with unknown/contested outcomes.

## Scope

The result is an **offside candidate**, not an official decision. The prototype does not reliably determine the exact pass instant, active involvement, goalkeeper identity, or ball ground-contact coordinates. Ball-center projection is approximate, particularly for airborne balls. Shirt-number OCR is best-effort and needs manual verification. Team IDs may switch between frames. Calibration assumes a planar pitch and correctly ordered corners; camera motion, lens distortion, and corner errors reduce accuracy. Public video-page links are resolved with yt-dlp and require an internet connection to load; private/sign-in protected pages may fail. Optional OCR also requires the Tesseract application installed on the computer; the Python wrapper alone is not the OCR engine. Direct live URLs must be streams reachable by OpenCV/FFmpeg.

See [PROJECT_STATUS.md](PROJECT_STATUS.md) for an implementation audit, including features that remain future work.

