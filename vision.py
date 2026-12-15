"""Computer vision primitives for Pitch Vision.

Coordinates use pixel centers for detections and a 105 x 68 metre pitch for
the canonical plane. Player feet are projected into the plane before the
defensive line and offside comparison are calculated.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0
PITCH_CORNERS = np.float32([[0, 0], [PITCH_LENGTH, 0], [PITCH_LENGTH, PITCH_WIDTH], [0, PITCH_WIDTH]])


@dataclass
class Detection:
    box: tuple[int, int, int, int]
    confidence: float
    kind: str
    team: int = -1
    pitch_xy: Optional[tuple[float, float]] = None
    track_id: Optional[int] = None


class Detector:
    """Ultralytics YOLO detector (person + sports ball) with a clear model boundary."""
    def __init__(self, model_name: str = "yolo11n.pt", confidence: float = 0.25):
        from ultralytics import YOLO
        self.model = YOLO(model_name)
        self.confidence = confidence

    def detect(self, frame: np.ndarray) -> list[Detection]:
        # ByteTrack associates detections across consecutive frames; persist keeps
        # track IDs alive between calls to detect() for the same video.
        result = self.model.track(frame, conf=self.confidence, classes=[0, 32],
                                  tracker="bytetrack.yaml", persist=True, verbose=False)[0]
        found: list[Detection] = []
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            cls, conf = int(box.cls[0]), float(box.conf[0])
            track_id = int(box.id[0].item()) if box.id is not None else None
            found.append(Detection((x1, y1, x2, y2), conf, "player" if cls == 0 else "ball", track_id=track_id))
        return found


def team_colors(frame: np.ndarray, detections: list[Detection]) -> tuple[list[Detection], Optional[tuple[tuple[int, int, int], tuple[int, int, int]]]]:
    """Cluster the upper-torso HSV colors into two outfield team groups."""
    samples, eligible = [], []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    for d in detections:
        if d.kind != "player":
            continue
        x1, y1, x2, y2 = d.box
        w, h = x2 - x1, y2 - y1
        patch = hsv[max(0, y1 + int(h * .18)):max(y1 + 1, y1 + int(h * .55)), max(0, x1 + int(w * .2)):max(x1 + 1, x2 - int(w * .2))]
        if patch.size:
            # Hue and saturation reduce sensitivity to brightness changes.
            samples.append(np.median(patch.reshape(-1, 3), axis=0).astype(np.float32))
            eligible.append(d)
    if len(samples) < 2:
        return detections, None
    data = np.asarray(samples, np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .5)
    _, labels, centers = cv2.kmeans(data, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    # Give the clusters a stable order by hue (k-means itself assigns arbitrary IDs).
    order = np.argsort(centers[:, 0])
    relabel = np.empty(2, dtype=np.int32)
    for stable_id, raw_id in enumerate(order):
        relabel[raw_id] = stable_id
    colors = tuple(tuple(map(int, cv2.cvtColor(np.uint8([[centers[i]]]), cv2.COLOR_HSV2BGR)[0, 0])) for i in order)
    for d, label in zip(eligible, labels.flatten()):
        d.team = int(relabel[label])
    return detections, colors


def read_jersey_number(frame: np.ndarray, box: tuple[int, int, int, int]) -> Optional[str]:
    """Best-effort jersey OCR; returns a short digit string or None.

    Tesseract must be installed separately. Broadcast footage often lacks enough
    pixels for useful shirt-number recognition, so callers should retain the raw
    candidate and let a reviewer verify it.
    """
    try:
        import pytesseract
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        # Central chest region excludes most arms and shorts.
        xa, xb = max(0, x1 + int((x2-x1)*.22)), min(w, x2 - int((x2-x1)*.22))
        ya, yb = max(0, y1 + int((y2-y1)*.16)), min(h, y1 + int((y2-y1)*.52))
        crop = frame[ya:yb, xa:xb]
        if crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        text = pytesseract.image_to_string(gray, config="--psm 11 -c tessedit_char_whitelist=0123456789")
        digits = "".join(ch for ch in text if ch.isdigit())
        return digits if 1 <= len(digits) <= 2 else None
    except Exception:
        return None


def homography(image_points: list[tuple[float, float]]) -> Optional[np.ndarray]:
    if len(image_points) != 4:
        return None
    src = np.asarray(image_points, dtype=np.float32)
    if abs(cv2.contourArea(src.reshape(-1, 1, 2))) < 500:
        return None
    if not cv2.isContourConvex(src.reshape(-1, 1, 2)):
        return None
    matrix, _ = cv2.findHomography(src, PITCH_CORNERS, 0)
    return matrix


def project_players(detections: list[Detection], matrix: Optional[np.ndarray],
                    frame_shape: Optional[tuple[int, int]] = None) -> list[Detection]:
    """Map detections to pitch metres, or an explicitly approximate image-space pitch."""
    if matrix is None and frame_shape is None:
        return detections
    frame_h, frame_w = frame_shape if frame_shape is not None else (0, 0)
    for d in detections:
        if d.kind == "player":
            x1, _, x2, y2 = d.box
            point = [((x1 + x2) / 2), y2]
        elif d.kind == "ball":
            x1, y1, x2, y2 = d.box
            point = [((x1 + x2) / 2), ((y1 + y2) / 2)]
        else:
            continue
        if matrix is not None:
            px, py = cv2.perspectiveTransform(np.float32([[point]]), matrix)[0, 0]
            d.pitch_xy = (float(px), float(py))
        elif frame_w > 0 and frame_h > 0:
            d.pitch_xy = (float(np.clip(point[0] / frame_w * PITCH_LENGTH, 0, PITCH_LENGTH)),
                          float(np.clip(point[1] / frame_h * PITCH_WIDTH, 0, PITCH_WIDTH)))
    return detections


def offside_decision(detections: list[Detection], attacking_team: int, attack_direction: int = 1,
                     ball_x: Optional[float] = None, defender_x_override: Optional[float] = None,
                     require_halfway: bool = True) -> dict:
    """Compare attacker foot positions to second-last defender on the pitch plane.

    attack_direction=1 means toward increasing pitch x. Referee interpretation
    still requires the moment the ball is played and active involvement.
    """
    players = [d for d in detections if d.kind == "player" and d.pitch_xy is not None]
    attackers = [d for d in players if d.team == attacking_team]
    defenders = [d for d in players if d.team >= 0 and d.team != attacking_team]
    if (len(defenders) < 2 and defender_x_override is None) or not attackers:
        reason = "Need two projected opponents or a manual defender-line override." if len(defenders) < 2 and defender_x_override is None else "No projected players in the selected attacking-team cluster. Check the attacking-team setting."
        return {"status": "insufficient", "line_x": None, "candidates": [], "reason": reason}
    defenders.sort(key=lambda d: d.pitch_xy[0], reverse=attack_direction == 1)
    # Defender closest to own goal is second last when ordering toward attack.
    defender_x = defender_x_override if defender_x_override is not None else defenders[1].pitch_xy[0]
    limits = [defender_x]
    if require_halfway:
        limits.append(PITCH_LENGTH/2)
    if ball_x is not None:
        limits.append(ball_x)
    line_x = max(limits) if attack_direction == 1 else min(limits)
    candidates = []
    halfway = PITCH_LENGTH / 2
    for d in attackers:
        x = d.pitch_xy[0]
        in_opponents_half = (x > halfway if attack_direction == 1 else x < halfway) if require_halfway else True
        margin = x-line_x if attack_direction == 1 else line_x-x
        ahead = margin > .75 and in_opponents_half
        close = abs(margin) <= .75 and in_opponents_half
        candidates.append({"box": d.box, "track_id": d.track_id, "x": x, "ahead": ahead,
                           "close": close, "in_opponents_half": in_opponents_half, "margin_m": abs(margin)})
    status = "candidate" if any(c["ahead"] for c in candidates) else ("close" if any(c["close"] for c in candidates) else "onside")
    return {"status": status, "line_x": line_x, "defender_x": defender_x, "ball_x": ball_x,
            "uncertainty_band_m": .75, "halfway_applied": require_halfway,
            "coordinate_mode": "metric" if require_halfway else "image_normalized", "candidates": candidates}


def draw_analysis(frame: np.ndarray, detections: list[Detection], decision: dict,
                  matrix: Optional[np.ndarray] = None, attacking_team: int = 0) -> np.ndarray:
    out = frame.copy()
    team_palette = [(80, 175, 255), (255, 120, 90)]  # BGR
    for d in detections:
        x1, y1, x2, y2 = d.box
        color = (80, 230, 120) if d.kind == "ball" else (145, 145, 145)
        if d.kind == "player" and d.team >= 0:
            color = team_palette[d.team]
        candidate = d.kind == "player" and any(c["box"] == d.box and c["ahead"] for c in decision.get("candidates", []))
        close = d.kind == "player" and any(c["box"] == d.box and c.get("close") for c in decision.get("candidates", []))
        if candidate:
            color = (50, 70, 255)
        elif close:
            color = (30, 185, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = "BALL" if d.kind == "ball" else (f"T{d.team + 1}" if d.team >= 0 else "PLAYER")
        if d.kind == "player" and d.track_id is not None:
            label = f"#{d.track_id} {label}"
        label = f"{label} {d.confidence:.2f}"
        cv2.putText(out, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 2, cv2.LINE_AA)
    if matrix is not None and decision.get("line_x") is not None:
        inv = np.linalg.inv(matrix)
        band = float(decision.get("uncertainty_band_m", .75))
        band_plane = np.float32([[[decision["line_x"]-band,0]],[[decision["line_x"]+band,0]],
                                 [[decision["line_x"]+band,PITCH_WIDTH]],[[decision["line_x"]-band,PITCH_WIDTH]]])
        band_image = cv2.perspectiveTransform(band_plane, inv)[0].astype(np.int32)
        shade = out.copy()
        cv2.fillConvexPoly(shade, band_image, (20, 150, 225), cv2.LINE_AA)
        out = cv2.addWeighted(shade, .16, out, .84, 0)
        line_pitch = np.float32([[[decision["line_x"], 0]], [[decision["line_x"], PITCH_WIDTH]]])
        endpoints = cv2.perspectiveTransform(line_pitch, inv)[0].astype(int)
        p1, p2 = tuple(endpoints[0]), tuple(endpoints[1])
        cv2.line(out, p1, p2, (0, 0, 0), 7, cv2.LINE_AA)
        cv2.line(out, p1, p2, (50, 245, 255), 3, cv2.LINE_AA)
        cv2.putText(out, "ESTIMATED OFFSIDE LINE", (max(8, p1[0] + 8), max(28, p1[1] + 28)),
                    cv2.FONT_HERSHEY_SIMPLEX, .62, (50, 245, 255), 2, cv2.LINE_AA)
    elif decision.get("line_x") is not None:
        width = out.shape[1]
        x = int(np.clip(decision["line_x"] / PITCH_LENGTH * width, 0, width-1))
        band = max(2, int(decision.get("uncertainty_band_m", .75) / PITCH_LENGTH * width))
        shade = out.copy()
        cv2.rectangle(shade, (max(0,x-band),0), (min(width-1,x+band),out.shape[0]-1), (20,150,225), -1)
        out = cv2.addWeighted(shade, .16, out, .84, 0)
        cv2.line(out, (x,0), (x,out.shape[0]-1), (0,0,0), 7, cv2.LINE_AA)
        cv2.line(out, (x,0), (x,out.shape[0]-1), (50,245,255), 3, cv2.LINE_AA)
        cv2.putText(out, "APPROXIMATE IMAGE-SPACE LINE", (max(8,x+8),40), cv2.FONT_HERSHEY_SIMPLEX,.62,(50,245,255),2,cv2.LINE_AA)
    if decision.get("status") in ("candidate", "onside", "close"):
        text = "POSSIBLE OFFSIDE CANDIDATE" if decision["status"] == "candidate" else ("TOO CLOSE TO CALL" if decision["status"] == "close" else "NO CANDIDATE ON THIS FRAME")
        cv2.rectangle(out, (12, 12), (min(out.shape[1]-12, 420), 49), (15, 25, 20), -1)
        cv2.putText(out, text, (22, 38), cv2.FONT_HERSHEY_SIMPLEX, .62,
                    (75, 85, 255) if decision["status"] == "candidate" else ((30,185,255) if decision["status"]=="close" else (90,240,140)), 2, cv2.LINE_AA)
    return out


def draw_pitch(detections: list[Detection], decision: dict, attack_direction: int = 1,
               history: Optional[list[dict]] = None) -> np.ndarray:
    """Tactical mini-map with projected foot points and the current line."""
    w, h, scale = 840, 544, 8
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (30, 93, 49)
    cv2.rectangle(img, (2, 2), (w - 3, h - 3), (220, 232, 216), 2)
    cv2.line(img, (w // 2, 2), (w // 2, h - 3), (220, 232, 216), 1)
    cv2.ellipse(img, (w // 2, h // 2), (int(9.15 * scale), int(9.15 * scale)), 0, 0, 360, (220, 232, 216), 1)
    # Map 105x68 m into canvas, preserving real pitch aspect ratio.
    def xy(point): return (int(point[0] * scale), int(point[1] * scale))
    if history:
        by_id: dict[int, list[tuple[int, int, int]]] = {}
        ball_points: list[tuple[int, int, int]] = []
        for row in history:
            px=row.get("map_x",row.get("pitch_x_m")); py=row.get("map_y",row.get("pitch_y_m"))
            if px in ("", None) or py in ("", None):
                continue
            point = (int(float(px)*scale), int(float(py)*scale), int(row["frame"]))
            if row.get("kind") == "ball":
                ball_points.append(point)
            elif row.get("track_id") not in ("", None):
                by_id.setdefault(int(row["track_id"]), []).append(point)
        for points in by_id.values():
            points.sort(key=lambda p:p[2])
            for p0,p1 in zip(points,points[1:]):
                cv2.line(img,(p0[0],p0[1]),(p1[0],p1[1]),(215,215,215),1,cv2.LINE_AA)
        ball_points.sort(key=lambda p:p[2])
        for p0,p1 in zip(ball_points,ball_points[1:]):
            cv2.line(img,(p0[0],p0[1]),(p1[0],p1[1]),(20,230,245),2,cv2.LINE_AA)
    if decision.get("line_x") is not None:
        x = int(decision["line_x"] * scale)
        cv2.line(img, (x, 2), (x, h - 3), (20, 240, 250), 3)
        band=int(decision.get("uncertainty_band_m",.75)*scale)
        cv2.line(img,(x-band,2),(x-band,h-3),(80,175,255),1)
        cv2.line(img,(x+band,2),(x+band,h-3),(80,175,255),1)
    for d in detections:
        if d.kind == "player" and d.pitch_xy:
            candidate = any(item.get("track_id") == d.track_id and item.get("ahead") for item in decision.get("candidates", []))
            close = any(item.get("track_id") == d.track_id and item.get("close") for item in decision.get("candidates", []))
            c = (60, 70, 255) if candidate else ((30,185,255) if close else ((90, 185, 255) if d.team == 0 else ((255, 130, 95) if d.team == 1 else (240, 240, 240))))
            cv2.circle(img, xy(d.pitch_xy), 8, c, -1, cv2.LINE_AA)
            if d.track_id is not None:
                cv2.putText(img, str(d.track_id), (xy(d.pitch_xy)[0]+7, xy(d.pitch_xy)[1]-6), cv2.FONT_HERSHEY_SIMPLEX, .43, (255,255,255), 1, cv2.LINE_AA)
        elif d.kind == "ball" and d.pitch_xy:
            cv2.circle(img, xy(d.pitch_xy), 6, (20, 245, 245), -1, cv2.LINE_AA)
    status = {"candidate": "POSSIBLE OFFSIDE", "close": "TOO CLOSE TO CALL", "onside": "NO CANDIDATE", "insufficient": "INSUFFICIENT DATA"}.get(decision.get("status"), "")
    cv2.putText(img, status, (12, h-14), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1, cv2.LINE_AA)
    if decision.get("coordinate_mode") == "image_normalized":
        cv2.putText(img, "IMAGE-SPACE APPROXIMATION - NOT METRES", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,245,180), 1, cv2.LINE_AA)
    if attack_direction == 1:
        cv2.arrowedLine(img, (w // 2 - 15, h - 15), (w // 2 + 38, h - 15), (245, 245, 245), 2, tipLength=.25)
    else:
        cv2.arrowedLine(img, (w // 2 + 15, h - 15), (w // 2 - 38, h - 15), (245, 245, 245), 2, tipLength=.25)
    return img

