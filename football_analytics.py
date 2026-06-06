"""
=============================================================================
  Football Match Analytics — Computer Vision Pipeline
=============================================================================
  Dependencies: ultralytics, opencv-python, numpy, scikit-learn, pandas
  Usage:        python football_analytics.py
=============================================================================
"""

# ---------------------------------------------------------------------------
# 0.  Imports
# ---------------------------------------------------------------------------
import cv2
import csv
import time
import math
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from sklearn.cluster import KMeans
from ultralytics import YOLO

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1.  Configuration
# ---------------------------------------------------------------------------
INPUT_VIDEO  = "test_video.mp4"       # Path to the input video
OUTPUT_VIDEO = "output_video.mp4"     # Path for the annotated output video
OUTPUT_CSV   = "analytics_report.csv" # Path for the statistics CSV export

YOLO_MODEL   = "yolov8n.pt"           # Model weights — swap for a football-specific model if available

# Class IDs in the default YOLOv8 COCO model
CLASS_PERSON = 0
CLASS_BALL   = 32   # sports ball

POSSESSION_DIST_PX = 30   # Euclidean distance threshold (pixels) for possession

TEAM_COLORS = {
    0:  (0,   200, 255),   # Team-A — amber/yellow
    1:  (255,  50,  50),   # Team-B — red
   -1:  (160, 160, 160),   # Unknown — grey
}
TEAM_LABELS = {0: "Team-A", 1: "Team-B", -1: "Unknown"}
BALL_COLOR  = (0, 255, 0)   # Green circle for the ball


# ---------------------------------------------------------------------------
# 2.  Utility Functions
# ---------------------------------------------------------------------------

def euclidean(p1: tuple, p2: tuple) -> float:
    """Return the Euclidean distance between two (x, y) points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def get_bbox_foot(bbox) -> tuple:
    """
    Return the bottom-center point of a bounding box.
    Used as a proxy for the player's foot position.
    """
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, y2)


def get_bbox_center(bbox) -> tuple:
    """Return the center point of a bounding box."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def get_shirt_color(frame: np.ndarray, bbox) -> np.ndarray | None:
    """
    Extract the dominant shirt color from the chest region of a player crop.

    Strategy:
      - Crop the upper-middle portion of the bounding box (torso area).
      - Run K-Means (k=2) on the pixel colours.
      - Return the centre of the most populated cluster (dominant colour in RGB float64).
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h = y2 - y1

    # Torso region: vertically 25-60%, horizontally middle half
    top    = y1 + int(h * 0.25)
    bottom = y1 + int(h * 0.60)
    left   = x1 + (x2 - x1) // 4
    right  = x2 - (x2 - x1) // 4

    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return None

    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pixels   = crop_rgb.reshape(-1, 3).astype(np.float64)   # float64 required by sklearn
    if len(pixels) < 4:
        return None

    km = KMeans(n_clusters=2, n_init=3, max_iter=30, random_state=0)
    km.fit(pixels)
    counts       = np.bincount(km.labels_)
    dominant_idx = np.argmax(counts)
    return km.cluster_centers_[dominant_idx]   # shape (3,), float64


def draw_text_with_bg(
    img, text: str, pos: tuple,
    font=cv2.FONT_HERSHEY_SIMPLEX,
    scale: float = 0.55,
    thickness: int = 1,
    fg: tuple = (255, 255, 255),
    bg: tuple = (0, 0, 0),
):
    """Render text with a filled background rectangle for readability."""
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = pos
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + 4), bg, -1)
    cv2.putText(img, text, (x, y), font, scale, fg, thickness, cv2.LINE_AA)


def draw_overlay(
    frame: np.ndarray,
    possession_pct: dict,
    current_holder_id: int | None,
    player_teams: dict,
    fps: float,
    frame_idx: int,
):
    """
    Draw a semi-transparent live stats panel in the top-left corner showing:
      - Team-A and Team-B possession percentages
      - Current ball holder (player ID)
      - Elapsed video time
    """
    panel_w, panel_h = 300, 110
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 20, 20), -1)
    frame[:] = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    pct_a = possession_pct.get(0, 0.0)
    pct_b = possession_pct.get(1, 0.0)

    draw_text_with_bg(frame, f"Team-A Possession: {pct_a:.1f}%",
                      (18, 32), fg=TEAM_COLORS[0], bg=(20, 20, 20))
    draw_text_with_bg(frame, f"Team-B Possession: {pct_b:.1f}%",
                      (18, 58), fg=TEAM_COLORS[1], bg=(20, 20, 20))

    holder_text  = f"Ball: Player #{current_holder_id}" if current_holder_id else "Ball: Free"
    holder_color = TEAM_COLORS.get(player_teams.get(current_holder_id, -1), (200, 200, 200))
    draw_text_with_bg(frame, holder_text, (18, 84), fg=holder_color, bg=(20, 20, 20))

    draw_text_with_bg(frame, f"Time: {frame_idx / fps:.1f}s", (18, 108), scale=0.45)


# ---------------------------------------------------------------------------
# 3.  Team Classifier
# ---------------------------------------------------------------------------
class TeamClassifier:
    """
    Classifies each tracked player into one of two teams based on shirt colour.

    Workflow:
      1. During the warmup phase (first `warmup_frames` frames), shirt colour
         samples are collected for every detected player.
      2. Once warmup is complete, K-Means (k=2) is trained on the samples to
         define two colour clusters — one per team.
      3. Every subsequent player detection is assigned to the nearest cluster.
         Known track IDs are cached to avoid redundant inference.
    """

    def __init__(self, warmup_frames: int = 90):
        self.warmup_frames  = warmup_frames
        self.color_samples: list[np.ndarray] = []   # RGB float64 samples
        self.sample_ids:    list[int]         = []   # Corresponding track IDs
        self.kmeans:        KMeans | None     = None
        self.id_to_team:    dict[int, int]    = {}   # track_id → team label (0 or 1)
        self._fitted = False

    # ------------------------------------------------------------------
    def update(self, frame: np.ndarray, track_id: int, bbox):
        """Collect a shirt colour sample during the warmup phase."""
        if self._fitted:
            return
        color = get_shirt_color(frame, bbox)
        if color is not None:
            self.color_samples.append(color)
            self.sample_ids.append(track_id)

    # ------------------------------------------------------------------
    def fit_if_ready(self, current_frame: int):
        """
        Train K-Means once warmup is complete and enough samples are available.
        Assigns each tracked player to their majority-vote cluster.
        """
        if self._fitted or current_frame < self.warmup_frames:
            return
        if len(self.color_samples) < 10:
            return

        samples = np.array(self.color_samples, dtype=np.float64)
        km = KMeans(n_clusters=2, n_init=10, max_iter=100, random_state=42)
        km.fit(samples)
        self.kmeans  = km
        self._fitted = True

        # Assign each track_id to the team label it received most often
        id_votes: dict[int, list[int]] = defaultdict(list)
        for sid, label in zip(self.sample_ids, km.labels_):
            id_votes[sid].append(label)
        for tid, votes in id_votes.items():
            self.id_to_team[tid] = int(np.bincount(votes).argmax())

    # ------------------------------------------------------------------
    def predict(self, frame: np.ndarray, track_id: int, bbox) -> int:
        """
        Return the team label (0 or 1) for a given player.
        Returns -1 if the classifier is not yet trained.
        """
        if not self._fitted or self.kmeans is None:
            return -1

        # Return cached result if this player was seen during warmup
        if track_id in self.id_to_team:
            return self.id_to_team[track_id]

        # New player: extract shirt colour and classify
        color = get_shirt_color(frame, bbox)
        if color is None:
            return -1

        color64 = np.array(color, dtype=np.float64).reshape(1, -1)
        label   = int(self.kmeans.predict(color64)[0])
        self.id_to_team[track_id] = label
        return label


# ---------------------------------------------------------------------------
# 4.  Stats Manager
# ---------------------------------------------------------------------------
class StatsManager:
    """
    Tracks per-player and per-team possession statistics across all frames.

    Tracked metrics:
      - touches      : number of times a player gains possession (transition count)
      - hold_frames  : total frames a player was in possession
      - team_frames  : total possession frames per team
    """

    def __init__(self):
        self.touches:     dict[int, int] = defaultdict(int)   # player_id → touch count
        self.hold_frames: dict[int, int] = defaultdict(int)   # player_id → frame count
        self.team_frames: dict[int, int] = defaultdict(int)   # team_id   → frame count
        self.prev_holder: int | None     = None
        self.total_possession_frames: int = 0

    # ------------------------------------------------------------------
    def update(self, holder_id: int | None, team_id: int | None):
        """
        Update statistics for the current frame.

        Parameters
        ----------
        holder_id : int or None
            Track ID of the player currently in possession, or None if ball is free.
        team_id : int or None
            Team label of the holder, or None if ball is free.
        """
        if holder_id is None:
            self.prev_holder = None
            return

        # A touch is counted only when possession changes to a different player
        if holder_id != self.prev_holder:
            self.touches[holder_id] += 1
        self.prev_holder = holder_id

        self.hold_frames[holder_id]  += 1
        self.total_possession_frames += 1
        if team_id is not None and team_id >= 0:
            self.team_frames[team_id] += 1

    # ------------------------------------------------------------------
    def get_possession_pct(self) -> dict[int, float]:
        """Return possession percentage for each team (0–100)."""
        total = max(sum(self.team_frames.values()), 1)
        return {t: (f / total) * 100 for t, f in self.team_frames.items()}

    # ------------------------------------------------------------------
    def get_most_touches(self) -> tuple[int | None, int]:
        """Return (player_id, touch_count) for the player with the most touches."""
        if not self.touches:
            return None, 0
        pid = max(self.touches, key=self.touches.get)
        return pid, self.touches[pid]

    # ------------------------------------------------------------------
    def get_longest_holder(self, fps: float) -> tuple[int | None, float]:
        """Return (player_id, seconds) for the player with the longest ball retention."""
        if not self.hold_frames:
            return None, 0.0
        pid     = max(self.hold_frames, key=self.hold_frames.get)
        seconds = self.hold_frames[pid] / max(fps, 1)
        return pid, seconds

    # ------------------------------------------------------------------
    def build_report(self, fps: float, player_teams: dict[int, int]) -> dict:
        """Build and return a complete analytics report as a dictionary."""
        pct          = self.get_possession_pct()
        mt_id, mt_n  = self.get_most_touches()
        lh_id, lh_s  = self.get_longest_holder(fps)

        report = {
            "team_a_possession_pct":  round(pct.get(0, 0.0), 2),
            "team_b_possession_pct":  round(pct.get(1, 0.0), 2),
            "most_touches_player_id": mt_id,
            "most_touches_count":     mt_n,
            "most_touches_team":      TEAM_LABELS.get(player_teams.get(mt_id, -1), "Unknown"),
            "longest_hold_player_id": lh_id,
            "longest_hold_seconds":   round(lh_s, 2),
            "longest_hold_team":      TEAM_LABELS.get(player_teams.get(lh_id, -1), "Unknown"),
        }

        # Per-player breakdown
        all_players = set(self.touches) | set(self.hold_frames)
        player_rows = []
        for pid in sorted(all_players):
            player_rows.append({
                "player_id":   pid,
                "team":        TEAM_LABELS.get(player_teams.get(pid, -1), "Unknown"),
                "touches":     self.touches.get(pid, 0),
                "hold_frames": self.hold_frames.get(pid, 0),
                "hold_seconds": round(self.hold_frames.get(pid, 0) / max(fps, 1), 2),
            })
        report["player_stats"] = player_rows
        return report


# ---------------------------------------------------------------------------
# 5.  Main Processing Loop
# ---------------------------------------------------------------------------

def process_video(input_path: str, output_path: str):
    """
    Read the input video, run YOLO + ByteTrack detection/tracking on every frame,
    apply possession logic, annotate the frame, and write the output video.

    Returns
    -------
    stats_mgr    : StatsManager   — populated analytics object
    player_teams : dict           — track_id → team label mapping
    fps          : float          — video frame rate
    """

    # ── 5.1  Open the input video ──────────────────────────────────────────
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video not found: {input_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\n📹  Input : {input_path}")
    print(f"    Resolution: {width}x{height}  |  FPS: {fps:.1f}  |  Frames: {total}\n")

    # ── 5.2  Initialise VideoWriter ────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # ── 5.3  Load YOLO model ───────────────────────────────────────────────
    print("🔄  Loading YOLO model ...")
    model = YOLO(YOLO_MODEL)
    print("✅  Model ready.\n")

    # ── 5.4  Initialise pipeline components ───────────────────────────────
    team_clf     = TeamClassifier(warmup_frames=90)
    stats_mgr    = StatsManager()
    player_teams: dict[int, int] = {}   # track_id → team label

    frame_idx  = 0
    start_time = time.time()

    # ── 5.5  Frame loop ────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # ── 5.5.1  Detection + Tracking (ByteTrack) ───────────────────────
        results = model.track(
            frame,
            persist=True,              # Maintain IDs across frames
            tracker="bytetrack.yaml",
            classes=[CLASS_PERSON, CLASS_BALL],
            conf=0.35,
            iou=0.4,
            verbose=False,
        )

        result = results[0]

        # ── 5.5.2  Separate detections into players and ball ───────────────
        players: list[dict]   = []   # Each entry: {id, bbox, conf}
        ball_center: tuple | None = None

        if result.boxes is not None:
            boxes = result.boxes
            ids   = boxes.id   # None if tracking hasn't started yet

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i])
                conf   = float(boxes.conf[i])
                xyxy   = boxes.xyxy[i].cpu().numpy().astype(int)
                tid    = int(ids[i]) if ids is not None else -1

                if cls_id == CLASS_BALL:
                    # Draw ball marker
                    ball_center = get_bbox_center(xyxy)
                    cx, cy = ball_center
                    cv2.circle(frame, (cx, cy), 8,  BALL_COLOR, -1)
                    cv2.circle(frame, (cx, cy), 10, (255, 255, 255), 2)
                    draw_text_with_bg(frame, "Ball", (cx + 12, cy), scale=0.4)

                elif cls_id == CLASS_PERSON and tid >= 0:
                    players.append({"id": tid, "bbox": xyxy, "conf": conf})
                    # Collect shirt colour sample during warmup
                    team_clf.update(frame, tid, xyxy)

        # ── 5.5.3  Train team classifier once warmup is complete ───────────
        team_clf.fit_if_ready(frame_idx)

        # ── 5.5.4  Draw player bounding boxes with team labels ─────────────
        for p in players:
            tid   = p["id"]
            bbox  = p["bbox"]
            team  = team_clf.predict(frame, tid, bbox)
            player_teams[tid] = team

            color = TEAM_COLORS.get(team, TEAM_COLORS[-1])
            label = TEAM_LABELS.get(team, "?")
            x1, y1, x2, y2 = bbox

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            draw_text_with_bg(
                frame,
                f"#{tid} {label}",
                (x1, y1 - 6),
                fg=color, bg=(15, 15, 15), scale=0.48,
            )

        # ── 5.5.5  Possession Logic ────────────────────────────────────────
        # Find the player whose foot is closest to the ball (within threshold)
        current_holder_id:   int | None = None
        current_holder_team: int | None = None
        min_dist = float("inf")

        if ball_center is not None:
            for p in players:
                foot = get_bbox_foot(p["bbox"])
                dist = euclidean(ball_center, foot)
                if dist < POSSESSION_DIST_PX and dist < min_dist:
                    min_dist          = dist
                    current_holder_id = p["id"]

        if current_holder_id is not None:
            current_holder_team = player_teams.get(current_holder_id, -1)
            # Highlight the ball holder with an extra dot below their feet
            x1, y1, x2, y2 = next(
                p["bbox"] for p in players if p["id"] == current_holder_id
            )
            cx = (x1 + x2) // 2
            cv2.circle(frame, (cx, y2 + 10), 7,
                       TEAM_COLORS.get(current_holder_team, (200, 200, 200)), -1)

        # ── 5.5.6  Update statistics ───────────────────────────────────────
        stats_mgr.update(current_holder_id, current_holder_team)

        # ── 5.5.7  Draw live stats overlay ────────────────────────────────
        poss_pct = stats_mgr.get_possession_pct()
        draw_overlay(frame, poss_pct, current_holder_id,
                     player_teams, fps, frame_idx)

        # ── 5.5.8  Write annotated frame to output video ──────────────────
        writer.write(frame)

        # Progress log every 100 frames
        if frame_idx % 100 == 0:
            elapsed  = time.time() - start_time
            pct_done = (frame_idx / max(total, 1)) * 100
            print(f"   Frame {frame_idx}/{total}  ({pct_done:.1f}%)  |  {elapsed:.1f}s elapsed")

    # ── 5.6  Release resources ─────────────────────────────────────────────
    cap.release()
    writer.release()
    print(f"\n✅  Output video saved: {output_path}")

    return stats_mgr, player_teams, fps


# ---------------------------------------------------------------------------
# 6.  Final Report
# ---------------------------------------------------------------------------

def print_and_export_report(
    stats_mgr:    StatsManager,
    player_teams: dict[int, int],
    fps:          float,
    csv_path:     str,
):
    """Print a formatted summary to the terminal and export full stats to CSV."""

    report = stats_mgr.build_report(fps, player_teams)

    # ── 6.1  Terminal output ───────────────────────────────────────────────
    sep = "=" * 55
    print(f"\n{sep}")
    print("    📊  Final Analytics Report")
    print(sep)
    print(f"  🔵  Team-A Possession : {report['team_a_possession_pct']:.1f}%")
    print(f"  🔴  Team-B Possession : {report['team_b_possession_pct']:.1f}%")
    print(sep)
    print(f"  👟  Most Touches      : Player #{report['most_touches_player_id']} "
          f"({report['most_touches_team']}) — {report['most_touches_count']} touches")
    print(f"  ⏱️   Longest Holder    : Player #{report['longest_hold_player_id']} "
          f"({report['longest_hold_team']}) — {report['longest_hold_seconds']:.2f}s")
    print(sep)
    print("\n  📋  Per-Player Stats:")
    print(f"  {'ID':>4}  {'Team':<10}  {'Touches':>7}  {'Hold(s)':>8}  {'Frames':>8}")
    print("  " + "-" * 45)
    for row in report["player_stats"]:
        print(
            f"  {row['player_id']:>4}  {row['team']:<10}  "
            f"{row['touches']:>7}  {row['hold_seconds']:>8.2f}  {row['hold_frames']:>8}"
        )
    print(sep + "\n")

    # ── 6.2  CSV export ────────────────────────────────────────────────────
    summary_rows = [
        {"metric": "Team-A Possession %",    "value": report["team_a_possession_pct"]},
        {"metric": "Team-B Possession %",    "value": report["team_b_possession_pct"]},
        {"metric": "Most Touches Player ID", "value": report["most_touches_player_id"]},
        {"metric": "Most Touches Count",     "value": report["most_touches_count"]},
        {"metric": "Most Touches Team",      "value": report["most_touches_team"]},
        {"metric": "Longest Hold Player ID", "value": report["longest_hold_player_id"]},
        {"metric": "Longest Hold (s)",       "value": report["longest_hold_seconds"]},
        {"metric": "Longest Hold Team",      "value": report["longest_hold_team"]},
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.writer(f)

        # Summary section
        writer_csv.writerow(["=== Summary ==="])
        writer_csv.writerow(["Metric", "Value"])
        for row in summary_rows:
            writer_csv.writerow([row["metric"], row["value"]])

        # Per-player section
        writer_csv.writerow([])
        writer_csv.writerow(["=== Per-Player Stats ==="])
        writer_csv.writerow(["Player ID", "Team", "Touches", "Hold Frames", "Hold (s)"])
        for row in report["player_stats"]:
            writer_csv.writerow([
                row["player_id"], row["team"],
                row["touches"], row["hold_frames"], row["hold_seconds"],
            ])

    print(f"💾  Report exported to: {csv_path}\n")


# ---------------------------------------------------------------------------
# 7.  Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # Verify that the input video exists before starting
    if not Path(INPUT_VIDEO).exists():
        print(f"\n⚠️  File not found: '{INPUT_VIDEO}'")
        print("    Place the video in the same directory and re-run.\n")
        raise SystemExit(1)

    print("\n🚀  Starting analysis ...")
    t0 = time.time()

    stats_mgr, player_teams, fps = process_video(INPUT_VIDEO, OUTPUT_VIDEO)

    print(f"\n⏱️   Total processing time: {time.time() - t0:.1f}s")

    print_and_export_report(stats_mgr, player_teams, fps, OUTPUT_CSV)

    print("🎉  Done!\n")
