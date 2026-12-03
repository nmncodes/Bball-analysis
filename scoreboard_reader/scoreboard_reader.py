import re
import cv2
import sys

sys.path.append('../')
from utils import read_stub, save_stub

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:
    RapidOCR = None


class ScoreboardReader:
    """
    Reads TV broadcast scorebugs using RapidOCR on cropped Scoreboard/Overlay regions
    and cross-verifies shot attempts against +2 / +3 score jumps.
    """

    def __init__(self, sample_stride=10):
        self.sample_stride = sample_stride
        self.ocr = None

    def _load_ocr(self):
        if self.ocr is None:
            if RapidOCR is None:
                raise ImportError(
                    "rapidocr-onnxruntime is required for scoreboard OCR. "
                    "Install with: pip install rapidocr-onnxruntime"
                )
            self.ocr = RapidOCR()

    def _parse_scores(self, ocr_lines):
        """
        Parse (left_score, right_score) from RapidOCR detections sorted left-to-right.
        Stops before period/clock/record tokens so shot clock or game clock digits
        are never mistaken for team scores.
        """
        if not ocr_lines:
            return None

        # Each line is [box_points, text, conf]; sort by left x coordinate
        sorted_lines = sorted(ocr_lines, key=lambda item: min(pt[0] for pt in item[0]))
        scores = []
        stop_pattern = re.compile(r"^(1st|2nd|3rd|4th|ist|qtr|ot|final|bonus)$", re.IGNORECASE)

        for _, raw_text, _ in sorted_lines:
            text = raw_text.strip()
            if not text:
                continue
            # Stop if we hit a clock/quarter/record token after already finding scores
            if ":" in text or "-" in text or stop_pattern.match(text):
                if len(scores) >= 2:
                    break
                continue
            if re.search(r"(st|nd|rd|th|qtr)$", text, re.IGNORECASE) and any(c.isdigit() for c in text):
                if len(scores) >= 2:
                    break
                continue

            # Extract standalone 1-3 digit integers
            for token in re.findall(r"\b\d{1,3}\b", text):
                val = int(token)
                if 0 <= val <= 200:
                    scores.append(val)
                    if len(scores) == 2:
                        return (scores[0], scores[1])

        return None

    def read_scores_across_frames(
        self, video_frames, scoreboard_tracks, read_from_stub=False, stub_path=None
    ):
        """
        Sample frames with detected scoreboard boxes and return {frame_num: (s1, s2)}.
        """
        cached = read_stub(read_from_stub, stub_path)
        if isinstance(cached, dict) and cached.get("num_frames") == len(video_frames):
            return cached["scores"]

        if not scoreboard_tracks:
            return {}

        self._load_ocr()
        sampled = {}
        for f in range(0, len(video_frames), self.sample_stride):
            sb_box = scoreboard_tracks[f].get(1, {}).get("bbox")
            if not sb_box:
                continue
            img = video_frames[f]
            fh, fw = img.shape[:2]
            x1 = max(0, int(sb_box[0]) - 4)
            y1 = max(0, int(sb_box[1]) - 4)
            x2 = min(fw, int(sb_box[2]) + 4)
            y2 = min(fh, int(sb_box[3]) + 4)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 20:
                continue
            crop_up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            res, _ = self.ocr(crop_up)
            parsed = self._parse_scores(res)
            if parsed is not None:
                sampled[f] = parsed

        save_stub(stub_path, {"num_frames": len(video_frames), "scores": sampled})
        return sampled

    def detect_score_jumps(self, frame_scores):
        """
        Find confirmed +2 / +3 score increases where only one side increments cleanly.

        Returns:
            list of dict: {frame, side ('left'|'right'), delta (2|3), before, after}
        """
        if len(frame_scores) < 4:
            return []

        ordered = sorted(frame_scores.items(), key=lambda x: x[0])
        # Build stable runs (score must appear at least twice so single-frame OCR glitches are ignored)
        stable = []
        i = 0
        while i < len(ordered):
            f_start, sc = ordered[i]
            count = 1
            j = i + 1
            while j < len(ordered) and ordered[j][1] == sc:
                count += 1
                j += 1
            if count >= 2:
                stable.append((f_start, ordered[j - 1][0], sc))
            i = j

        jumps = []
        for idx in range(1, len(stable)):
            _, prev_end, (p1, p2) = stable[idx - 1]
            curr_start, _, (c1, c2) = stable[idx]
            d1, d2 = c1 - p1, c2 - p2
            if d1 in (2, 3) and d2 == 0:
                jumps.append({
                    "frame": curr_start,
                    "prev_frame": prev_end,
                    "side": "left",
                    "delta": d1,
                    "before": (p1, p2),
                    "after": (c1, c2),
                })
            elif d2 in (2, 3) and d1 == 0:
                jumps.append({
                    "frame": curr_start,
                    "prev_frame": prev_end,
                    "side": "right",
                    "delta": d2,
                    "before": (p1, p2),
                    "after": (c1, c2),
                })
        return jumps

    def reconcile_shots_with_scoreboard(
        self, shots, frame_scores, ball_acquisition=None, player_assignment=None
    ):
        """
        Cross-verify ShotDetector output against confirmed scoreboard +2/+3 score jumps.
        """
        jumps = self.detect_score_jumps(frame_scores)
        updated = [dict(s) for s in shots]
        matched_jumps = set()

        # 1. Confirm or promote shots that match a +2 / +3 scoreboard jump within ~5 seconds
        for shot in updated:
            for j_idx, jump in enumerate(jumps):
                if j_idx in matched_jumps:
                    continue
                if (shot["frame"] - 15) <= jump["frame"] <= (shot["frame"] + 150):
                    shot["made"] = True
                    shot["points"] = jump["delta"]
                    shot["is_three"] = (jump["delta"] == 3)
                    shot["verified_by"] = "scoreboard"
                    matched_jumps.add(j_idx)
                    break

            # If scoreboard stayed steady for >= 90 frames after shot without changing, downgrade false MADE
            if shot.get("verified_by") != "scoreboard" and shot["made"] and frame_scores:
                post_scores = [
                    sc for f_num, sc in sorted(frame_scores.items())
                    if shot["frame"] <= f_num <= (shot["frame"] + 120)
                ]
                pre_scores = [
                    sc for f_num, sc in sorted(frame_scores.items())
                    if (shot["frame"] - 60) <= f_num <= shot["frame"]
                ]
                last_post_frame = max(
                    (f_num for f_num in frame_scores if f_num >= shot["frame"]),
                    default=-1,
                )
                if (
                    pre_scores
                    and len(post_scores) >= 5
                    and (last_post_frame - shot["frame"]) >= 90
                    and pre_scores[-1] == post_scores[-1]
                    and len(set(post_scores)) == 1
                ):
                    shot["made"] = False
                    shot["verified_by"] = "scoreboard_no_change"

        # 2. Emit scoreboard-only shots if a +2/+3 score jump had no visual shot match
        for j_idx, jump in enumerate(jumps):
            if j_idx in matched_jumps:
                continue
            shooter_id, release_frame, team = -1, max(0, jump["frame"] - 45), -1
            if ball_acquisition:
                search_start = max(0, jump["frame"] - 150)
                search_end = max(0, jump["frame"] - 10)
                for f in range(search_end, search_start - 1, -1):
                    if ball_acquisition[f] != -1:
                        shooter_id = ball_acquisition[f]
                        release_frame = f
                        if player_assignment and f < len(player_assignment):
                            team = player_assignment[f].get(shooter_id, -1)
                        break
            updated.append({
                "frame": max(0, jump["frame"] - 30),
                "entry_frame": max(0, jump["frame"] - 30),
                "release_frame": release_frame,
                "shooter_id": shooter_id,
                "team": team,
                "points": jump["delta"],
                "is_three": (jump["delta"] == 3),
                "made": True,
                "hoop_bbox": None,
                "verified_by": "scoreboard",
            })

        updated.sort(key=lambda s: s["frame"])
        return updated
