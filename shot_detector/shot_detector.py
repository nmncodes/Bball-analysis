import math
import sys
sys.path.append('../')
from utils.bbox_utils import get_center_of_bbox


class ShotDetector:
    """
    Detects shot attempts (made vs missed) from ball-to-hoop trajectories
    and classifies each shot as 2PT or 3PT using 2D tactical court coordinates.
    """

    def __init__(
        self,
        court_width_px=300,
        court_height_px=161,
        actual_width_m=28.0,
        actual_height_m=15.0,
        court_type="fiba",
        cooldown_frames=45,
    ):
        self.court_width_px = court_width_px
        self.court_height_px = court_height_px
        self.actual_width_m = actual_width_m
        self.actual_height_m = actual_height_m
        self.cooldown_frames = cooldown_frames
        # Scaled onto the 28m x 15m tactical court representation
        self.three_point_distance_m = 7.05 if court_type.lower() == "nba" else 6.75
        self.corner_three_sideline_m = 1.15 if court_type.lower() == "nba" else 1.10

    def _fill_short_hoop_gaps(self, hoop_tracks, max_gap=10):
        """Carry forward hoop bounding boxes across brief occlusions/pans."""
        filled = [dict(frame_hoop) for frame_hoop in hoop_tracks]
        last_hoop = None
        last_frame = -1

        for i, entry in enumerate(filled):
            bbox = entry.get(1, {}).get("bbox")
            if bbox:
                last_hoop = bbox
                last_frame = i
            elif last_hoop is not None and (i - last_frame) <= max_gap:
                filled[i] = {1: {"bbox": list(last_hoop)}}
        return filled

    def _find_shooter(self, shot_frame, ball_acquisition):
        """Find the last player who possessed the ball before the shot reached the hoop."""
        search_start = max(0, shot_frame - 90)
        search_end = max(0, shot_frame - 4)
        for f in range(search_end, search_start - 1, -1):
            if ball_acquisition[f] != -1:
                return ball_acquisition[f], f
        return -1, -1

    def _get_player_tactical_pos(self, shooter_id, release_frame, tactical_player_positions):
        """Look up shooter's 2D tactical position around release_frame."""
        if not tactical_player_positions or shooter_id == -1:
            return None
        for offset in (0, -1, 1, -2, 2, -3, 3, -5, 5):
            idx = release_frame + offset
            if 0 <= idx < len(tactical_player_positions):
                pos = tactical_player_positions[idx].get(shooter_id)
                if pos is not None:
                    return pos
        return None

    def _classify_shot_points(self, shooter_id, release_frame, tactical_player_positions):
        """Determine whether the shot was taken from 2PT or 3PT range."""
        pos = self._get_player_tactical_pos(shooter_id, release_frame, tactical_player_positions)
        if pos is None:
            return 2, False  # Safe fallback when court homography unavailable

        xm = pos[0] * (self.actual_width_m / self.court_width_px)
        ym = pos[1] * (self.actual_height_m / self.court_height_px)

        if xm >= self.actual_width_m / 2.0:
            hoop_x, hoop_y = self.actual_width_m - 1.575, self.actual_height_m / 2.0
            in_corner_zone = xm >= (self.actual_width_m - 4.3)
        else:
            hoop_x, hoop_y = 1.575, self.actual_height_m / 2.0
            in_corner_zone = xm <= 4.3

        dist_m = math.hypot(xm - hoop_x, ym - hoop_y)
        is_corner_three = in_corner_zone and (
            ym <= self.corner_three_sideline_m
            or ym >= (self.actual_height_m - self.corner_three_sideline_m)
        )
        is_three = (dist_m >= self.three_point_distance_m) or is_corner_three
        return (3 if is_three else 2), is_three

    def _get_player_team(self, shooter_id, release_frame, player_assignment):
        if shooter_id == -1 or not player_assignment:
            return -1
        for offset in range(0, 15):
            for idx in (release_frame - offset, release_frame + offset):
                if 0 <= idx < len(player_assignment):
                    team = player_assignment[idx].get(shooter_id, -1)
                    if team != -1:
                        return team
        return -1

    def detect_shots(
        self,
        ball_tracks,
        hoop_tracks,
        ball_acquisition,
        player_assignment,
        tactical_player_positions=None,
    ):
        """
        Detect shot attempts and classify them into made/missed and 2PT/3PT.

        Returns:
            list of dict: Shot event records sorted by frame.
        """
        if not hoop_tracks or not ball_tracks:
            return []

        filled_hoops = self._fill_short_hoop_gaps(hoop_tracks)
        num_frames = len(ball_tracks)
        shots = []
        last_shot_frame = -self.cooldown_frames

        f = 1
        while f < num_frames - 2:
            if (f - last_shot_frame) < self.cooldown_frames:
                f += 1
                continue

            # Ignore frames where someone is actively holding the ball at the hoop (e.g. inbounder)
            if ball_acquisition[f] != -1:
                f += 1
                continue

            ball_bbox = ball_tracks[f].get(1, {}).get("bbox")
            hoop_bbox = filled_hoops[f].get(1, {}).get("bbox")
            if not ball_bbox or not hoop_bbox:
                f += 1
                continue

            bx, by = get_center_of_bbox(ball_bbox)
            hx1, hy1, hx2, hy2 = hoop_bbox
            hw = max(1.0, hx2 - hx1)
            hh = max(1.0, hy2 - hy1)

            # Check if ball enters the rim / upper hoop zone
            in_rim_x = (hx1 - 0.6 * hw) <= bx <= (hx2 + 0.6 * hw)
            in_rim_y = (hy1 - 0.7 * hh) <= by <= (hy1 + 0.65 * hh)

            if not (in_rim_x and in_rim_y):
                f += 1
                continue

            shooter_id, release_frame = self._find_shooter(f, ball_acquisition)
            if shooter_id == -1:
                f += 1
                continue

            # When tactical view is active, skip zoomed-in replay cuts with no visible court context
            if tactical_player_positions is not None:
                shooter_pos = self._get_player_tactical_pos(
                    shooter_id, release_frame, tactical_player_positions
                )
                has_entry_court = any(
                    tactical_player_positions[idx]
                    for idx in range(max(0, f - 5), min(num_frames, f + 6))
                )
                if shooter_pos is None and not has_entry_court:
                    f += 1
                    continue

            # Check follow-through frames to determine made vs missed
            made = False
            event_frame = f
            lookahead_end = min(num_frames, f + 18)
            for f2 in range(f + 1, lookahead_end):
                b2_bbox = ball_tracks[f2].get(1, {}).get("bbox")
                h2_bbox = filled_hoops[f2].get(1, {}).get("bbox") or hoop_bbox
                if not b2_bbox:
                    continue
                b2x, b2y = get_center_of_bbox(b2_bbox)
                h2x1, h2y1, h2x2, h2y2 = h2_bbox
                h2w = max(1.0, h2x2 - h2x1)
                h2h = max(1.0, h2y2 - h2y1)

                aligned_x = (h2x1 - 0.45 * h2w) <= b2x <= (h2x2 + 0.45 * h2w)
                below_net = b2y > (h2y2 + 0.1 * h2h)
                moved_down = (b2y - by) > (0.6 * h2h)

                if aligned_x and below_net and moved_down:
                    # Rim bounce-back guard: if ball rises back above rim 2-10 frames later, it was a miss
                    bounced_back = False
                    bounce_end = min(num_frames, f2 + 11)
                    for f3 in range(f2 + 2, bounce_end):
                        b3_bbox = ball_tracks[f3].get(1, {}).get("bbox")
                        h3_bbox = filled_hoops[f3].get(1, {}).get("bbox") or h2_bbox
                        if not b3_bbox:
                            continue
                        _, b3y = get_center_of_bbox(b3_bbox)
                        _, h3y1, _, h3y2 = h3_bbox
                        h3h = max(1.0, h3y2 - h3y1)
                        if b3y <= (h3y1 + 0.35 * h3h):
                            bounced_back = True
                            break

                    if not bounced_back:
                        made = True
                        event_frame = f2
                    break

            # Require either made basket or clear close-to-rim bounce to count as a missed shot
            if not made:
                close_rim_x = (hx1 - 0.4 * hw) <= bx <= (hx2 + 0.4 * hw)
                close_rim_y = (hy1 - 0.4 * hh) <= by <= (hy2 + 0.2 * hh)
                if not (close_rim_x and close_rim_y):
                    f += 1
                    continue

            points, is_three = self._classify_shot_points(
                shooter_id, release_frame, tactical_player_positions
            )
            team = self._get_player_team(shooter_id, release_frame, player_assignment)

            shots.append({
                "frame": event_frame,
                "entry_frame": f,
                "release_frame": release_frame,
                "shooter_id": shooter_id,
                "team": team,
                "points": points,
                "is_three": is_three,
                "made": made,
                "hoop_bbox": hoop_bbox,
            })
            last_shot_frame = event_frame
            f = event_frame + self.cooldown_frames

        return shots
