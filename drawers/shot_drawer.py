import cv2


class ShotDrawer:
    """Draws cumulative 2PT/3PT shooting statistics and live shot banners onto frames."""

    def __init__(self, banner_duration=45):
        self.banner_duration = banner_duration

    def _stats_up_to_frame(self, shots, frame_num):
        stats = {
            1: {"2pt_made": 0, "2pt_att": 0, "3pt_made": 0, "3pt_att": 0, "pts": 0},
            2: {"2pt_made": 0, "2pt_att": 0, "3pt_made": 0, "3pt_att": 0, "pts": 0},
        }
        active_banner = None
        for shot in shots:
            if shot["frame"] > frame_num:
                break
            team = shot["team"]
            if team in stats:
                key_prefix = "3pt" if shot["is_three"] else "2pt"
                stats[team][f"{key_prefix}_att"] += 1
                if shot["made"]:
                    stats[team][f"{key_prefix}_made"] += 1
                    stats[team]["pts"] += shot["points"]

            if (frame_num - shot["frame"]) <= self.banner_duration:
                active_banner = shot

        return stats, active_banner

    def draw(self, video_frames, shots):
        """Overlay team shot stats and recent shot callouts on each frame."""
        output_frames = []
        for frame_num, frame in enumerate(video_frames):
            out = frame.copy()
            stats, active_banner = self._stats_up_to_frame(shots, frame_num)
            h, w = out.shape[:2]

            # Semi-transparent box at top-right for 2PT/3PT/PTS
            overlay = out.copy()
            x1, y1 = int(w * 0.62), int(h * 0.03)
            x2, y2 = int(w * 0.99), int(h * 0.17)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), -1)
            cv2.addWeighted(overlay, 0.8, out, 0.2, 0, out)

            t1 = stats[1]
            t2 = stats[2]
            cv2.putText(
                out,
                f"T1: {t1['pts']}pts | 3PT {t1['3pt_made']}/{t1['3pt_att']} | 2PT {t1['2pt_made']}/{t1['2pt_att']}",
                (x1 + 10, y1 + int((y2 - y1) * 0.40)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2,
            )
            cv2.putText(
                out,
                f"T2: {t2['pts']}pts | 3PT {t2['3pt_made']}/{t2['3pt_att']} | 2PT {t2['2pt_made']}/{t2['2pt_att']}",
                (x1 + 10, y1 + int((y2 - y1) * 0.82)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2,
            )

            if active_banner is not None:
                shot_type = "3PT" if active_banner["is_three"] else "2PT"
                outcome = "MADE!" if active_banner["made"] else "MISS"
                team_lbl = f"T{active_banner['team']}" if active_banner["team"] in (1, 2) else "SHOT"
                banner_text = f"{team_lbl} {shot_type} {outcome}"
                bg_color = (0, 180, 0) if active_banner["made"] else (0, 120, 255)
                bx1, by1 = int(w * 0.36), int(h * 0.04)
                bx2, by2 = int(w * 0.60), int(h * 0.11)
                cv2.rectangle(out, (bx1, by1), (bx2, by2), bg_color, -1)
                cv2.putText(
                    out,
                    banner_text,
                    (bx1 + 14, by1 + int((by2 - by1) * 0.72)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                )

            output_frames.append(out)

        return output_frames
