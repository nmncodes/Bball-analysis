import sys
sys.path.append('../')
from utils.bbox_utils import get_center_of_bbox, measure_distance


class PassAndInterceptionDetector:
    """
    Detects passes between teammates and interceptions by opposing teams,
    filtering out dead-ball gaps, post-shot rebounds/inbounds, and ByteTrack ID swaps.
    """

    def __init__(self, max_pass_gap=45, id_swap_distance=70):
        self.max_pass_gap = max_pass_gap
        self.id_swap_distance = id_swap_distance

    def _find_transitions(self, ball_acquisition, player_assignment, player_tracks=None, shots=None):
        """
        Identify valid possession changes along with the previous and current teams.

        Returns:
            list of tuple: (frame, prev_team, current_team) for valid transitions.
        """
        shot_frames = set()
        if shots:
            for shot in shots:
                shot_frames.add(shot["frame"])

        transitions = []
        prev_holder = -1
        previous_frame = -1

        for frame in range(1, len(ball_acquisition)):
            if ball_acquisition[frame - 1] != -1:
                prev_holder = ball_acquisition[frame - 1]
                previous_frame = frame - 1

            current_holder = ball_acquisition[frame]

            if prev_holder == -1 or current_holder == -1 or prev_holder == current_holder:
                continue

            frame_gap = frame - previous_frame
            if frame_gap > self.max_pass_gap:
                continue

            # Ignore possession changes across a shot attempt (rebounds / inbounds).
            if any(previous_frame < sf <= frame for sf in shot_frames):
                continue

            prev_team = player_assignment[previous_frame].get(prev_holder, -1)
            current_team = player_assignment[frame].get(current_holder, -1)
            if prev_team == -1 or current_team == -1:
                continue

            # Ignore same-team ByteTrack ID swaps on the same player.
            if (
                prev_team == current_team
                and player_tracks is not None
                and frame_gap <= 3
                and prev_holder not in player_tracks[frame]
            ):
                prev_bbox = player_tracks[previous_frame].get(prev_holder, {}).get("bbox")
                curr_bbox = player_tracks[frame].get(current_holder, {}).get("bbox")
                if prev_bbox and curr_bbox:
                    dist = measure_distance(get_center_of_bbox(prev_bbox), get_center_of_bbox(curr_bbox))
                    if dist < self.id_swap_distance:
                        continue

            transitions.append((frame, prev_team, current_team))

        return transitions

    def detect_passes(self, ball_acquisition, player_assignment, player_tracks=None, shots=None):
        """
        Detects successful passes between players of the same team.

        Returns:
            list: (-1: no pass, 1: Team 1 pass, 2: Team 2 pass).
        """
        passes = [-1] * len(ball_acquisition)
        for frame, prev_team, current_team in self._find_transitions(
            ball_acquisition, player_assignment, player_tracks, shots
        ):
            if prev_team == current_team:
                passes[frame] = prev_team
        return passes

    def detect_interceptions(self, ball_acquisition, player_assignment, player_tracks=None, shots=None):
        """
        Detects interceptions where ball possession changes between opposing teams.

        Returns:
            list: (-1: no interception, 1: Team 1 interception, 2: Team 2 interception).
        """
        interceptions = [-1] * len(ball_acquisition)
        for frame, prev_team, current_team in self._find_transitions(
            ball_acquisition, player_assignment, player_tracks, shots
        ):
            if prev_team != current_team:
                interceptions[frame] = current_team
        return interceptions