import os
import argparse
from utils import read_video, save_video
from trackers import PlayerTracker, BallTracker
from team_assigner import TeamAssigner
from court_keypoint_detector import CourtKeypointDetector
from ball_aquisition import BallAquisitionDetector
from pass_and_interception_detector import PassAndInterceptionDetector
from shot_detector import ShotDetector
from scoreboard_reader import ScoreboardReader
from tactical_view_converter import TacticalViewConverter
from speed_and_distance_calculator import SpeedAndDistanceCalculator
from drawers import (
    PlayerTracksDrawer,
    BallTracksDrawer,
    CourtKeypointDrawer,
    TeamBallControlDrawer,
    FrameNumberDrawer,
    PassInterceptionDrawer,
    TacticalViewDrawer,
    SpeedAndDistanceDrawer,
    ShotDrawer,
)
from configs import (
    STUBS_DEFAULT_PATH,
    PLAYER_DETECTOR_PATH,
    BALL_DETECTOR_PATH,
    COURT_KEYPOINT_DETECTOR_PATH,
    OUTPUT_VIDEO_PATH,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Basketball Video Analysis')
    parser.add_argument('input_video', type=str, help='Path to input video file')
    parser.add_argument('--output_video', type=str, default=OUTPUT_VIDEO_PATH,
                        help='Path to output video file')
    parser.add_argument('--stub_path', type=str, default=STUBS_DEFAULT_PATH,
                        help='Path to stub directory')
    parser.add_argument('--team1', type=str, default='white shirt',
                        help='Jersey description for Team 1')
    parser.add_argument('--team2', type=str, default='dark blue shirt',
                        help='Jersey description for Team 2')
    parser.add_argument('--team_method', type=str, choices=['kmeans', 'clip'], default='kmeans',
                        help='Team assignment method: fast HSV/LAB K-Means (default) or Fashion-CLIP')
    parser.add_argument('--court_type', type=str, choices=['fiba', 'nba'], default='fiba',
                        help='Court standard for 3-point line distance')
    parser.add_argument('--with_speed', action='store_true',
                        help='Enable speed and distance calculation/overlay (off by default)')
    parser.add_argument('--with_ball_control', action='store_true',
                        help='Enable team ball control %% overlay (off by default)')
    parser.add_argument('--no_tactical', action='store_true',
                        help='Skip court keypoints and 2D tactical map for faster pass/steal runs')
    parser.add_argument('--no_shots', action='store_true',
                        help='Skip shot and 3-pointer detection')
    parser.add_argument('--no_scoreboard_ocr', action='store_true',
                        help='Disable scoreboard OCR shot cross-verification')
    return parser.parse_args()


def print_summary(passes, interceptions, shots):
    t1_passes = sum(1 for p in passes if p == 1)
    t2_passes = sum(1 for p in passes if p == 2)
    t1_inter = sum(1 for x in interceptions if x == 1)
    t2_inter = sum(1 for x in interceptions if x == 2)

    print("\n=== Analysis Summary ===")
    print(f"Team 1 -> Passes: {t1_passes}, Interceptions: {t1_inter}")
    print(f"Team 2 -> Passes: {t2_passes}, Interceptions: {t2_inter}")
    if shots:
        for idx, s in enumerate(shots, 1):
            kind = "3PT" if s["is_three"] else "2PT"
            outcome = "MADE" if s["made"] else "MISS"
            tag = f" [{s['verified_by']}]" if s.get("verified_by") else ""
            print(
                f"Shot #{idx} @ frame {s['frame']}: Team {s['team']} "
                f"(player {s['shooter_id']}) {kind} {outcome}{tag}"
            )
    else:
        print("Shots detected: 0")


def main():
    args = parse_args()

    # Read Video
    video_frames = read_video(args.input_video)

    # Initialize Trackers
    player_tracker = PlayerTracker(PLAYER_DETECTOR_PATH)
    ball_tracker = BallTracker(BALL_DETECTOR_PATH)

    # Run Player + Hoop + Scoreboard Detection (uses stubs if present)
    player_stub = os.path.join(args.stub_path, 'player_track_stubs.pkl')
    hoop_stub = os.path.join(args.stub_path, 'hoop_track_stubs.pkl')
    scoreboard_stub = os.path.join(args.stub_path, 'scoreboard_track_stubs.pkl')
    if args.no_shots:
        player_tracks = player_tracker.get_object_tracks(
            video_frames, read_from_stub=True, stub_path=player_stub
        )
        hoop_tracks = [{} for _ in video_frames]
        scoreboard_tracks = [{} for _ in video_frames]
    elif args.no_scoreboard_ocr:
        player_tracks, hoop_tracks = player_tracker.get_player_and_hoop_tracks(
            video_frames,
            read_from_stub=True,
            player_stub_path=player_stub,
            hoop_stub_path=hoop_stub,
        )
        scoreboard_tracks = [{} for _ in video_frames]
    else:
        player_tracks, hoop_tracks, scoreboard_tracks = player_tracker.get_player_and_hoop_tracks(
            video_frames,
            read_from_stub=True,
            player_stub_path=player_stub,
            hoop_stub_path=hoop_stub,
            scoreboard_stub_path=scoreboard_stub,
        )

    # Run Ball Detection + Cleaning + Short-Gap Interpolation
    ball_tracks = ball_tracker.get_object_tracks(
        video_frames,
        read_from_stub=True,
        stub_path=os.path.join(args.stub_path, 'ball_track_stubs.pkl'),
    )
    ball_tracks = ball_tracker.remove_wrong_detections(ball_tracks)
    ball_tracks = ball_tracker.interpolate_ball_positions(ball_tracks)

    # Assign Player Teams
    team_assigner = TeamAssigner(
        team_1_class_name=args.team1,
        team_2_class_name=args.team2,
        method=args.team_method,
    )
    player_assignment = team_assigner.get_player_teams_across_frames(
        video_frames,
        player_tracks,
        read_from_stub=True,
        stub_path=os.path.join(args.stub_path, 'player_assignment_stub.pkl'),
    )

    # Ball Acquisition
    ball_aquisition_detector = BallAquisitionDetector()
    ball_aquisition = ball_aquisition_detector.detect_ball_possession(player_tracks, ball_tracks)

    # Court Keypoints + Tactical View (needed for 2D map, speed, and 3-pt line check)
    tactical_view_converter = TacticalViewConverter(
        court_image_path="./images/basketball_court.png"
    )
    court_keypoints_per_frame = None
    tactical_player_positions = None
    if not args.no_tactical:
        court_keypoint_detector = CourtKeypointDetector(COURT_KEYPOINT_DETECTOR_PATH)
        court_keypoints_per_frame = court_keypoint_detector.get_court_keypoints(
            video_frames,
            read_from_stub=True,
            stub_path=os.path.join(args.stub_path, 'court_key_points_stub.pkl'),
        )
        court_keypoints_per_frame = tactical_view_converter.validate_keypoints(court_keypoints_per_frame)
        tactical_player_positions = tactical_view_converter.transform_players_to_tactical_view(
            court_keypoints_per_frame, player_tracks
        )

    # Shot & 3-Pointer Detection + Scoreboard OCR Cross-Verification
    shots = []
    if not args.no_shots:
        shot_detector = ShotDetector(
            court_width_px=tactical_view_converter.width,
            court_height_px=tactical_view_converter.height,
            actual_width_m=tactical_view_converter.actual_width_in_meters,
            actual_height_m=tactical_view_converter.actual_height_in_meters,
            court_type=args.court_type,
        )
        shots = shot_detector.detect_shots(
            ball_tracks,
            hoop_tracks,
            ball_aquisition,
            player_assignment,
            tactical_player_positions=tactical_player_positions,
        )
        if not args.no_scoreboard_ocr:
            scoreboard_reader = ScoreboardReader()
            frame_scores = scoreboard_reader.read_scores_across_frames(
                video_frames,
                scoreboard_tracks,
                read_from_stub=True,
                stub_path=os.path.join(args.stub_path, 'scoreboard_scores_stub.pkl'),
            )
            shots = scoreboard_reader.reconcile_shots_with_scoreboard(
                shots,
                frame_scores,
                ball_acquisition=ball_aquisition,
                player_assignment=player_assignment,
            )

    # Detect Passes and Interceptions (filtering dead-ball gaps, swaps, and post-shot rebounds)
    pass_and_interception_detector = PassAndInterceptionDetector()
    passes = pass_and_interception_detector.detect_passes(
        ball_aquisition, player_assignment, player_tracks=player_tracks, shots=shots
    )
    interceptions = pass_and_interception_detector.detect_interceptions(
        ball_aquisition, player_assignment, player_tracks=player_tracks, shots=shots
    )

    # Optional Speed & Distance Calculation (disabled by default)
    player_distances_per_frame = None
    player_speed_per_frame = None
    if args.with_speed and not args.no_tactical:
        speed_and_distance_calculator = SpeedAndDistanceCalculator(
            tactical_view_converter.width,
            tactical_view_converter.height,
            tactical_view_converter.actual_width_in_meters,
            tactical_view_converter.actual_height_in_meters,
        )
        player_distances_per_frame = speed_and_distance_calculator.calculate_distance(tactical_player_positions)
        player_speed_per_frame = speed_and_distance_calculator.calculate_speed(player_distances_per_frame)

    # Draw output
    player_tracks_drawer = PlayerTracksDrawer()
    ball_tracks_drawer = BallTracksDrawer()
    frame_number_drawer = FrameNumberDrawer()
    pass_and_interceptions_drawer = PassInterceptionDrawer()

    output_video_frames = player_tracks_drawer.draw(
        video_frames, player_tracks, player_assignment, ball_aquisition
    )
    output_video_frames = ball_tracks_drawer.draw(output_video_frames, ball_tracks)

    if not args.no_tactical and court_keypoints_per_frame is not None:
        court_keypoint_drawer = CourtKeypointDrawer()
        output_video_frames = court_keypoint_drawer.draw(output_video_frames, court_keypoints_per_frame)

    output_video_frames = frame_number_drawer.draw(output_video_frames)
    if args.with_ball_control:
        team_ball_control_drawer = TeamBallControlDrawer()
        output_video_frames = team_ball_control_drawer.draw(
            output_video_frames, player_assignment, ball_aquisition
        )
    output_video_frames = pass_and_interceptions_drawer.draw(
        output_video_frames, passes, interceptions
    )

    if not args.no_shots:
        shot_drawer = ShotDrawer()
        output_video_frames = shot_drawer.draw(output_video_frames, shots)

    if args.with_speed and not args.no_tactical and player_distances_per_frame is not None:
        speed_and_distance_drawer = SpeedAndDistanceDrawer()
        output_video_frames = speed_and_distance_drawer.draw(
            output_video_frames,
            player_tracks,
            player_distances_per_frame,
            player_speed_per_frame,
        )

    if not args.no_tactical and tactical_player_positions is not None:
        tactical_view_drawer = TacticalViewDrawer()
        output_video_frames = tactical_view_drawer.draw(
            output_video_frames,
            tactical_view_converter.court_image_path,
            tactical_view_converter.width,
            tactical_view_converter.height,
            tactical_view_converter.key_points,
            tactical_player_positions,
            player_assignment,
            ball_aquisition,
        )

    # Save video
    save_video(output_video_frames, args.output_video)
    print_summary(passes, interceptions, shots)


if __name__ == '__main__':
    main()
