from ultralytics import YOLO
import supervision as sv
import sys 
sys.path.append('../')
from utils import read_stub, save_stub

class PlayerTracker:
    """
    A class that handles player detection and tracking using YOLO and ByteTrack.

    This class combines YOLO object detection with ByteTrack tracking to maintain consistent
    player identities across frames while processing detections in batches.
    """
    def __init__(self, model_path):
        """
        Initialize the PlayerTracker with YOLO model and ByteTrack tracker.

        Args:
            model_path (str): Path to the YOLO model weights.
        """
        self.model = YOLO(model_path) 
        self.tracker = sv.ByteTrack()

    def detect_frames(self, frames):
        """
        Detect players in a sequence of frames using batch processing.

        Args:
            frames (list): List of video frames to process.

        Returns:
            list: YOLO detection results for each frame.
        """
        batch_size=20 
        detections = [] 
        for i in range(0,len(frames),batch_size):
            detections_batch = self.model.predict(frames[i:i+batch_size],conf=0.5)
            detections += detections_batch
        return detections

    def _extract_tracks_from_detections(self, detections):
        """Extract ByteTrack player tracks and highest-confidence hoop boxes from YOLO detections."""
        player_tracks = []
        hoop_tracks = []

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}
            player_cls_id = cls_names_inv.get('Player')
            hoop_cls_id = cls_names_inv.get('Hoop')

            detection_supervision = sv.Detections.from_ultralytics(detection)
            detection_with_tracks = self.tracker.update_with_detections(detection_supervision)

            player_tracks.append({})
            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]

                if player_cls_id is not None and cls_id == player_cls_id:
                    player_tracks[frame_num][track_id] = {"bbox": bbox}

            hoop_tracks.append({})
            best_hoop_bbox = None
            best_hoop_conf = 0.0
            for frame_detection in detection_supervision:
                bbox = frame_detection[0].tolist()
                conf = float(frame_detection[2])
                cls_id = frame_detection[3]
                if hoop_cls_id is not None and cls_id == hoop_cls_id and conf > best_hoop_conf:
                    best_hoop_conf = conf
                    best_hoop_bbox = bbox

            if best_hoop_bbox is not None:
                hoop_tracks[frame_num][1] = {"bbox": best_hoop_bbox}

        return player_tracks, hoop_tracks

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        """
        Get player tracking results for a sequence of frames with optional caching.
        """
        tracks = read_stub(read_from_stub, stub_path)
        if tracks is not None and len(tracks) == len(frames):
            return tracks

        detections = self.detect_frames(frames)
        player_tracks, _ = self._extract_tracks_from_detections(detections)
        save_stub(stub_path, player_tracks)
        return player_tracks

    def get_player_and_hoop_tracks(
        self, frames, read_from_stub=False, player_stub_path=None, hoop_stub_path=None
    ):
        """
        Get both player and hoop tracks using a single YOLO detection pass when stubs are missing.
        """
        player_tracks = read_stub(read_from_stub, player_stub_path)
        hoop_tracks = read_stub(read_from_stub, hoop_stub_path)

        valid_players = player_tracks is not None and len(player_tracks) == len(frames)
        valid_hoops = hoop_tracks is not None and len(hoop_tracks) == len(frames)

        if valid_players and valid_hoops:
            return player_tracks, hoop_tracks

        detections = self.detect_frames(frames)
        fresh_players, fresh_hoops = self._extract_tracks_from_detections(detections)

        if not valid_players:
            player_tracks = fresh_players
            save_stub(player_stub_path, player_tracks)

        if not valid_hoops:
            hoop_tracks = fresh_hoops
            save_stub(hoop_stub_path, hoop_tracks)

        return player_tracks, hoop_tracks
