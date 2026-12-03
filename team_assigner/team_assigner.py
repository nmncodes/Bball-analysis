from collections import Counter, defaultdict
from PIL import Image
import cv2
import torch
from transformers import CLIPProcessor, CLIPModel

import sys 
sys.path.append('../')
from utils import read_stub, save_stub

class TeamAssigner:
    """
    A class that assigns players to teams based on their jersey colors using visual analysis.

    Uses Fashion-CLIP on cropped player torsos and aggregates predictions per continuous
    player track segment via majority voting to prevent mid-play team flips.
    """
    def __init__(self,
                 team_1_class_name="white shirt",
                 team_2_class_name="dark blue shirt",
                 ):
        """
        Initialize the TeamAssigner with specified team jersey descriptions.

        Args:
            team_1_class_name (str): Description of Team 1's jersey appearance.
            team_2_class_name (str): Description of Team 2's jersey appearance.
        """
        self.team_colors = {}
        self.player_team_dict = {}
        self.model = None
        self.processor = None

        self.team_1_class_name = team_1_class_name
        self.team_2_class_name = team_2_class_name

    def load_model(self):
        """Loads the pre-trained vision model for jersey color classification."""
        if self.model is None or self.processor is None:
            self.model = CLIPModel.from_pretrained("patrickjohncyh/fashion-clip")
            self.model.eval()
            self.processor = CLIPProcessor.from_pretrained("patrickjohncyh/fashion-clip")

    def _crop_torso(self, frame, bbox):
        """Crop the upper-torso jersey region to avoid floor, shoes, and shorts noise."""
        frame_h, frame_w = frame.shape[:2]
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(frame_w, int(bbox[2]))
        y2 = min(frame_h, int(bbox[3]))

        box_h = y2 - y1
        box_w = x2 - x1
        if box_h <= 0 or box_w <= 0:
            return None

        ty1 = y1 + int(0.15 * box_h)
        ty2 = y1 + int(0.55 * box_h)
        tx1 = x1 + int(0.18 * box_w)
        tx2 = x2 - int(0.18 * box_w)

        if (ty2 - ty1) >= 8 and (tx2 - tx1) >= 8:
            crop = frame[ty1:ty2, tx1:tx2]
        else:
            crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return None
        rgb_image = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb_image)

    def get_player_color(self, frame, bbox):
        """
        Analyzes the jersey color of a player within the given bounding box.

        Args:
            frame (numpy.ndarray): The video frame containing the player.
            bbox (tuple): Bounding box coordinates of the player.

        Returns:
            str: The classified jersey color/description.
        """
        self.load_model()
        pil_image = self._crop_torso(frame, bbox)
        if pil_image is None:
            return self.team_1_class_name

        classes = [self.team_1_class_name, self.team_2_class_name]
        inputs = self.processor(text=classes, images=pil_image, return_tensors="pt", padding=True)

        with torch.no_grad():
            outputs = self.model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)
        return classes[int(probs.argmax(dim=1)[0])]

    def _classify_crop_batch(self, pil_images):
        """Classify a batch of cropped torso PIL images into team IDs (1 or 2)."""
        if not pil_images:
            return []
        classes = [self.team_1_class_name, self.team_2_class_name]
        inputs = self.processor(text=classes, images=pil_images, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)
        indices = probs.argmax(dim=1).tolist()
        return [1 if idx == 0 else 2 for idx in indices]

    def get_player_team(self, frame, player_bbox, player_id):
        """
        Gets the team assignment for a player, using cached results if available.

        Args:
            frame (numpy.ndarray): The video frame containing the player.
            player_bbox (tuple): Bounding box coordinates of the player.
            player_id (int): Unique identifier for the player.

        Returns:
            int: Team ID (1 or 2) assigned to the player.
        """
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]

        player_color = self.get_player_color(frame, player_bbox)
        team_id = 1 if player_color == self.team_1_class_name else 2

        self.player_team_dict[player_id] = team_id
        return team_id

    def get_player_teams_across_frames(self, video_frames, player_tracks, read_from_stub=False, stub_path=None):
        """
        Processes all video frames to assign teams to players via per-track-segment
        majority voting on torso crops, with team-prompt-aware caching.
        """
        cached = read_stub(read_from_stub, stub_path)
        if isinstance(cached, dict):
            assignments = cached.get("assignments")
            if (
                assignments is not None
                and len(assignments) == len(video_frames)
                and cached.get("team_1") == self.team_1_class_name
                and cached.get("team_2") == self.team_2_class_name
            ):
                return assignments

        self.load_model()

        # Split player IDs into continuous segments (guards against ID reuse after scene cuts).
        gap_threshold = 30
        last_seen = {}
        segment_counts = defaultdict(int)
        frame_segments = []
        segment_occurrences = defaultdict(list)

        for frame_num, player_track in enumerate(player_tracks):
            seg_map = {}
            for player_id, track in player_track.items():
                if player_id in last_seen and (frame_num - last_seen[player_id]) > gap_threshold:
                    segment_counts[player_id] += 1
                last_seen[player_id] = frame_num
                seg_key = (player_id, segment_counts[player_id])
                seg_map[player_id] = seg_key
                segment_occurrences[seg_key].append((frame_num, track['bbox']))
            frame_segments.append(seg_map)

        # Sample up to 5 evenly spaced crops per track segment and batch through CLIP.
        sample_records = []
        for seg_key, occurrences in segment_occurrences.items():
            max_samples = min(5, len(occurrences))
            step = max(1, len(occurrences) // max_samples)
            chosen = occurrences[::step][:max_samples]
            for frame_num, bbox in chosen:
                pil_crop = self._crop_torso(video_frames[frame_num], bbox)
                if pil_crop is not None:
                    sample_records.append((seg_key, pil_crop))

        segment_votes = defaultdict(Counter)
        batch_size = 32
        for i in range(0, len(sample_records), batch_size):
            batch = sample_records[i:i + batch_size]
            crops = [item[1] for item in batch]
            predicted_teams = self._classify_crop_batch(crops)
            for (seg_key, _), team_id in zip(batch, predicted_teams):
                segment_votes[seg_key][team_id] += 1

        segment_team = {}
        for seg_key, votes in segment_votes.items():
            segment_team[seg_key] = votes.most_common(1)[0][0]

        player_assignment = []
        for seg_map in frame_segments:
            frame_dict = {}
            for player_id, seg_key in seg_map.items():
                frame_dict[player_id] = segment_team.get(seg_key, 1)
            player_assignment.append(frame_dict)

        save_stub(stub_path, {
            "team_1": self.team_1_class_name,
            "team_2": self.team_2_class_name,
            "assignments": player_assignment,
        })

        return player_assignment