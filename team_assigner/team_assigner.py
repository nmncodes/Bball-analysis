from collections import Counter, defaultdict
import re
from PIL import Image
import cv2
import numpy as np
import torch
from transformers import CLIPProcessor, CLIPModel

import sys
sys.path.append('../')
from utils import read_stub, save_stub

# Reference BGR colors for matching K-Means cluster centroids to --team1/--team2 prompts
_COLOR_BGR_MAP = {
    "white": (235, 235, 235),
    "black": (25, 25, 25),
    "grey": (130, 130, 130),
    "gray": (130, 130, 130),
    "yellow": (40, 200, 235),
    "gold": (40, 185, 225),
    "red": (40, 40, 210),
    "crimson": (45, 30, 175),
    "maroon": (40, 25, 120),
    "dark blue": (110, 45, 30),
    "navy": (100, 40, 25),
    "blue": (195, 95, 35),
    "light blue": (225, 175, 100),
    "purple": (150, 50, 120),
    "green": (55, 155, 45),
    "orange": (35, 125, 235),
}


class TeamAssigner:
    """
    Assigns players to teams using either fast scene-aware HSV/LAB K-Means clustering
    on pooled torso crops (default, works well even on blurry SD clips) or Fashion-CLIP.
    """
    def __init__(
        self,
        team_1_class_name="white shirt",
        team_2_class_name="dark blue shirt",
        method="kmeans",
    ):
        self.team_colors = {}
        self.player_team_dict = {}
        self.model = None
        self.processor = None

        self.team_1_class_name = team_1_class_name
        self.team_2_class_name = team_2_class_name
        self.method = method

    def load_model(self):
        """Loads Fashion-CLIP when using zero-shot text prompt mode."""
        if self.model is None or self.processor is None:
            self.model = CLIPModel.from_pretrained("patrickjohncyh/fashion-clip")
            self.model.eval()
            self.processor = CLIPProcessor.from_pretrained("patrickjohncyh/fashion-clip")

    def _crop_torso_bgr(self, frame, bbox, tight=False):
        """Crop the upper-torso jersey region from a player bounding box."""
        frame_h, frame_w = frame.shape[:2]
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(frame_w, int(bbox[2]))
        y2 = min(frame_h, int(bbox[3]))

        box_h = y2 - y1
        box_w = x2 - x1
        if box_h <= 0 or box_w <= 0:
            return None

        if tight:
            ty1 = y1 + int(0.18 * box_h)
            ty2 = y1 + int(0.46 * box_h)
            tx1 = x1 + int(0.28 * box_w)
            tx2 = x2 - int(0.28 * box_w)
        else:
            ty1 = y1 + int(0.15 * box_h)
            ty2 = y1 + int(0.55 * box_h)
            tx1 = x1 + int(0.18 * box_w)
            tx2 = x2 - int(0.18 * box_w)

        if (ty2 - ty1) >= 4 and (tx2 - tx1) >= 4:
            crop = frame[ty1:ty2, tx1:tx2]
        else:
            crop = frame[y1:y2, x1:x2]

        return crop if crop.size > 0 else None

    def _crop_torso(self, frame, bbox):
        crop = self._crop_torso_bgr(frame, bbox, tight=False)
        if crop is None:
            return None
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    def get_player_color(self, frame, bbox):
        """Classify a single player's jersey color via Fashion-CLIP."""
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
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]

        player_color = self.get_player_color(frame, player_bbox)
        team_id = 1 if player_color == self.team_1_class_name else 2
        self.player_team_dict[player_id] = team_id
        return team_id

    @staticmethod
    def _parse_reference_features(prompt_text):
        """Convert prompts like 'white or purple shirt' into weighted LAB+HSV reference vectors."""
        refs = []
        parts = re.split(r"\bor\b|,", prompt_text.lower())
        sorted_keys = sorted(_COLOR_BGR_MAP.keys(), key=len, reverse=True)
        for part in parts:
            for key in sorted_keys:
                if key in part:
                    bgr = np.uint8([[_COLOR_BGR_MAP[key]]])
                    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)
                    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).reshape(3).astype(np.float32)
                    refs.append(TeamAssigner._make_color_feature(lab, hsv))
                    break
        return refs

    @staticmethod
    def _make_color_feature(lab, hsv):
        return np.array([
            lab[0] * 0.65,
            (lab[1] - 128.0) * 1.8,
            (lab[2] - 128.0) * 1.8,
            hsv[1] * 0.90,
            hsv[2] * 0.50,
        ], dtype=np.float32)

    def _extract_segment_color_feature(self, occurrences, video_frames):
        """Pool tight-torso pixels across up to 5 frames of a player segment and compute dominant color."""
        max_samples = min(5, len(occurrences))
        step = max(1, len(occurrences) // max_samples)
        chosen = occurrences[::step][:max_samples]

        lab_pixels, hsv_pixels = [], []
        for frame_num, bbox in chosen:
            crop = self._crop_torso_bgr(video_frames[frame_num], bbox, tight=True)
            if crop is None:
                continue
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
            # Filter dark shadow/jersey-number ink unless majority of crop is dark (black/navy jerseys)
            bright_mask = hsv[:, 2] > 55
            if np.mean(bright_mask) > 0.35:
                lab = lab[bright_mask]
                hsv = hsv[bright_mask]
            lab_pixels.append(lab)
            hsv_pixels.append(hsv)

        if not lab_pixels:
            return None

        all_lab = np.vstack(lab_pixels).astype(np.float32)
        all_hsv = np.vstack(hsv_pixels).astype(np.float32)

        if len(all_lab) >= 4:
            _, labels, _ = cv2.kmeans(
                all_lab, 2, None,
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0),
                3, cv2.KMEANS_PP_CENTERS,
            )
            lbl_flat = labels.flatten()
            dom = 0 if np.sum(lbl_flat == 0) >= np.sum(lbl_flat == 1) else 1
            dom_lab = np.median(all_lab[lbl_flat == dom], axis=0)
            dom_hsv = np.median(all_hsv[lbl_flat == dom], axis=0)
        else:
            dom_lab = np.median(all_lab, axis=0)
            dom_hsv = np.median(all_hsv, axis=0)

        return self._make_color_feature(dom_lab, dom_hsv)

    def _assign_teams_kmeans(self, video_frames, frame_segments, segment_occurrences):
        """
        Cluster player track segments into 2 teams per continuous scene (split on track-continuity cuts),
        fitting centroids on stable (>=5 frame) tracks and matching clusters to --team1/--team2 anchors.
        """
        # Split scenes whenever active segment keys lose continuity across frames
        scenes = []
        curr_scene_segs = set()
        recent_segs = set()
        for seg_map in frame_segments:
            curr_segs = set(seg_map.values())
            if recent_segs and curr_segs and len(recent_segs & curr_segs) == 0:
                if curr_scene_segs:
                    scenes.append(curr_scene_segs)
                    curr_scene_segs = set()
            curr_scene_segs.update(curr_segs)
            if curr_segs:
                recent_segs = curr_segs
        if curr_scene_segs:
            scenes.append(curr_scene_segs)

        t1_refs = self._parse_reference_features(self.team_1_class_name)
        t2_refs = self._parse_reference_features(self.team_2_class_name)

        segment_team = {}
        for scene_segs in scenes:
            fit_feats, all_feats, all_keys = [], [], []
            for sk in scene_segs:
                occ = segment_occurrences[sk]
                feat = self._extract_segment_color_feature(occ, video_frames)
                if feat is not None:
                    all_feats.append(feat)
                    all_keys.append(sk)
                    if len(occ) >= 5:
                        fit_feats.append(feat)

            if len(fit_feats) < 2:
                fit_feats = all_feats

            if len(fit_feats) < 2:
                for sk in scene_segs:
                    segment_team[sk] = 1
                continue

            _, _, centers = cv2.kmeans(
                np.array(fit_feats, dtype=np.float32), 2, None,
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5),
                10, cv2.KMEANS_PP_CENTERS,
            )

            # Orient cluster 0 vs cluster 1 to match --team1 and --team2 color names
            cluster_to_team = {0: 1, 1: 2}
            if t1_refs and t2_refs:
                c0, c1 = centers[0], centers[1]
                d0_t1 = min(float(np.linalg.norm(c0 - r)) for r in t1_refs)
                d0_t2 = min(float(np.linalg.norm(c0 - r)) for r in t2_refs)
                d1_t1 = min(float(np.linalg.norm(c1 - r)) for r in t1_refs)
                d1_t2 = min(float(np.linalg.norm(c1 - r)) for r in t2_refs)
                if (d0_t2 + d1_t1) < (d0_t1 + d1_t2):
                    cluster_to_team = {0: 2, 1: 1}

            # Assign every segment in this scene to nearest fitted centroid
            for sk, feat in zip(all_keys, all_feats):
                d0 = float(np.linalg.norm(feat - centers[0]))
                d1 = float(np.linalg.norm(feat - centers[1]))
                lbl = 0 if d0 <= d1 else 1
                segment_team[sk] = cluster_to_team[lbl]

        return segment_team

    def _assign_teams_clip(self, video_frames, segment_occurrences):
        self.load_model()
        sample_records = []
        for seg_key, occurrences in segment_occurrences.items():
            max_samples = min(5, len(occurrences))
            step = max(1, len(occurrences) // max_samples)
            for frame_num, bbox in occurrences[::step][:max_samples]:
                pil_crop = self._crop_torso(video_frames[frame_num], bbox)
                if pil_crop is not None:
                    sample_records.append((seg_key, pil_crop))

        segment_votes = defaultdict(Counter)
        batch_size = 32
        for i in range(0, len(sample_records), batch_size):
            batch = sample_records[i:i + batch_size]
            predicted_teams = self._classify_crop_batch([item[1] for item in batch])
            for (seg_key, _), team_id in zip(batch, predicted_teams):
                segment_votes[seg_key][team_id] += 1

        return {sk: votes.most_common(1)[0][0] for sk, votes in segment_votes.items()}

    def get_player_teams_across_frames(self, video_frames, player_tracks, read_from_stub=False, stub_path=None):
        """
        Assigns teams to players using either scene-aware HSV/LAB K-Means ('kmeans')
        or Fashion-CLIP ('clip'), with prompt- and method-aware stub caching.
        """
        cached = read_stub(read_from_stub, stub_path)
        if isinstance(cached, dict):
            assignments = cached.get("assignments")
            if (
                assignments is not None
                and len(assignments) == len(video_frames)
                and cached.get("method", "clip") == self.method
                and cached.get("team_1") == self.team_1_class_name
                and cached.get("team_2") == self.team_2_class_name
            ):
                return assignments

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

        if self.method == "kmeans":
            segment_team = self._assign_teams_kmeans(
                video_frames, frame_segments, segment_occurrences
            )
        else:
            segment_team = self._assign_teams_clip(video_frames, segment_occurrences)

        player_assignment = []
        for seg_map in frame_segments:
            frame_dict = {}
            for player_id, seg_key in seg_map.items():
                frame_dict[player_id] = segment_team.get(seg_key, 1)
            player_assignment.append(frame_dict)

        save_stub(stub_path, {
            "method": self.method,
            "team_1": self.team_1_class_name,
            "team_2": self.team_2_class_name,
            "assignments": player_assignment,
        })

        return player_assignment