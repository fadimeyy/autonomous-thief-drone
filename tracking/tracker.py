"""
Improved Tracking Module
========================
Multi-object tracking with Hungarian algorithm-style matching
"""

import numpy as np
from typing import List
from tracking.track import Track, Detection
from config.config import CONFIG


class TrackingModule:
    """Multi-object tracker with improved matching"""
    
    def __init__(self):
        self.tracks = {}  # track_id -> Track
        self.next_id = 0
        
        # ✅ Matching parameters
        self.max_match_distance = CONFIG.MAX_TRACKING_DISTANCE
        
    def update(self, detections: List[Detection], timestamp: float) -> List[Track]:
        """
        Update tracks with new detections
        
        Args:
            detections: List of detections from current frame
            timestamp: Current timestamp
            
        Returns:
            List of active tracks
        """
        # ✅ Predict all track positions
        predictions = {}
        for track_id, track in self.tracks.items():
            pred_x, pred_y = track.predict()
            predictions[track_id] = (pred_x, pred_y)
        
        # ✅ Match detections to tracks (greedy assignment)
        matched_tracks = set()
        matched_detections = set()
        
        for det_idx, detection in enumerate(detections):
            best_track_id = None
            best_distance = self.max_match_distance
            
            # Find closest track
            for track_id, (pred_x, pred_y) in predictions.items():
                if track_id in matched_tracks:
                    continue
                
                # Calculate distance
                dx = detection.center[0] - pred_x
                dy = detection.center[1] - pred_y
                distance = np.sqrt(dx**2 + dy**2)
                
                if distance < best_distance:
                    best_distance = distance
                    best_track_id = track_id
            
            # ✅ Match or create new track
            if best_track_id is not None:
                # Update existing track
                self.tracks[best_track_id].update(detection, timestamp)
                matched_tracks.add(best_track_id)
                matched_detections.add(det_idx)
            
            else:
                # Create new track
                new_track = Track(self.next_id, detection, timestamp)
                self.tracks[self.next_id] = new_track
                matched_tracks.add(self.next_id)
                self.next_id += 1
        
        # ✅ Handle unmatched tracks (missed detections)
        to_delete = []
        for track_id in self.tracks.keys():
            if track_id not in matched_tracks:
                self.tracks[track_id].miss()
                
                # ✅ Delete inactive tracks
                if not self.tracks[track_id].is_active():
                    to_delete.append(track_id)
        
        # ✅ Clean up dead tracks
        for track_id in to_delete:
            del self.tracks[track_id]
        
        # Return active tracks
        return [track for track in self.tracks.values() if track.is_active()]
    
    def get_track(self, track_id: int):
        """Get track by ID"""
        return self.tracks.get(track_id)
    
    def get_all_tracks(self) -> List[Track]:
        """Get all tracks (including inactive)"""
        return list(self.tracks.values())
    
    def get_active_tracks(self) -> List[Track]:
        """Get only active tracks"""
        return [track for track in self.tracks.values() if track.is_active()]
    
    def clear(self):
        """Clear all tracks"""
        self.tracks.clear()
        self.next_id = 0