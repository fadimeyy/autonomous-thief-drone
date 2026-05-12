"""
Improved Track Class
====================
Better velocity estimation and prediction
"""

import cv2
import numpy as np
from collections import deque
from typing import NamedTuple, Tuple
from config.config import CONFIG


class Detection(NamedTuple):
    bbox: Tuple[int, int, int, int]
    center: Tuple[float, float]
    confidence: float


class Track:
    """Enhanced track with better velocity estimation"""
    
    def __init__(self, track_id: int, detection: Detection, timestamp: float):
        self.id = track_id
        self.hits = 1
        self.lost_frames = 0
        
        # ✅ Kalman Filter for smooth tracking
        self.kf = cv2.KalmanFilter(4, 2)
        dt = 0.033  # ~30 FPS
        
        self.kf.transitionMatrix = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], np.float32)
        
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], np.float32)
        
        # ✅ Lower process noise for smoother tracking
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.02
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.3
        
        # Initialize state
        cx, cy = detection.center
        self.kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
        
        # Current state
        self.bbox = detection.bbox
        self.center = detection.center
        
        # ✅ Pixel velocity tracking
        self.prev_center = detection.center
        self.pixel_velocity = np.array([0.0, 0.0])
        self.last_timestamp = timestamp
        
        # ✅ World position tracking
        self.world_positions = deque(maxlen=15)  # Longer history
        self.world_velocities = deque(maxlen=8)
        self.world_timestamps = deque(maxlen=15)
    
    def predict(self) -> Tuple[float, float]:
        """Predict next position using Kalman filter"""
        pred = self.kf.predict()
        return float(pred[0]), float(pred[1])
    
    def update(self, detection: Detection, timestamp: float):
        """Update track with new detection"""
        # ✅ Calculate pixel velocity
        dt = max(timestamp - self.last_timestamp, 0.001)
        new_center = np.array(detection.center)
        old_center = np.array(self.center)
        
        # Smooth velocity update
        new_velocity = (new_center - old_center) / dt
        self.pixel_velocity = 0.7 * self.pixel_velocity + 0.3 * new_velocity
        
        # Update Kalman filter
        measurement = np.array([
            [detection.center[0]], 
            [detection.center[1]]
        ], np.float32)
        self.kf.correct(measurement)
        
        # Update state
        self.prev_center = self.center
        self.bbox = detection.bbox
        self.center = detection.center
        self.hits += 1
        self.lost_frames = 0
        self.last_timestamp = timestamp
    
    def miss(self):
        """Handle missed detection"""
        self.predict()
        self.lost_frames += 1
    
    def get_predicted_bbox(self, lead_time: float = 0.3) -> Tuple[int, int, int, int]:
        """
        Predict bbox position after lead_time seconds
        
        Args:
            lead_time: Prediction time in seconds
            
        Returns:
            (x1, y1, x2, y2) predicted bbox
        """
        # Calculate displacement
        dx = self.pixel_velocity[0] * lead_time
        dy = self.pixel_velocity[1] * lead_time
        
        # Apply to bbox
        x1, y1, x2, y2 = self.bbox
        
        return (
            int(x1 + dx),
            int(y1 + dy),
            int(x2 + dx),
            int(y2 + dy)
        )
    
    def get_pixel_speed(self) -> float:
        """Get speed in pixels/second"""
        return float(np.linalg.norm(self.pixel_velocity))
    
    def update_world_position(self, world_pos: np.ndarray, timestamp: float):
        """
        Update world position and calculate velocity
        
        Args:
            world_pos: Position in world coordinates [x, y, z]
            timestamp: Current timestamp
        """
        self.world_positions.append(world_pos.copy())
        self.world_timestamps.append(timestamp)
        
        # ✅ Calculate velocity from recent positions
        if len(self.world_positions) >= 3:
            # Use last 3 positions for stable velocity
            recent_positions = list(self.world_positions)[-3:]
            recent_times = list(self.world_timestamps)[-3:]
            
            # Calculate velocities between consecutive points
            velocities = []
            for i in range(len(recent_positions) - 1):
                dt = recent_times[i + 1] - recent_times[i]
                if dt > 0.001:  # Avoid division by zero
                    delta = recent_positions[i + 1] - recent_positions[i]
                    vel = np.linalg.norm(delta) / dt
                    
                    # ✅ Filter unrealistic velocities
                    if vel < 10.0:  # Max ~36 km/h
                        velocities.append(vel)
            
            if velocities:
                # ✅ Use median velocity (robust to outliers)
                median_vel = float(np.median(velocities))
                self.world_velocities.append(median_vel)
    
    def get_world_velocity(self) -> float:
        """
        Get smoothed world velocity in m/s
        
        Returns:
            Velocity in meters per second
        """
        if not self.world_velocities:
            return 0.0
        
        # ✅ Use median of recent velocities
        return float(np.median(list(self.world_velocities)))
    
    def is_active(self) -> bool:
        """Check if track is still active"""
        return self.lost_frames < CONFIG.MAX_LOST_FRAMES
    
    def get_confidence(self) -> float:
        """
        Get tracking confidence score
        
        Returns:
            Confidence score between 0 and 1
        """
        # Based on hits and lost frames
        confidence = min(self.hits / 10.0, 1.0)  # Max out at 10 hits
        confidence *= max(0, 1.0 - self.lost_frames / CONFIG.MAX_LOST_FRAMES)
        
        return confidence