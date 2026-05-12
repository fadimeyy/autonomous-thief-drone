"""
Improved Pure Pursuit Guidance
===============================
Smooth, predictive tracking with distance-based speed adaptation
"""

import numpy as np
from typing import Tuple
from config.config import CONFIG


class PurePursuitGuidance:
    """
    Pure Pursuit with smooth speed control
    """
    
    def __init__(self):
        self.lookahead = CONFIG.LOOKAHEAD_DISTANCE
        
        # ✅ Speed adjustment parameters
        self.close_range = 3.0      # Very close
        self.medium_range = 8.0     # Medium distance
        self.far_range = 15.0       # Far distance
        
    def compute_guidance(
        self,
        drone_pos: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Compute smooth guidance command
        
        Args:
            drone_pos: Drone position [x, y, z]
            target_pos: Target position [x, y, z]
            target_vel: Target velocity [vx, vy, vz]
        
        Returns:
            (direction_vector, desired_speed)
        """
        # ✅ Calculate XY distance (ignore Z)
        direction_to_target = target_pos - drone_pos
        distance = np.linalg.norm(direction_to_target[:2])
        
        # ✅ PREDICTION: Where will target be?
        target_speed = np.linalg.norm(target_vel[:2])
        
        # Lead time based on distance
        if distance < self.close_range:
            lead_time = 0.2  # Short prediction when close
        elif distance < self.medium_range:
            lead_time = 0.5  # Medium prediction
        elif distance < self.far_range:
            lead_time = 1.0  # Longer prediction
        else:
            lead_time = 1.5  # Max prediction for far targets
        
        # ✅ Predicted target position
        target_future = target_pos + target_vel * lead_time
        
        # Direction to predicted position
        direction = target_future - drone_pos
        predicted_distance = np.linalg.norm(direction[:2])
        
        # Normalize direction (XYZ)
        direction_norm = np.linalg.norm(direction)
        if direction_norm > 0.01:
            direction = direction / direction_norm
        else:
            # Default forward
            direction = np.array([1.0, 0.0, 0.0])
        
        # ✅ SMOOTH SPEED ADAPTATION
        if distance < self.close_range:
            # Very close - match target speed closely
            speed_multiplier = 0.95
            base_speed = max(target_speed * speed_multiplier, CONFIG.MIN_SPEED)
            
        elif distance < self.medium_range:
            # Medium distance - slightly faster than target
            speed_multiplier = 1.15
            base_speed = max(target_speed * speed_multiplier, CONFIG.CRUISE_SPEED)
            
        elif distance < self.far_range:
            # Far - accelerate to catch up
            speed_multiplier = 1.4
            base_speed = min(
                target_speed * speed_multiplier + 0.8,
                CONFIG.MAX_SPEED * 0.85
            )
            
        else:
            # Very far - use max speed
            base_speed = CONFIG.MAX_SPEED
        
        # ✅ Clamp to configured limits
        desired_speed = np.clip(base_speed, CONFIG.MIN_SPEED, CONFIG.MAX_SPEED)
        
        # ✅ Reduce Z component for stable altitude
        direction[2] = direction[2] * 0.3  # Dampen vertical movement
        
        # Re-normalize after Z adjustment
        direction_norm = np.linalg.norm(direction)
        if direction_norm > 0.01:
            direction = direction / direction_norm
        
        return direction, desired_speed
    
    def compute(
        self, 
        drone_pos: np.ndarray, 
        target_pos: np.ndarray, 
        target_vel: np.ndarray = None
    ) -> Tuple[np.ndarray, float]:
        """
        Alias for compute_guidance (compatibility)
        """
        if target_vel is None:
            target_vel = np.array([0.0, 0.0, 0.0])
        
        return self.compute_guidance(drone_pos, target_pos, target_vel)