"""
Fast & Smooth Flight Controller
=================================
Optimal balance: Hızlı tepki ama smooth hareket
"""

import airsim
import numpy as np
from typing import Tuple
import time


class FlightController:
    """Fast but smooth flight controller"""
    
    def __init__(self, client: airsim.MultirotorClient):
        self.client = client
        self.prev_time = time.time()
        
        # ✅ BALANCED SMOOTHING (daha az, daha hızlı)
        self.last_velocity = np.array([0.0, 0.0, 0.0])
        self.last_direction = np.array([1.0, 0.0, 0.0])
        self.last_speed = 0.0
        
        # ✅ 65% old, 35% new - FAST but still smooth
        self.smoothing_factor = 0.65
        
        # ✅ Faster acceleration
        self.max_acceleration = 2.0  # m/s² (eski: 1.2)
    
    def get_drone_state(self) -> Tuple[np.ndarray, float, float]:
        """Get current drone state"""
        state = self.client.getMultirotorState()
        pos = state.kinematics_estimated.position
        orientation = state.kinematics_estimated.orientation
        
        position = np.array([pos.x_val, pos.y_val, pos.z_val])
        yaw = airsim.to_eularian_angles(orientation)[2]
        altitude = pos.z_val
        
        return position, yaw, altitude
    
    def compute_yaw_rate(self, current_yaw: float, direction: np.ndarray) -> float:
        """Compute yaw rate"""
        from config.config import CONFIG
        
        desired_yaw = np.arctan2(direction[1], direction[0])
        yaw_error = desired_yaw - current_yaw
        yaw_error = np.arctan2(np.sin(yaw_error), np.cos(yaw_error))
        
        yaw_rate = yaw_error * CONFIG.YAW_GAIN
        yaw_rate = np.clip(yaw_rate, -CONFIG.MAX_YAW_RATE, CONFIG.MAX_YAW_RATE)
        
        return yaw_rate
    
    def compute_altitude_velocity(self, current_alt: float, target_alt: float) -> float:
        """Compute altitude velocity"""
        from config.config import CONFIG
        
        error = target_alt - current_alt
        vz = error * CONFIG.ALTITUDE_KP
        vz = np.clip(vz, -CONFIG.MAX_VZ, CONFIG.MAX_VZ)
        
        return vz
    
    def smooth_velocity(
        self, 
        new_direction: np.ndarray, 
        new_speed: float
    ) -> Tuple[np.ndarray, float]:
        """
        LIGHT smoothing for fast response
        """
        # ✅ Light direction smoothing
        smoothed_dir = (
            self.smoothing_factor * self.last_direction +
            (1 - self.smoothing_factor) * new_direction
        )
        
        # Normalize
        norm = np.linalg.norm(smoothed_dir)
        if norm > 0.01:
            smoothed_dir = smoothed_dir / norm
        else:
            smoothed_dir = self.last_direction
        
        # ✅ Light speed smoothing with faster acceleration
        speed_diff = new_speed - self.last_speed
        max_speed_change = self.max_acceleration * 0.15  # ~0.3 m/s per step
        
        if abs(speed_diff) > max_speed_change:
            speed_diff = np.sign(speed_diff) * max_speed_change
        
        smoothed_speed = self.last_speed + speed_diff
        
        # Update history
        self.last_direction = smoothed_dir
        self.last_speed = smoothed_speed
        self.last_velocity = smoothed_dir * smoothed_speed
        
        return smoothed_dir, smoothed_speed
    
    def execute_command(
        self,
        direction: np.ndarray,
        speed: float,
        target_altitude: float,
        duration: float = 1.5  # ✅ SHORTER for faster response
    ):
        """
        Execute fast smooth flight command
        """
        from config.config import CONFIG
        
        # Clamp speed
        speed = np.clip(speed, CONFIG.MIN_SPEED, CONFIG.MAX_SPEED)
        
        # Apply light smoothing
        smoothed_direction, smoothed_speed = self.smooth_velocity(direction, speed)
        
        # Get current state
        position, current_yaw, current_alt = self.get_drone_state()
        
        # Compute control outputs
        v_xy = smoothed_direction[:2] * smoothed_speed
        yaw_rate = self.compute_yaw_rate(current_yaw, smoothed_direction)
        vz = self.compute_altitude_velocity(current_alt, target_altitude)
        
        # Send command
        try:
            self.client.moveByVelocityAsync(
                float(v_xy[0]),
                float(v_xy[1]),
                float(vz),
                duration=duration,
                yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=yaw_rate)
            )
        except Exception as e:
            print(f"❌ Command error: {e}")
    
    def hover(self, duration: float = 1.0):
        """Hover in place"""
        from config.config import CONFIG
        
        _, _, current_alt = self.get_drone_state()
        vz = self.compute_altitude_velocity(current_alt, CONFIG.TARGET_ALTITUDE)
        
        try:
            self.client.moveByVelocityAsync(0, 0, vz, duration)
        except Exception as e:
            print(f"❌ Hover error: {e}")