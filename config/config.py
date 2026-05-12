"""
System Configuration - FAST & SMOOTH
=====================================
Optimal balance: Hızlı ama yine de smooth
"""

from dataclasses import dataclass

@dataclass
class SystemConfig:
    # YOLO Detection
    YOLO_MODEL: str = "yolov8n.pt"
    CONFIDENCE_THRESHOLD: float = 0.4
    
    # Camera
    IMAGE_WIDTH: int = 640
    IMAGE_HEIGHT: int = 480
    FOCAL_LENGTH: float = 320.0
    
    # Flight Parameters
    TARGET_ALTITUDE: float = -3.5
    
    # ✅ HIZLI Speed Settings (eski değerler gibi)
    CRUISE_SPEED: float = 2.5      # Normal speed
    MAX_SPEED: float = 4.0         # Max speed (eski: 2.8, şimdi daha hızlı)
    MIN_SPEED: float = 1.5         # Minimum speed
    
    # Pursuit Parameters
    LOOKAHEAD_DISTANCE: float = 3.5
    
    # ✅ BALANCED Control Gains (daha hızlı tepki)
    YAW_GAIN: float = 1.2          # Faster yaw response
    MAX_YAW_RATE: float = 0.8      # Faster turns
    
    ALTITUDE_KP: float = 0.7       # Faster altitude
    MAX_VZ: float = 0.35           # Faster vertical
    
    # Tracking Parameters
    MAX_TRACKING_DISTANCE: float = 120.0
    MAX_LOST_FRAMES: int = 45
    MIN_SPEED_THRESHOLD: float = 1.4
    MIN_TRACK_HITS: int = 3
    
    # Obstacle Detection
    SAFE_DISTANCE: float = 5.5
    EMERGENCY_DISTANCE: float = 2.8
    SIDE_CHECK_DISTANCE: float = 4.5

CONFIG = SystemConfig()