"""
Safe Exploration Controller
===========================
Conservative obstacle avoidance with slow, steady movement
"""

import airsim
import numpy as np
from typing import Optional, Dict
import time
from collections import deque


class ExplorationController:
    """Safe and steady exploration"""
    
    def __init__(self, client: airsim.MultirotorClient, flight_controller, depth_module):
        self.client = client
        self.flight_controller = flight_controller
        self.depth_module = depth_module
        
        self.last_command_time = 0
        self.command_interval = 2.0  # ✅ SLOW updates - 2 saniye
        
        self.current_direction = 0.0  # Radyan cinsinden yön
        self.turn_counter = 0
        
        self.last_positions = deque(maxlen=40)
        self.stuck_counter = 0
        self.warmup_frames = 0
        
        print("🛡️ Safe Exploration Active")
    
    def check_obstacles(self) -> Dict:
        """
        Conservative obstacle detection
        Returns safe distances all around
        """
        depth = self.depth_module.get_depth_map()
        
        if depth is None:
            return {
                'ahead': False,
                'ahead_dist': 100.0,
                'left_dist': 100.0,
                'right_dist': 100.0,
                'emergency': False
            }
        
        h, w = depth.shape
        
        # ✅ LARGE CENTER REGION - detect obstacles early
        center_top = h // 4
        center_bottom = 3 * h // 4
        center_left = w // 3
        center_right = 2 * w // 3
        
        center = depth[center_top:center_bottom, center_left:center_right]
        valid_center = center[(center > 0.1) & (center < 50)]
        
        if len(valid_center) > 10:
            # ✅ Use 20th percentile - more conservative
            center_dist = float(np.percentile(valid_center, 20))
        else:
            center_dist = 100.0
        
        # Left and right checks
        left = depth[center_top:center_bottom, :w//3]
        valid_left = left[(left > 0.1) & (left < 50)]
        left_dist = float(np.percentile(valid_left, 20)) if len(valid_left) > 10 else 100.0
        
        right = depth[center_top:center_bottom, 2*w//3:]
        valid_right = right[(right > 0.1) & (right < 50)]
        right_dist = float(np.percentile(valid_right, 20)) if len(valid_right) > 10 else 100.0
        
        from config.config import CONFIG
        
        return {
            'ahead': center_dist < CONFIG.SAFE_DISTANCE,
            'ahead_dist': center_dist,
            'left_dist': left_dist,
            'right_dist': right_dist,
            'emergency': center_dist < CONFIG.EMERGENCY_DISTANCE,
            'left_clear': left_dist > CONFIG.SIDE_CHECK_DISTANCE,
            'right_clear': right_dist > CONFIG.SIDE_CHECK_DISTANCE
        }
    
    def is_stuck(self) -> bool:
        """Check if drone is stuck in place"""
        self.warmup_frames += 1
        if self.warmup_frames < 60:  # ✅ Long warmup
            return False
        
        try:
            state = self.client.getMultirotorState()
            pos = state.kinematics_estimated.position
            current_pos = np.array([pos.x_val, pos.y_val])
            
            self.last_positions.append(current_pos)
            
            if len(self.last_positions) >= 40:
                # ✅ Check movement over 40 frames
                movement = np.linalg.norm(
                    self.last_positions[-1] - self.last_positions[0]
                )
                
                if movement < 2.0:  # ✅ Less than 2m in 40 frames
                    self.stuck_counter += 1
                    if self.stuck_counter > 10:
                        print(f"⚠️ Stuck detected! Movement: {movement:.2f}m")
                        return True
                else:
                    self.stuck_counter = 0
        except Exception as e:
            print(f"❌ Stuck check error: {e}")
        
        return False
    
    def unstuck_maneuver(self):
        """Simple backup and turn"""
        from config.config import CONFIG
        
        print("🔄 Unstucking...")
        
        # 1. Back up slowly
        self.flight_controller.execute_command(
            np.array([-1.0, 0.0, 0.0]),  # Backward
            1.0,  # Slow speed
            CONFIG.TARGET_ALTITUDE,
            duration=2.0
        )
        time.sleep(2.5)
        
        # 2. Turn 90 degrees
        self.current_direction += np.pi / 2
        
        # 3. Clear stuck detection
        self.stuck_counter = 0
        self.last_positions.clear()
        self.warmup_frames = 0
        
        print("✅ Unstuck complete")
    
    def explore(self):
        """
        Conservative exploration strategy:
        1. Move forward slowly if clear
        2. Turn away from obstacles
        3. Avoid getting stuck
        """
        current_time = time.time()
        
        # ✅ Check if stuck
        if self.is_stuck():
            self.unstuck_maneuver()
            return
        
        # ✅ Wait for command interval
        if current_time - self.last_command_time < self.command_interval:
            return
        
        from config.config import CONFIG
        
        obstacles = self.check_obstacles()
        
        # ✅ EMERGENCY - back up immediately
        if obstacles['emergency']:
            print(f"🚨 EMERGENCY! Distance: {obstacles['ahead_dist']:.1f}m")
            self.flight_controller.execute_command(
                np.array([-1.0, 0.0, 0.0]),
                1.2,
                CONFIG.TARGET_ALTITUDE,
                duration=1.5
            )
            self.last_command_time = current_time
            return
        
        # ✅ SIMPLE DECISION LOGIC
        if obstacles['ahead']:
            # Obstacle ahead - turn to clearer side
            print(f"⚠️ Obstacle ahead: {obstacles['ahead_dist']:.1f}m")
            
            if obstacles['left_dist'] > obstacles['right_dist']:
                # Turn left
                self.current_direction -= np.pi / 6  # 30 degrees left
                print("  → Turning LEFT")
            else:
                # Turn right
                self.current_direction += np.pi / 6  # 30 degrees right
                print("  → Turning RIGHT")
            
            self.turn_counter += 1
        
        else:
            # ✅ CLEAR PATH - gentle forward movement with slow turns
            self.turn_counter = 0
            
            # Slight spiral for coverage
            if np.random.random() < 0.3:  # 30% chance to adjust
                self.current_direction += np.random.uniform(-0.1, 0.1)
        
        # ✅ Compute direction vector
        direction = np.array([
            np.cos(self.current_direction),
            np.sin(self.current_direction),
            0.0
        ])
        
        direction = direction / np.linalg.norm(direction)
        
        # ✅ SLOW & STEADY speed
        speed = CONFIG.CRUISE_SPEED
        
        # Send command
        self.flight_controller.execute_command(
            direction,
            speed,
            CONFIG.TARGET_ALTITUDE,
            duration=3.0  # ✅ Long duration for smooth movement
        )
        
        self.last_command_time = current_time
        
        # Debug info (every 5 commands)
        if int(current_time) % 10 == 0:
            print(f"🔍 Exploring - Dir: {np.degrees(self.current_direction):.0f}°, "
                  f"Ahead: {obstacles['ahead_dist']:.1f}m")