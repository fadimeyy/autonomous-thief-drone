"""
Fast Thief Tracking System
===========================
✅ Hızlı hareket + Smooth control + Obstacle avoidance
"""

import airsim
import time
import cv2
import numpy as np
from typing import Optional

from perception.yolo_detector import PerceptionModule
from tracking.tracker import TrackingModule
from depth.depth_module import DepthModule
from thief.thief_selector import ThiefSelector
from guidance.pure_pursuit import PurePursuitGuidance
from control.flight_controller import FlightController
from exploration.explorer import ExplorationController
from config.config import CONFIG


class ProfessionalDroneSystem:
    """Fast drone system with smooth control"""
    
    def __init__(self):
        print("=" * 60)
        print("🚁 FAST THIEF TRACKING SYSTEM")
        print("=" * 60)
        
        # Initialize AirSim
        print("\n📡 Connecting to AirSim...")
        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)
        print("✅ Connected!")
        
        # Initialize modules
        print("\n🔧 Initializing modules...")
        self.perception = PerceptionModule()
        self.tracking = TrackingModule()
        self.depth = DepthModule(self.client, use_midas=True)
        self.selector = ThiefSelector(self.depth)
        self.guidance = PurePursuitGuidance()
        self.control = FlightController(self.client)
        self.exploration = ExplorationController(self.client, self.control, self.depth)
        print("✅ All modules ready!")
        
        # State variables
        self.mode = "EXPLORE"
        self.target_id = None
        self.last_distance = 0.0
        
        # Lost target recovery
        self.lost_target_timer = 0
        self.max_lost_time = 90
        self.last_known_position = None
        self.last_known_velocity = None
        
        # ✅ FAST CONTROL - minimal command delay
        self.last_command_time = 0
        self.command_interval = 0.1  # ✅ 10 Hz - çok daha hızlı!
        
        # Obstacle check counter
        self.obstacle_check_counter = 0
        
        print("\n✅ System ready!")
        print("=" * 60)
    
    def init_flight(self):
        """Initialize flight"""
        print("\n🚀 FLIGHT INITIALIZATION")
        print("-" * 60)
        
        print("📍 Taking off...")
        self.client.takeoffAsync().join()
        time.sleep(1)
        
        print(f"📍 Climbing to {-CONFIG.TARGET_ALTITUDE}m...")
        self.client.moveToZAsync(CONFIG.TARGET_ALTITUDE, 2.5).join()
        time.sleep(1.5)
        
        print("📍 Moving to start position...")
        self.client.moveByVelocityAsync(2.5, 0.0, 0.0, 3).join()
        time.sleep(1.0)
        
        print("✅ Flight ready!")
        print("-" * 60)
    
    def get_frame(self) -> Optional[np.ndarray]:
        """Get camera frame"""
        try:
            responses = self.client.simGetImages([
                airsim.ImageRequest("front_center", airsim.ImageType.Scene, False, False)
            ])
            
            if responses:
                response = responses[0]
                img_1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
                img = img_1d.reshape(response.height, response.width, 3)
                return img
        
        except Exception as e:
            print(f"❌ Frame error: {e}")
        
        return None
    
    def check_obstacles_in_track_mode(self) -> dict:
        """Check obstacles (MiDaS based)"""
        depth = self.depth.get_depth_map()
        
        if depth is None:
            return {'clear': True, 'ahead_dist': 100.0, 'emergency': False}
        
        h, w = depth.shape
        center_top = h // 4
        center_bottom = 3 * h // 4
        center_left = w // 3
        center_right = 2 * w // 3
        
        center = depth[center_top:center_bottom, center_left:center_right]
        valid_center = center[(center > 0.1) & (center < 50)]
        
        if len(valid_center) > 10:
            ahead_dist = float(np.percentile(valid_center, 20))
        else:
            ahead_dist = 100.0
        
        return {
            'clear': ahead_dist > CONFIG.SAFE_DISTANCE,
            'ahead_dist': ahead_dist,
            'emergency': ahead_dist < CONFIG.EMERGENCY_DISTANCE
        }
    
    def handle_explore_mode(self, frame_count: int):
        """Exploration mode"""
        self.exploration.explore()
    
    def handle_track_mode(self, tracks, timestamp, frame_count):
        """
        ✅ FAST TRACKING with occasional obstacle checks
        """
        current_time = time.time()
        
        # ✅ FAST command rate (10 Hz)
        if current_time - self.last_command_time < self.command_interval:
            return
        
        target_track = self.tracking.get_track(self.target_id)
        
        if target_track is None or not target_track.is_active():
            # Target lost
            self.lost_target_timer += 1
            
            if self.lost_target_timer < self.max_lost_time:
                if self.lost_target_timer == 1:
                    print("🔍 Target lost - searching...")
                
                if self.lost_target_timer % 30 == 0:
                    print(f"  Searching... ({self.lost_target_timer // 30}s)")
                
                # Keep moving forward
                self.control.execute_command(
                    np.array([1.0, 0.0, 0.0]),
                    CONFIG.CRUISE_SPEED,
                    CONFIG.TARGET_ALTITUDE,
                    duration=1.5
                )
                self.last_command_time = current_time
            
            else:
                print("❌ Target lost - resuming patrol")
                self.mode = "EXPLORE"
                self.target_id = None
                self.lost_target_timer = 0
            
            return
        
        # ✅ TARGET FOUND
        self.lost_target_timer = 0
        
        # ✅ Check obstacles every 10 commands (not every command - faster)
        self.obstacle_check_counter += 1
        check_obstacles = (self.obstacle_check_counter % 10 == 0)
        
        if check_obstacles:
            obstacles = self.check_obstacles_in_track_mode()
            
            # EMERGENCY
            if obstacles['emergency']:
                print(f"🚨 EMERGENCY! {obstacles['ahead_dist']:.1f}m")
                self.control.execute_command(
                    np.array([-1.0, 0.3, 0.0]),
                    CONFIG.MIN_SPEED * 1.2,
                    CONFIG.TARGET_ALTITUDE,
                    duration=2.0
                )
                self.last_command_time = current_time
                return
        
        # ✅ Get target position
        cx, cy = target_track.center
        
        depth_map = self.depth.get_depth_map()
        if depth_map is None:
            return
        
        cx_int, cy_int = int(cx), int(cy)
        if not (0 <= cy_int < depth_map.shape[0] and 0 <= cx_int < depth_map.shape[1]):
            return
        
        d = depth_map[cy_int, cy_int]
        if not (0.5 < d < 40):
            return
        
        # ✅ Calculate world position
        try:
            target_world = self.depth.pixel_to_world((cx, cy), d)
            pos, _, _ = self.control.get_drone_state()
            
            self.last_distance = np.linalg.norm(target_world[:2] - pos[:2])
            self.last_known_position = target_world.copy()
            
            # Target velocity
            target_vel_scalar = target_track.get_world_velocity()
            if len(target_track.world_positions) >= 2:
                vel_direction = target_track.world_positions[-1] - target_track.world_positions[-2]
                vel_norm = np.linalg.norm(vel_direction)
                if vel_norm > 0.01:
                    vel_direction = vel_direction / vel_norm
                    target_vel = vel_direction * target_vel_scalar
                else:
                    target_vel = np.array([0.0, 0.0, 0.0])
            else:
                target_vel = np.array([0.0, 0.0, 0.0])
            
            self.last_known_velocity = target_vel
            
        except Exception as e:
            print(f"⚠️ Position error: {e}")
            return
        
        # ✅ Compute guidance
        direction, speed = self.guidance.compute_guidance(
            pos, target_world, target_vel
        )
        
        # ✅ Occasional obstacle avoidance
        if check_obstacles and not obstacles['clear']:
            print(f"⚠️ Obstacle {obstacles['ahead_dist']:.1f}m - maneuvering")
            direction[1] += 0.4 if np.random.random() > 0.5 else -0.4
            direction[0] = max(direction[0], 0.3)
            norm = np.linalg.norm(direction)
            if norm > 0.01:
                direction = direction / norm
            speed = min(speed, CONFIG.CRUISE_SPEED)
        
        # ✅ Forward bias
        direction[0] = max(direction[0], 0.4)
        direction[2] = 0.0
        
        # Normalize
        norm = np.linalg.norm(direction)
        if norm > 0.01:
            direction = direction / norm
        
        # ✅ DEBUG
        if frame_count % 90 == 0:
            print(f"\n🎯 TRACKING: {self.last_distance:.1f}m, {speed:.2f}m/s\n")
        
        # ✅ FAST command
        self.control.execute_command(
            direction,
            speed,
            CONFIG.TARGET_ALTITUDE,
            duration=1.5  # ✅ Shorter for faster response
        )
        
        self.last_command_time = current_time
    
    def run(self):
        """Main loop"""
        self.init_flight()
        
        print("\n🎯 MISSION START")
        print("=" * 60)
        
        frame_count = 0
        fps_start_time = time.time()
        fps_counter = 0
        current_fps = 0
        
        try:
            while True:
                frame = self.get_frame()
                if frame is None:
                    time.sleep(0.03)
                    continue
                
                frame_count += 1
                fps_counter += 1
                current_time = time.time()
                
                # FPS
                if current_time - fps_start_time >= 1.0:
                    current_fps = fps_counter
                    fps_counter = 0
                    fps_start_time = current_time
                
                # Detection every 3 frames
                if frame_count % 3 == 0:
                    detections = self.perception.detect(frame)
                    tracks = self.tracking.update(detections, current_time)
                    self.selector.update_velocities(tracks, current_time)
                    thief_id = self.selector.select_thief(tracks)
                else:
                    tracks = [t for t in self.tracking.tracks.values() if t.is_active()]
                    thief_id = self.target_id
                
                # Mode management
                if thief_id is not None:
                    if self.mode != "TRACK":
                        print("\n" + "=" * 60)
                        print(f"🚨 THIEF DETECTED - ID {thief_id}")
                        print("=" * 60)
                        self.mode = "TRACK"
                        self.target_id = thief_id
                        self.lost_target_timer = 0
                    
                    self.handle_track_mode(tracks, current_time, frame_count)
                
                else:
                    if self.mode == "TRACK":
                        self.handle_track_mode(tracks, current_time, frame_count)
                    else:
                        self.handle_explore_mode(frame_count)
                
                # Visualize
                vis = self.visualize(frame, tracks, thief_id, current_fps)
                cv2.imshow("Fast Thief Tracker", vis)
                
                if cv2.waitKey(1) == 27:
                    print("\n⏸️ Stopped")
                    break
                
                time.sleep(0.01)  # Fast loop
        
        except KeyboardInterrupt:
            print("\n⏸️ Interrupted")
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.shutdown()
    
    def visualize(self, frame, tracks, thief_id, fps):
        """Visualization"""
        vis = frame.copy()
        h, w = vis.shape[:2]
        
        active_tracks = [t for t in tracks if t.is_active() and t.lost_frames < 10]
        
        for track in active_tracks:
            lead_time = 0.3 if track.id == thief_id else 0.2
            x1, y1, x2, y2 = track.get_predicted_bbox(lead_time)
            
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))
            
            if track.id == thief_id:
                color = (0, 0, 255)
                thickness = 3
                label = f"🎯 THIEF #{track.id}"
            else:
                color = (0, 255, 0)
                thickness = 2
                label = f"#{track.id}"
            
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(vis, label, (x1 + 2, y1 - 6),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            if track.id == thief_id:
                vel = track.get_world_velocity()
                cv2.putText(vis, f"{vel:.2f}m/s", (x1 + 2, y2 + 18),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 2)
        
        # HUD
        mode_color = (0, 0, 255) if self.mode == "TRACK" else (0, 255, 0)
        cv2.putText(vis, f"{self.mode} | FPS:{fps}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)
        
        if self.mode == "TRACK" and self.last_distance > 0:
            cv2.putText(vis, f"Dist: {self.last_distance:.1f}m", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Status bar
        status_bg = np.zeros((40, w, 3), dtype=np.uint8)
        status_bg[:] = (40, 40, 40)
        
        if self.mode == "TRACK":
            status_text = f"FAST TRACKING #{self.target_id} 🚀"
            status_color = (0, 255, 255)
        else:
            status_text = "FAST PATROL MODE 🔍"
            status_color = (0, 255, 0)
        
        cv2.putText(status_bg, status_text, (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        
        vis = np.vstack([vis, status_bg])
        return vis
    
    def shutdown(self):
        """Shutdown"""
        print("\n" + "=" * 60)
        print("🛑 SHUTTING DOWN")
        print("=" * 60)
        
        cv2.destroyAllWindows()
        
        try:
            print("🛬 Landing...")
            self.client.landAsync().join()
            print("✅ Landed")
        except Exception as e:
            print(f"⚠️ Landing error: {e}")
        
        try:
            self.client.armDisarm(False)
            self.client.enableApiControl(False)
            print("✅ Disarmed")
        except Exception as e:
            print(f"⚠️ Error: {e}")
        
        print("✅ Done")
        print("=" * 60)


if __name__ == "__main__":
    system = ProfessionalDroneSystem()
    system.run()