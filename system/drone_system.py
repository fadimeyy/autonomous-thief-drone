import airsim, time, cv2
from perception.yolo_detector import PerceptionModule
from tracking.tracker import TrackingModule
from depth.depth_module import DepthModule
from thief.thief_selector import ThiefSelector
from guidance.pure_pursuit import PurePursuitGuidance
from control.flight_controller import FlightController
from exploration.explorer import ExplorationController
from config.config import CONFIG
from typing import Optional
import numpy as np

class ProfessionalDroneSystem:
    def __init__(self):
        print("🚁 Initializing Thief Tracking System...")
        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)

        self.perception = PerceptionModule()
        self.tracking = TrackingModule()
        self.depth = DepthModule(self.client, use_midas=True)
        self.selector = ThiefSelector(self.depth)
        self.guidance = PurePursuitGuidance()
        self.control = FlightController(self.client)
        self.exploration = ExplorationController(self.client, self.control, self.depth)

        self.mode = "EXPLORE"
        self.target_id = None
        self.last_distance = 0.0
        
        self.lost_target_timer = 0
        self.last_known_position = None
        self.last_known_velocity = None
        
        print("✅ System ready!")

    def init_flight(self):
        print("🚀 Taking off...")
        self.client.takeoffAsync().join()
        
        print(f"📍 Climbing to {-CONFIG.TARGET_ALTITUDE}m...")
        self.client.moveToZAsync(CONFIG.TARGET_ALTITUDE, 3).join()
        time.sleep(1)
        
        print("🚁 Moving to start position...")
        self.client.moveByVelocityAsync(3.0, 0.0, 0.0, 4).join()
        time.sleep(0.5)
        
        print("✅ Ready!")

    def get_frame(self) -> Optional[np.ndarray]:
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

    def run(self):
        self.init_flight()
        print("🎯 Mission started!")
        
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
                t = time.time()
                
                if t - fps_start_time >= 1.0:
                    current_fps = fps_counter
                    fps_counter = 0
                    fps_start_time = t

                # 🔥 Detection every 3 frames - balanced
                if frame_count % 3 == 0:
                    dets = self.perception.detect(frame)
                    tracks = self.tracking.update(dets, t)
                    self.selector.update_velocities(tracks, t)
                    thief = self.selector.select_thief(tracks)
                else:
                    tracks = [t for t in self.tracking.tracks.values() if t.is_active()]
                    thief = self.target_id

                if thief is not None:
                    if self.mode != "TRACK":
                        print(f"🚨 THIEF DETECTED: ID={thief}")
                        self.mode = "TRACK"
                        self.target_id = thief
                        self.lost_target_timer = 0
                    
                    tr = self.tracking.get_track(thief)
                    if tr:
                        depth = self.depth.get_depth_map()
                        
                        if depth is not None:
                            cx, cy = map(int, tr.center)
                            
                            if 0 <= cy < depth.shape[0] and 0 <= cx < depth.shape[1]:
                                d = depth[cy, cx]
                                
                                if 0.1 < d < 50:
                                    target_world = self.depth.pixel_to_world((cx, cy), d)
                                    pos, _, _ = self.control.get_drone_state()
                                    
                                    self.last_distance = np.linalg.norm(target_world - pos)
                                    self.last_known_position = target_world.copy()
                                    
                                    target_vel_scalar = tr.get_world_velocity()
                                    if len(tr.world_positions) >= 2:
                                        vel_direction = tr.world_positions[-1] - tr.world_positions[-2]
                                        vel_norm = np.linalg.norm(vel_direction)
                                        if vel_norm > 0.01:
                                            vel_direction = vel_direction / vel_norm
                                            target_vel = vel_direction * target_vel_scalar
                                        else:
                                            target_vel = np.array([0, 0, 0])
                                    else:
                                        target_vel = np.array([0, 0, 0])
                                    
                                    self.last_known_velocity = target_vel
                                    
                                    if frame_count % 30 == 0:
                                        print(f"📍 Tracking: {self.last_distance:.1f}m, {target_vel_scalar:.2f}m/s")
                                    
                                    direction, speed = self.guidance.compute_guidance(
                                        pos, target_world, target_vel
                                    )
                                    
                                    # 🔥 Simple forward bias
                                    direction[0] = max(direction[0], 0.4)
                                    direction[2] = 0.0
                                    direction = direction / np.linalg.norm(direction)
                                    
                                    self.control.execute_command(
                                        direction, speed, CONFIG.TARGET_ALTITUDE, duration=2.0
                                    )
                                    
                                    self.lost_target_timer = 0
                else:
                    if self.mode == "TRACK":
                        self.lost_target_timer += 1
                        
                        if self.lost_target_timer < 30:  # 1 second search
                            if self.last_known_position is not None and self.last_known_velocity is not None:
                                time_lost = self.lost_target_timer * 0.033
                                predicted_pos = self.last_known_position + self.last_known_velocity * time_lost
                                
                                pos, _, _ = self.control.get_drone_state()
                                direction = predicted_pos - pos
                                distance = np.linalg.norm(direction)
                                
                                if distance > 0.1:
                                    direction = direction / distance
                                    direction[0] = max(direction[0], 0.4)
                                    direction[2] = 0.0
                                    direction = direction / np.linalg.norm(direction)
                                    
                                    self.control.execute_command(
                                        direction, 2.5, CONFIG.TARGET_ALTITUDE, duration=1.5
                                    )
                                
                                if self.lost_target_timer == 1:
                                    print(f"🔍 Searching...")
                        else:
                            print("❌ Target lost - Resuming patrol")
                            self.mode = "EXPLORE"
                            self.target_id = None
                            self.last_distance = 0.0
                            self.lost_target_timer = 0
                            self.last_known_position = None
                            self.last_known_velocity = None
                    else:
                        self.exploration.explore()

                # 🔥 CLEAN VISUALIZATION
                vis = self.visualize_clean(frame, tracks, thief, current_fps)
                cv2.imshow("Thief Tracker", vis)
                
                if cv2.waitKey(1) == 27:
                    print("⏸️ Stopped")
                    break
                
                time.sleep(0.02)
        
        except KeyboardInterrupt:
            print("\n⏸️ Interrupted")
        except Exception as e:
            print(f"\n❌ Error: {e}")
        finally:
            self.shutdown()

    def visualize_clean(self, frame, tracks, thief_id, fps):
        """Clean simple visualization"""
        vis = frame.copy()
        h, w = vis.shape[:2]
        
        # Only show active tracks with recent hits
        active_tracks = [t for t in tracks if t.is_active() and t.lost_frames < 8]
        
        for track in active_tracks:
            # 🔥 Use predicted bbox
            pixel_speed = track.get_pixel_speed()
            lead_time = 0.4 if track.id == thief_id else 0.2
            
            x1, y1, x2, y2 = track.get_predicted_bbox(lead_time)
            
            # Clamp
            x1 = max(0, min(x1, w-1))
            y1 = max(0, min(y1, h-1))
            x2 = max(0, min(x2, w-1))
            y2 = max(0, min(y2, h-1))
            
            if track.id == thief_id:
                color = (0, 0, 255)  # RED
                thickness = 3
                label = f"THIEF #{track.id}"
            else:
                color = (0, 255, 0)  # GREEN
                thickness = 2
                label = f"#{track.id}"
            
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(vis, label, (x1+2, y1-4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Simple HUD
        mode_color = (0, 0, 255) if self.mode == "TRACK" else (0, 255, 0)
        cv2.putText(vis, f"{self.mode} | FPS:{fps}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_color, 2)
        
        if self.mode == "TRACK" and self.last_distance > 0:
            cv2.putText(vis, f"Distance: {self.last_distance:.1f}m", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return vis

    def shutdown(self):
        """Safe shutdown"""
        print("🛑 Shutting down...")
        cv2.destroyAllWindows()
        
        try:
            print("🛬 Landing...")
            self.client.landAsync().join()
        except Exception as e:
            print(f"⚠️ Landing error: {e}")
        
        try:
            self.client.armDisarm(False)
            self.client.enableApiControl(False)
        except Exception as e:
            print(f"⚠️ Shutdown error: {e}")
        
        print("✅ Done")