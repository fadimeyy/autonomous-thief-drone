"""
MiDaS Depth Module - FIXED COORDINATES
=====================================
Corrected pixel-to-world transformation for AirSim
"""

import airsim
import numpy as np
import cv2
import torch
from typing import Optional, Tuple


class DepthModule:
    """Hybrid depth estimation with MiDaS"""
    
    def __init__(self, client: airsim.MultirotorClient, use_midas: bool = True):
        self.client = client
        self.use_midas = use_midas
        
        if use_midas:
            print("🔍 Loading MiDaS model...")
            try:
                self.midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
                self.midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
                self.transform = self.midas_transforms.small_transform
                
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.midas.to(self.device)
                self.midas.eval()
                
                print(f"✅ MiDaS loaded on {self.device}")
            except Exception as e:
                print(f"⚠️ MiDaS failed, using AirSim depth: {e}")
                self.use_midas = False
        else:
            print("🔍 Using AirSim depth only")
    
    def get_rgb_frame(self) -> Optional[np.ndarray]:
        """Get RGB frame for MiDaS"""
        try:
            responses = self.client.simGetImages([
                airsim.ImageRequest("front_center", airsim.ImageType.Scene, False, False)
            ])
            
            if responses:
                response = responses[0]
                img_1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
                img_rgb = img_1d.reshape(response.height, response.width, 3)
                return cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB)
        except:
            pass
        return None
    
    def get_airsim_depth(self) -> Optional[np.ndarray]:
        """Get AirSim depth map"""
        try:
            responses = self.client.simGetImages([
                airsim.ImageRequest("front_center", airsim.ImageType.DepthPerspective, True, False)
            ])
            if responses:
                depth = np.array(responses[0].image_data_float, dtype=np.float32)
                depth = depth.reshape(responses[0].height, responses[0].width)
                return np.nan_to_num(depth, nan=100.0, posinf=100.0)
        except:
            pass
        return None
    
    def get_midas_depth(self, rgb_frame: np.ndarray) -> Optional[np.ndarray]:
        """Get MiDaS depth prediction"""
        if not self.use_midas:
            return None
        
        try:
            input_batch = self.transform(rgb_frame).to(self.device)
            
            with torch.no_grad():
                prediction = self.midas(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=rgb_frame.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
            
            depth = prediction.cpu().numpy()
            depth = 1.0 / (depth + 1e-6)
            depth = np.clip(depth * 10.0, 0.1, 50.0)
            
            return depth
            
        except Exception as e:
            print(f"⚠️ MiDaS prediction error: {e}")
            return None
    
    def get_depth_map(self) -> Optional[np.ndarray]:
        """Get best available depth map"""
        if self.use_midas:
            rgb = self.get_rgb_frame()
            if rgb is not None:
                midas_depth = self.get_midas_depth(rgb)
                if midas_depth is not None:
                    return midas_depth
        
        return self.get_airsim_depth()
    
    def get_hybrid_depth(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Get both MiDaS and AirSim depth"""
        midas_depth = None
        airsim_depth = self.get_airsim_depth()
        
        if self.use_midas:
            rgb = self.get_rgb_frame()
            if rgb is not None:
                midas_depth = self.get_midas_depth(rgb)
        
        return midas_depth, airsim_depth
    
    def pixel_to_world(self, pixel: tuple, depth: float) -> np.ndarray:
        """
        ✅ FIXED: Convert pixel + depth to world coordinates
        
        AirSim uses NED coordinate system:
        - X: Forward (North)
        - Y: Right (East)
        - Z: Down (negative is up)
        
        Camera coordinates:
        - Right (u): camera X
        - Down (v): camera Y
        - Forward: camera Z (depth)
        """
        from config.config import CONFIG
        
        try:
            # Get drone state
            state = self.client.getMultirotorState()
            pos = state.kinematics_estimated.position
            orientation = state.kinematics_estimated.orientation
            
            # Drone position in world
            drone_x = pos.x_val
            drone_y = pos.y_val
            drone_z = pos.z_val
            
            # Quaternion to rotation matrix
            qw = orientation.w_val
            qx = orientation.x_val
            qy = orientation.y_val
            qz = orientation.z_val
            
            # Rotation matrix (quaternion to matrix)
            R = np.array([
                [1-2*(qy**2+qz**2), 2*(qx*qy-qw*qz), 2*(qx*qz+qw*qy)],
                [2*(qx*qy+qw*qz), 1-2*(qx**2+qz**2), 2*(qy*qz-qw*qx)],
                [2*(qx*qz-qw*qy), 2*(qy*qz+qw*qx), 1-2*(qx**2+qy**2)]
            ])
            
            # ✅ Camera intrinsics
            cx = CONFIG.IMAGE_WIDTH / 2
            cy = CONFIG.IMAGE_HEIGHT / 2
            fx = CONFIG.FOCAL_LENGTH
            fy = CONFIG.FOCAL_LENGTH
            
            # ✅ Pixel coordinates
            px, py = pixel
            
            # ✅ CORRECT: Convert pixel to camera coordinates (NED camera frame)
            # Camera frame: X=right, Y=down, Z=forward
            cam_x = (px - cx) * depth / fx  # Right
            cam_y = (py - cy) * depth / fy  # Down
            cam_z = depth                    # Forward
            
            # ✅ Camera point in camera frame
            cam_point = np.array([cam_z, cam_x, cam_y])  # [Forward, Right, Down] = [X, Y, Z]
            
            # ✅ Transform to world frame
            world_point = R @ cam_point + np.array([drone_x, drone_y, drone_z])
            
            return world_point
            
        except Exception as e:
            print(f"⚠️ pixel_to_world error: {e}")
            return np.array([0, 0, 0])