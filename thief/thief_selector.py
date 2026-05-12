"""
Improved Thief Selector
=======================
Better velocity tracking and selection
"""

from config.config import CONFIG
import numpy as np
from collections import deque


class ThiefSelector:
    """Select the fastest moving person as thief"""
    
    def __init__(self, depth_module):
        self.depth = depth_module
        self.debug_counter = 0
        self.last_selection_time = 0
        
        # Track velocity history per track ID
        self.velocity_history = {}  # track_id -> deque of velocities
        
    def update_velocities(self, tracks, timestamp):
        """
        Update world-space velocities with better filtering
        """
        depth_map = self.depth.get_depth_map()
        if depth_map is None:
            return
        
        for track in tracks:
            cx, cy = map(int, track.center)
            
            # Bounds check
            if not (0 <= cy < depth_map.shape[0] and 0 <= cx < depth_map.shape[1]):
                continue
            
            d = depth_map[cy, cx]
            
            # Valid depth check
            if not (0.5 < d < 40):  # ✅ Reasonable depth range
                continue
            
            try:
                # Convert to world position
                world_pos = self.depth.pixel_to_world((cx, cy), d)
                track.update_world_position(world_pos, timestamp)
                
                # ✅ Track velocity history
                if track.id not in self.velocity_history:
                    self.velocity_history[track.id] = deque(maxlen=10)
                
                vel = track.get_world_velocity()
                if 0.1 < vel < 8.0:  # ✅ Reasonable velocity range
                    self.velocity_history[track.id].append(vel)
                
            except Exception as e:
                if self.debug_counter % 100 == 0:
                    print(f"⚠️ Velocity update error for track {track.id}: {e}")
    
    def get_smoothed_velocity(self, track_id: int) -> float:
        """
        Get smoothed velocity from history
        Uses median to filter outliers
        """
        if track_id not in self.velocity_history:
            return 0.0
        
        history = list(self.velocity_history[track_id])
        
        if len(history) < 2:
            return 0.0
        
        # ✅ Use median - robust to outliers
        return float(np.median(history))
    
    def select_thief(self, tracks):
        """
        Select thief based on consistent movement
        
        Strategy:
        1. Filter tracks with enough observations
        2. Get smoothed velocities
        3. Select fastest one above threshold
        """
        self.debug_counter += 1
        
        # ✅ RELAXED FILTER - only need 3 hits
        candidates = [
            t for t in tracks 
            if t.hits >= CONFIG.MIN_TRACK_HITS and t.is_active()
        ]
        
        if not candidates:
            return None
        
        # Get smoothed velocities
        velocities = []
        for track in candidates:
            vel = self.get_smoothed_velocity(track.id)
            
            # Fallback to track's own velocity if no history
            if vel < 0.01:
                vel = track.get_world_velocity()
            
            velocities.append((track.id, vel, track.hits))
        
        # ✅ Debug output every 3 seconds
        if self.debug_counter % 90 == 0:
            print("\n📊 Track Velocities:")
            for tid, vel, hits in sorted(velocities, key=lambda x: x[1], reverse=True):
                status = "✅ FAST" if vel > CONFIG.MIN_SPEED_THRESHOLD else "❌ slow"
                print(f"  {status} Track #{tid}: {vel:.3f} m/s ({vel*3.6:.1f} km/h) - {hits} hits")
        
        # ✅ Filter by LOWER threshold
        fast_tracks = [
            (tid, vel, hits) for tid, vel, hits in velocities
            if vel > CONFIG.MIN_SPEED_THRESHOLD
        ]
        
        if not fast_tracks:
            # No one moving fast enough
            if self.debug_counter % 90 == 0:
                print("  ⚠️ No fast-moving targets detected")
            return None
        
        # ✅ Select FASTEST
        thief_id, thief_vel, thief_hits = max(fast_tracks, key=lambda x: x[1])
        
        # Only announce if this is a new selection or periodic update
        import time
        current_time = time.time()
        if current_time - self.last_selection_time > 3.0:
            print(f"\n🎯 THIEF SELECTED: Track #{thief_id}")
            print(f"   Speed: {thief_vel:.3f} m/s ({thief_vel*3.6:.1f} km/h)")
            print(f"   Confidence: {thief_hits} hits")
            self.last_selection_time = current_time
        
        return thief_id
    
    def reset_history(self, track_id: int):
        """Clear velocity history for a track"""
        if track_id in self.velocity_history:
            del self.velocity_history[track_id]