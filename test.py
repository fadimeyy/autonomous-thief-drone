"""
Coordinate System Test
======================
Test if drone moves in correct direction
"""

import airsim
import time
import numpy as np


def test_movements():
    """Test basic movements to verify coordinate system"""
    
    print("=" * 60)
    print("🧪 COORDINATE SYSTEM TEST")
    print("=" * 60)
    
    # Connect
    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)
    
    print("\n🚀 Taking off...")
    client.takeoffAsync().join()
    time.sleep(2)
    
    print("📍 Moving to altitude -3m...")
    client.moveToZAsync(-3, 2).join()
    time.sleep(2)
    
    # Get initial position
    state = client.getMultirotorState()
    pos = state.kinematics_estimated.position
    initial_pos = np.array([pos.x_val, pos.y_val, pos.z_val])
    
    print(f"\n📍 Initial position: [{initial_pos[0]:.1f}, {initial_pos[1]:.1f}, {initial_pos[2]:.1f}]")
    
    # Test 1: Move forward (positive X)
    print("\n🔵 TEST 1: Moving FORWARD (+X direction)")
    print("   Command: vx=2.0, vy=0.0, vz=0.0")
    client.moveByVelocityAsync(2.0, 0.0, 0.0, duration=3).join()
    time.sleep(1)
    
    state = client.getMultirotorState()
    pos = state.kinematics_estimated.position
    new_pos = np.array([pos.x_val, pos.y_val, pos.z_val])
    delta = new_pos - initial_pos
    
    print(f"   New position: [{new_pos[0]:.1f}, {new_pos[1]:.1f}, {new_pos[2]:.1f}]")
    print(f"   Delta: [{delta[0]:.1f}, {delta[1]:.1f}, {delta[2]:.1f}]")
    print(f"   ✅ Should have moved in +X (forward)")
    
    # Hover
    client.moveByVelocityAsync(0, 0, 0, duration=2).join()
    time.sleep(2)
    initial_pos = new_pos
    
    # Test 2: Move right (positive Y)
    print("\n🔵 TEST 2: Moving RIGHT (+Y direction)")
    print("   Command: vx=0.0, vy=2.0, vz=0.0")
    client.moveByVelocityAsync(0.0, 2.0, 0.0, duration=3).join()
    time.sleep(1)
    
    state = client.getMultirotorState()
    pos = state.kinematics_estimated.position
    new_pos = np.array([pos.x_val, pos.y_val, pos.z_val])
    delta = new_pos - initial_pos
    
    print(f"   New position: [{new_pos[0]:.1f}, {new_pos[1]:.1f}, {new_pos[2]:.1f}]")
    print(f"   Delta: [{delta[0]:.1f}, {delta[1]:.1f}, {delta[2]:.1f}]")
    print(f"   ✅ Should have moved in +Y (right)")
    
    # Test 3: Check camera direction
    print("\n🔵 TEST 3: Checking camera orientation")
    
    # Get images
    responses = client.simGetImages([
        airsim.ImageRequest("front_center", airsim.ImageType.Scene, False, False)
    ])
    
    if responses:
        print("   ✅ Camera 'front_center' is working")
        print("   ℹ️  Camera should be looking in +X direction (forward)")
    
    # Land
    print("\n🛬 Landing...")
    client.landAsync().join()
    client.armDisarm(False)
    client.enableApiControl(False)
    
    print("\n" + "=" * 60)
    print("✅ TEST COMPLETE")
    print("=" * 60)
    print("\nINTERPRETATION:")
    print("- If TEST 1 moved forward: Coordinate system is correct")
    print("- If TEST 1 moved backward: Need to flip direction")
    print("- If TEST 2 moved right: Y axis is correct")
    print("- If TEST 2 moved left: Need to flip Y")
    print("=" * 60)


if __name__ == "__main__":
    test_movements()