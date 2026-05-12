# AI-Powered Autonomous Thief Detection and Tracking System with UAV

This project presents an AI-powered autonomous thief detection and tracking system using an unmanned aerial vehicle (UAV) in a simulated environment. The system combines computer vision, object tracking, depth estimation, behavior analysis, and UAV control algorithms to detect people, identify suspicious movement patterns, and autonomously follow a selected target.

The project was developed and tested in the Microsoft AirSim simulation environment. It uses YOLOv8 for real-time human detection, a Kalman filter for multi-object tracking, a hybrid depth estimation approach, and a Pure Pursuit-based guidance strategy for target following.

---

## Project Overview

Traditional security systems usually rely on fixed cameras or human operators. These systems may be insufficient for monitoring large or dynamic environments. UAVs provide mobility, flexible viewpoints, and real-time monitoring capability. In this project, a drone is used as an autonomous security agent that can scan the environment, detect people, analyze their movement speed, and track a suspicious target.

The main idea of the system is based on speed-based anomaly detection. People moving faster than a predefined threshold are considered potential suspicious targets. Once such a target is detected, the drone switches from exploration mode to tracking mode and follows the target autonomously.

---

## Abstract

In this study, an autonomous thief detection and tracking system using an unmanned aerial vehicle was developed. The system was tested in the Microsoft AirSim simulation environment and integrates computer vision and deep learning techniques.

The system consists of three main operation modes: exploration mode, detection mode, and tracking mode. In exploration mode, the UAV scans the environment while avoiding obstacles. In detection mode, camera frames are processed using the YOLOv8 model to detect people. The movement speed of each detected person is calculated, and individuals moving above a predefined speed threshold are marked as potential suspicious targets. In tracking mode, the selected target is followed using a Pure Pursuit guidance algorithm and a body-frame control approach.

According to the experimental results, YOLOv8-based human detection was tested on 33 images and successfully detected humans in 27 cases. The model achieved an average confidence score of 64.7%, a Precision@0.5 value of 81.5%, and an average processing time of 70.67 ms, corresponding to approximately 14.1 FPS. In a 153-second video experiment, the system processed 3113 frames, detected 84 different people, and marked 62 of them as potential suspicious targets based on speed analysis. The Kalman filter-based tracking module provided stable tracking, with an average tracking duration of 133 frames and a maximum tracking duration of 314 frames.

The results show that the proposed system can perform real-time human detection, speed-based suspicious target selection, obstacle-aware exploration, and autonomous target tracking in a simulation environment.

---

## Key Features

- Real-time human detection using YOLOv8
- Multi-object tracking with Kalman filter
- Speed-based suspicious target selection
- Hybrid depth estimation using MiDaS and AirSim depth data
- Autonomous exploration mode
- Obstacle avoidance using depth information
- Pure Pursuit guidance algorithm
- Body-frame control for stable UAV movement
- Simulation-based testing in Microsoft AirSim

---

## System Architecture

The system is designed with a modular architecture. The main modules are:

1. **Detection Module**
   - Detects people in camera frames using YOLOv8.
   - Uses the person class from the COCO-pretrained model.
   - Processes frames with a defined confidence threshold.

2. **Tracking Module**
   - Tracks detected people across frames.
   - Uses a Kalman filter with position and velocity states.
   - Maintains object identities during short-term occlusions.

3. **Depth Estimation Module**
   - Uses a hybrid approach based on MiDaS and AirSim depth data.
   - Converts detected pixel locations into approximate 3D positions.

4. **Suspicious Target Selection Module**
   - Calculates the movement speed of detected people.
   - Selects the fastest person above the speed threshold as the potential thief.
   - Uses median filtering to reduce noisy speed estimations.

5. **Guidance and Control Module**
   - Uses Pure Pursuit guidance to follow the selected target.
   - Applies body-frame control to reduce coordinate transformation errors.
   - Adjusts UAV movement according to distance and target position.

6. **Exploration Module**
   - Activated when no target is detected.
   - Allows the UAV to scan the environment.
   - Performs obstacle avoidance using depth-based distance analysis.

---

## Technologies Used

- Python
- Microsoft AirSim
- Unreal Engine
- YOLOv8
- OpenCV
- PyTorch
- MiDaS
- NumPy
- Kalman Filter
- Pure Pursuit Algorithm

---

## Experimental Setup

The system was tested in the Microsoft AirSim simulation environment. The experiments were conducted in a realistic virtual environment containing buildings, roads, pedestrians, and obstacles.

Two main experimental categories were used:

### 1. Human Detection Test

YOLOv8 was tested on 33 images. The system was configured to detect only the person class.

Results:

| Metric | Result |
|---|---|
| Number of test images | 33 |
| Successful human detections | 27 |
| Average confidence score | 64.7% |
| Minimum confidence score | 41.9% |
| Maximum confidence score | 87.3% |
| Precision@0.5 | 81.5% |
| Average processing time | 70.67 ms |
| Approximate FPS | 14.1 FPS |

### 2. Video-Based Thief Detection and Tracking Test

A 153-second video sequence was used to evaluate the overall system behavior.

Results:

| Metric | Result |
|---|---|
| Video duration | 153 seconds |
| Total processed frames | 3113 |
| Total detected people | 84 |
| Potential suspicious targets | 62 |
| General detection rate | 31.8% |
| Average tracking duration | 133 frames |
| Maximum tracking duration | 314 frames |

---

## Test Scenarios

The system was evaluated under different scenarios:

| Scenario | Description | Observation | Result |
|---|---|---|---|
| Single Target | Tracking one person | Stable tracking | Successful |
| Multiple Targets | 3–5 people in the scene | Correct target selection | Successful |
| Occlusion | Temporary target disappearance | Prediction worked for short periods | Partially successful |
| Obstacle Environment | Buildings and obstacles present | Obstacle avoidance worked | Partially successful |
| Crowded Scene | More than 10 people | Target confusion occurred | Challenging |

---

## Methodology

### Human Detection

The YOLOv8n model was used for real-time human detection. The model was pretrained on the COCO dataset and configured to detect only the person class. Each detection includes bounding box coordinates, center point, and confidence score.

### Multi-Object Tracking

A Kalman filter-based tracking system was implemented to maintain object identities over time. The state vector includes position and velocity information. This allows the system to estimate target positions even when a person is temporarily lost from the camera view.

### Depth Estimation

The project uses a hybrid depth estimation strategy. MiDaS is used for monocular depth estimation, while AirSim provides ground-truth depth data in the simulation environment. This combination improves distance estimation during target tracking and obstacle avoidance.

### Speed-Based Suspicious Target Selection

The suspicious target selection algorithm is based on movement speed. The system calculates the speed of each tracked person in world coordinates. If a person's speed exceeds the predefined threshold, the person is marked as a potential thief. Among candidates, the fastest target is selected for tracking.

### UAV Guidance and Control

The Pure Pursuit algorithm is used to generate smooth target-following behavior. Instead of relying only on global coordinate transformations, a body-frame control approach is used to improve stability and reduce transformation errors.

### Obstacle Avoidance

When no target is detected, the UAV enters exploration mode. In this mode, the system analyzes depth information from the environment. If an obstacle is detected, the UAV turns toward a safer direction or performs a recovery maneuver.

---

## Results and Observations

The system successfully demonstrated the integration of detection, tracking, depth estimation, speed-based behavior analysis, and UAV control. YOLOv8 provided real-time human detection capability, especially at short and medium distances. Detection became more difficult at longer distances and under partial occlusion.

The Kalman filter improved tracking stability and allowed short-term prediction when the target was temporarily lost. However, long-term occlusions sometimes caused identity switches. The body-frame control approach improved the stability of UAV movement and reduced errors caused by coordinate transformations.

The speed-based target selection algorithm worked in controlled simulation scenarios. However, in crowded scenes, target confusion and false suspicious target selection may occur. Therefore, future versions should include more advanced behavior analysis methods.

---

## Limitations

- The system was tested only in a simulation environment.
- Real-world UAV tests were not performed.
- Speed-based suspicious behavior detection may produce false positives.
- Long-term occlusions may cause target identity changes.
- Detection performance decreases at long distances.
- Crowded scenes may cause target confusion.
- System performance depends on camera quality, simulation conditions, and hardware resources.

---

## Future Work

Future improvements may include:

- Testing the system on a real UAV platform
- Improving target selection with trajectory-based anomaly detection
- Adding multi-camera fusion
- Using transformer-based tracking algorithms
- Integrating Model Predictive Control for smoother UAV motion
- Optimizing the system for edge devices
- Applying model quantization for faster inference
- Testing in different environments such as parks, streets, and parking areas
- Adding group behavior analysis and gesture recognition

---

## Project Structure

```text
autonomous-thief-drone/
│
├── airsim/                  # AirSim Python client files
├── tracking/                # Tracking and Kalman filter modules
├── utils/                   # Helper functions
├── video/                   # Test videos or video processing files
│
├── main.py                  # Main system execution file
├── collect_real_data.py     # Data collection script
├── video_thief_test.py      # Video-based thief detection test
├── test.py                  # Test script
├── requirements.txt         # Python dependencies
│
├── sekil_*.png              # Project figures and result images
├── tablo_*.png              # Table images
└── README.md                # Project documentation
