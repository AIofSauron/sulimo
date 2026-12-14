---
description: Step-by-step hands-on tutorials for Sulimo, progressing from a zero-GPU Gazebo race to custom drones, trajectories, tracks, and physical quadcopter calibration.
---

# Tutorials

Hands-on, learning-oriented walkthroughs arranged from zero-hardware simulation to physical aircraft bring-up.

## Beginner

Start here if you are new to Sulimo — no drone or NVIDIA GPU required.

| Tutorial | Goal |
|---|---|
| [1. Running Your First Simulated Race](first-simulated-race.md) | Build the simulator stack, fly a closed-loop 2-lap race in Gazebo Harmonic + Betaflight SITL (CPU or GPU), and read automated scorer outputs. |
| [7. Reading and Analyzing Flight Logs](analyzing-flight-logs.md) | Inspect `summary.json`, plot 3D trajectories, and diagnose tracking error, ESKF consistency, and sighting gaps. |

## Intermediate (Simulation & Customization)

Customize airframe physics, controller parameters, racing lines, and Gazebo worlds.

| Tutorial | Goal |
|---|---|
| [2. Adding a New Drone (Sim & Hardware)](add-and-tune-drone.md) | Model a custom quadcopter (5" to 10") in Gazebo SITL or onboard a physical Jetson + Betaflight airframe. |
| [3. Changing Parameters](changing-parameters.md) | Safely override controller, estimator, detector, and node settings across Sulimo's configuration layers. |
| [4. Creating & Validating Trajectories](custom-trajectories.md) | Understand trajectory CSV requirements, generate SysID-backed min-snap & yaw plans (or import external planners), view/simulate in 3D, and pass the 5-gate validation checklist. |
| [5. Custom Tracks, Worlds & Sim Experiments](custom-tracks-and-sim.md) | Design a new race course from scratch, generate a Gazebo world, record datasets, or plug in a custom ROS 2 node. |

## Hardware Bring-Up

| Tutorial | Goal |
|---|---|
| [6. Calibrating a Real Quadcopter](calibrating-quadcopter.md) | Run 6-side accelerometer, static gyro Allan-deviation, ChArUco camera intrinsics, mount-tilt, and cage hover-throttle calibration. |
