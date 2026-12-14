---
description: Task-focused how-to guides and field runbooks for Sulimo simulation, course mapping, Jetson deployment, flight testing, diagnostics, and troubleshooting.
---

# How-to Guides & Flight Operations

Task-oriented recipes and field checklists. Unlike [Tutorials](../tutorials/index.md), these pages assume you already know the basics and want the exact procedure for a specific job.

!!! danger "Hardware safety reminder"
    Every real-drone launch (`drone.launch.py`) defaults to a **props-off dry run** (`fly:=false`). Always remove propellers for bench setup, Betaflight CLI writes, and preflight checks, and ensure a human pilot retains physical RC **ARM/DISARM** and **MSP OVERRIDE** switches before any `fly:=true` flight.

## By Task

| Area | Key Guides |
|---|---|
| **Simulation & Scenarios** | [Full Stack in the Simulator](sim-full-stack.md), [Run Anything from a YAML](scenarios.md), [One Run File](run-file.md), [Get the Models](get-the-models.md), [Fake Flight](fake-flight.md) |
| **Course Mapping & Trajectories** | [Walk the Course](walk-the-course.md), [Run Gate SLAM](slam-how-to-run.md), [Trajectories & Speed Tuning](trajectories-and-speed-tuning.md) |
| **Hardware Setup & Preflight** | [Add a Drone](add-a-drone.md), [Calibrate a Drone](calibrate-a-drone.md), [Deploy and Fly](deploy-and-fly.md), [Day-One Preflight](day-one-preflight.md), [ESP8285 Wi-Fi to Fast SBUS Bridge](esp8285-wifi-sbus-bridge.md) |
| **Flight Operations & Troubleshooting** | [How to Fly a Flight Test](flight-test.md), [Flight Test Command Playbook](flight-test-commands.md), [After Each Fast Flight](after-each-fast-flight.md), [Piloted Plant Flight](piloted-plant-flight.md), [Troubleshooting](troubleshooting.md) |
| **Detectors & Diagnostics** | [Use GSC](use-gsc.md), [Fly V3](fly-v3.md), [Mode Probe Self-Check](mode-probe.md), [DLA Engines on Orin NX](dla-engines.md), [Tune a Parameter](tune-a-param.md), [Learned Detector Runtime](../learned/RUNTIME.md) |
