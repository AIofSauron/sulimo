# Security & Hardware Safety Policy

## Physical Flight Safety Disclaimer

**Sulimo controls high-powered 6S racing quadcopters capable of causing severe personal injury and property damage.** By downloading, building, or flying this software, you accept full responsibility for safe operation and compliance with all applicable aviation regulations.

Always observe these mandatory hardware safeguards:

1. **Props-Off Dry Runs First:** `ros2 launch aigp_nodes drone.launch.py` defaults to a **props-off dry run** (`fly:=false`, throttle locked to idle). Live flight requires explicitly typing `fly:=true` on the command line; `fly` and `dry_run` are forbidden in YAML run files (`onboard/seqlib/launch_keys.py`). Always remove propellers when testing serial links, Betaflight CLI writes, MSP override masks, or first launches on a new build.
2. **Physical Pilot Kill & Override Switches:** Never arm an aircraft without a bound RC transmitter configured with:
   - A hardware **ARM / DISARM** switch (e.g., AUX1) that immediately cuts motor power regardless of companion computer state.
   - A hardware **MSP OVERRIDE** switch (e.g., AUX5) that instantly returns full manual stick authority to the pilot.
   - Verified Betaflight failsafe behavior (`failsafe_procedure`) tested props-off with transmitter power-off.
3. **Enclosed Test Area & Progressive Envelope:** Validate new airframes, calibrations, and firmware changes first in Gazebo SITL, then in a netted practice cage (`runs/planned/ml_gsc_cage_hover.yaml`), before flying full-speed trajectories.
4. **On-Drone Network Isolation:** `drone.launch.py` enforces a localhost-only Fast DDS profile (`config/fastdds_local/`) so no external machine on the same Wi-Fi network can inject ROS 2 commands or telemetry into a flying aircraft.

---

## Operational Security & Secrets Hygiene

When deploying Sulimo on physical aircraft, never commit sensitive operational data to public forks or pull requests:

- **ExpressLRS bind phrases** (`set elrs_bind_phrase_low` / `high` in Betaflight dumps — keep redacted as `<REDACTED>` in tracked files)
- **SSH private keys or host key fingerprints**
- **Wi-Fi passwords / PSKs or private network SSIDs / DHCP addresses** (`onboard/board_network.sh` reads passwords interactively or from a temporary `--psk-file` that it deletes immediately)
- **Flight controller `mcu_id` values or Jetson hardware serial numbers**

---

## Reporting a Vulnerability

If you discover a security vulnerability or a critical flight-safety defect (for example, a bypass of the dry-run guard, MSP override safety check, or localhost-only ROS 2 transport isolation):

- **Do not** disclose the issue in a public GitHub issue before a fix is available.
- Use **GitHub Private Vulnerability Reporting** (Security tab -> *Report a vulnerability*) on the repository, or contact the project maintainers directly with:
  - A clear description of the issue and affected files/versions,
  - Steps to reproduce (preferably in simulation or unit tests), and
  - Any suggested mitigation or patch.

Maintainers aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
