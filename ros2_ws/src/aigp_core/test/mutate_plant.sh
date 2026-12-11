#!/bin/bash
# The simulator's deliberately broken variants (docs/architecture/simulator.md §8): each mutation is
# applied to the source, its test (test_plant, test_imu) rebuilt and run, and the source restored.
# Every one must make a test fail ("caught"); a "MISSED" is a hole in the tests.
#
#   ros2_ws/src/aigp_core/test/mutate_plant.sh [--build DIR]   (DIR: colcon's build/aigp_core)
set -u
B=~/aigp_ros2/build/aigp_core
[ "${1:-}" = "--build" ] && B=$2
cd "$(dirname "$0")/../../../.."
ORIG=$(mktemp)
TEST=test_plant
mut() {  # name file sed-expression (against $TEST)
  cp "$2" "$ORIG"
  sed -i "$3" "$2"
  if cmp -s "$2" "$ORIG"; then echo "NOT APPLIED  $1"; return; fi
  (cd "$B" && make "$TEST" >/dev/null 2>&1)
  out=$("$B/$TEST" 2>&1 | grep "^\[  FAILED  \] [A-Z]" | sed 's/^\[  FAILED  \] //; s/ (.*//' | sort -u | tr '\n' ' ')
  cp "$ORIG" "$2"
  if [ -n "$out" ]; then echo "caught  $1: $out"; else echo "MISSED  $1"; fi
}
mut "spin signs flipped"            native/sim/plant.cpp 's/spin_ = {-1.0, 1.0, -1.0, 1.0};/spin_ = {1.0, -1.0, 1.0, -1.0};/'
mut "rotor drag on world velocity"  native/sim/plant.cpp 's/const Vec3 v_hub = vb + s.w.cross(hub_\[m\]);/const Vec3 v_hub = s.v + s.w.cross(hub_[m]);/'
mut "no gyroscopic term"            native/sim/plant.cpp 's/h_rotor.z() += prm_.motor.j_rotor/h_rotor.z() += 0.0 * prm_.motor.j_rotor/'
mut "motor reaction sign"           native/sim/plant.cpp 's/tau.z() -= spin_\[m\] \* tm;/tau.z() += spin_[m] * tm;/'
mut "slow branch sign"              native/sim/plant.cpp 's/(prm_.pack.r1_ohm \* ev.i_bus - v1)/(prm_.pack.r1_ohm * ev.i_bus + v1)/'
mut "RK4 weights"                   native/sim/plant.cpp 's/(k1 + 2.0 \* k2 + 2.0 \* k3 + k4)/(k1 + k2 + 2.0 * k3 + 2.0 * k4)/'
mut "thrust along +z"               native/sim/plant.cpp 's/Vec3(0.0, 0.0, -thrust)/Vec3(0.0, 0.0, thrust)/'
mut "climb sign at the rotor"       native/sim/plant.cpp 's/rotor_force(prm_.prop, omega\[m\], -v_hub.z(), prm_.rho)/rotor_force(prm_.prop, omega[m], v_hub.z(), prm_.rho)/'
mut "ground effect inverted"        native/sim/aero.cpp 's/return 1.0 \/ (1.0 - cb - neighbour - body);/return 1.0 - cb - neighbour - body;/'
TEST=test_imu
mut "white noise per dt, not sqrt"  native/sim/sensors/imu.cpp 's|p_.gyro_noise_dps(k) \* DEG / std::sqrt(dt)|p_.gyro_noise_dps(k) * DEG / dt|'
mut "vibration linear in speed"     native/sim/sensors/imu.cpp 's|g = r \* r;|g = r;|'
mut "the filter first order"        native/sim/sensors/imu.cpp 's|b.a2 = (1.0 - w / q + w \* w) \* n;|b.a2 = 0.0;|'
(cd "$B" && make test_plant test_imu >/dev/null 2>&1)
rm -f "$ORIG"
