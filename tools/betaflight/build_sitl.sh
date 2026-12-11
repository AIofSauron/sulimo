#!/usr/bin/env bash
home_dir=~
# Build Betaflight's SITL target: the real firmware as a Linux process (native/sim/bf_sitl.hpp).
#
#   tools/betaflight/build_sitl.sh [--dir DIR] [--tag TAG] [--jobs N] [--clean] [--lockstep]
#
# --dir    where the source is cloned and built (default ~/betaflight-<tag>, with --lockstep
#          ~/betaflight-<tag>-lockstep; on WSL keep it on the Linux filesystem, not under /mnt/c)
# --tag    the Betaflight release (default 4.4.3: what Gollum flies, onboard/fc_config/gollum/*/version.txt)
# --jobs   make -j (default: every core)
# --clean  rebuild every file (done anyway when this run patched the source: make does not follow
#          target.h into the files that include it)
# --lockstep  the lockstep build, in its own tree (the real-time one stays as it is): the patches
#          below and then tools/betaflight/lockstep.patch, SIMULATOR_LOCKSTEP. Each state packet is
#          one tick of the gyro, at the drone's 8 kHz (the PID at its 4 kHz with the dump's
#          pid_process_denom 2: sitl_setup.py --lockstep), on the packets' clock: the main loop reads
#          the packet, runs the scheduler until a pass runs no task, and answers with the motors and
#          the bytes it has sent on each serial port; the packet carries the bytes the simulator has
#          sent, and the tick waits for them. At the first packet the gyro's deadline, every task's
#          phase and the PID's every-other-tick count start over and the clock goes on from the next
#          whole 10 s of the boot's; so do the RPM filter's and the dynamic notch's rounds. So a
#          run goes as fast as the two can (measured: 12x
#          real time at 8 kHz with native/sim/plant.hpp, tools/betaflight/lockstep_fly.cpp) and is
#          the same every time (six runs of 24 s, bit for bit). Only the flight code's timing source
#          and its motor hardware change -- its pid, mixer, rc, imu and filters run as on the drone.
#
# The changes to the source, made here and printed, each found by flying it (the reasons and the
# measurements are beside each patch below). None touches the flight code -- pid, mixer, rc, imu,
# filters run as on the drone; they make the SITL's PC plumbing behave like the drone's hardware:
#  * the receiver: CRSF compiled in (target.h's #undef USE_SERIALRX / USE_SERIALRX_CRSF become
#    #defines; common_pre.h leaves every receiver out of a SITL build), with microsISR() in
#    target.c and drivers/serial_tcp.c handing each byte to the port's rxCallback as a UART's
#    interrupt does. The drone's pilot is CRSF on a UART, the Jetson's sticks MSP OVERRIDE on top;
#    without a serial receiver the override would read both from one frame.
#  * the attitude: USE_IMU_CALC stays defined, so the SITL estimates its own attitude from the
#    fake gyro and accelerometer as the drone's FC does (unchanged it copies the simulator's truth).
#  * the sensors as the drone's: the accelerometer at its 2048 counts a g (MSP_RAW_IMU sent 256
#    unscaled: half a g at rest); the battery voltage and current from fields the state packet
#    gains (the SITL has no ADC: 0 V, 0 A); the gyro sampled at the packets' 1 kHz, the newest held (at an unknown
#    sensor's 8 kHz the scheduler starved the serial task) -- with sitl_setup.py's
#    pid_process_denom 1 the PID runs at 1 kHz; the drone's runs at 4 kHz.
#  * the clock: real time (simRate stays 1; micros64/millis64 read CLOCK_MONOTONIC, not a racy
#    accumulator), so the scheduler neither stalls on a late packet nor leaps.
#  * the TCP serial ports: one lock round dyad (called from two threads: a receiver connection that
#    never delivered, or a heap abort), polled with the wait outside the lock (a waiting thread
#    holding it starved every MSP reply); before, a reply waited up to 500 ms for the TCP thread.
#  * a state packet before the fake sensors exist is dropped (it crashed the SITL at start).
# Then, in both builds, tools/betaflight/dshot.patch: DShot as the drone flies it (a SITL build leaves
# it out) -- DSHOT300's endpoints and dshot_idle_value through a SITL DShot device (the ESC's duty is
# (value - 48) / 1999), its bidirectional telemetry the plant's rotor speeds from the state packet
# (motor_rpm, encoded as the ESC's 12-bit eRPM period and decoded by dshot.c), so the RPM filter and
# dynamic idle run; and the dynamic notch (4.4's is an SDFT in plain C; common_post.h's reason to leave
# it out, arm_math.h, is an earlier version's). sitl_setup.py --dshot (or --lockstep) keeps the
# dump's protocol; without it a SITL flies PWM with min_throttle standing in for the DShot idle, for
# the quadcopter of native/sim/quad_plant.hpp, whose motor model inverts that chain.
#
# The result: DIR/obj/main/betaflight_SITL.elf
set -euo pipefail
TAG=4.4.3
DIR=""
JOBS=$(nproc)
CLEAN=0
LOCKSTEP=0
while [ $# -gt 0 ]; do
	case "$1" in
		--dir) DIR=$2; shift 2 ;;
		--tag) TAG=$2; shift 2 ;;
		--jobs) JOBS=$2; shift 2 ;;
		--clean) CLEAN=1; shift ;;
		--lockstep) LOCKSTEP=1; shift ;;
		-h|--help) sed -n '2,40p' "$0"; exit 0 ;;
		*) echo "build_sitl.sh: unknown option $1" >&2; exit 2 ;;
	esac
done
if [ "$LOCKSTEP" = 1 ]; then DIR=${DIR:-$home_dir/betaflight-$TAG-lockstep}; fi
DIR=${DIR:-$home_dir/betaflight-$TAG}
PATCH_DSHOT="$(cd "$(dirname "$0")" && pwd)/dshot.patch"
PATCH_LOCKSTEP="$(cd "$(dirname "$0")" && pwd)/lockstep.patch"

if [ ! -d "$DIR/.git" ]; then
	git clone --depth 1 --branch "$TAG" https://github.com/betaflight/betaflight.git "$DIR"
fi
cd "$DIR"
echo "betaflight $(git describe --tags --always) in $DIR"
# Betaflight's make/tools.mk stops every target, the SITL's too (built with the host's gcc), when it finds no ARM
# compiler: "arm-none-eabi-gcc not in the PATH" (2026-11-11, a fresh WSL). Its own installer puts one in DIR/tools/,
# which the Makefile finds by itself; nothing system-wide, no sudo.
if ! command -v arm-none-eabi-gcc > /dev/null && ! ls -d tools/gcc-arm-none-eabi-* > /dev/null 2>&1; then
	echo "no ARM compiler: make arm_sdk_install (into $DIR/tools)"
	make arm_sdk_install
fi

H=src/main/target/SITL/target.h
if grep -q '^#undef USE_IMU_CALC' "$H"; then
	sed -i 's|^#undef USE_IMU_CALC|// #undef USE_IMU_CALC   (removed by AIGP tools/betaflight/build_sitl.sh: the SITL estimates its own attitude)|' "$H"
	echo "patched $H: USE_IMU_CALC stays defined"
	CLEAN=1
fi
for d in USE_SERIALRX USE_SERIALRX_CRSF; do
	# common_pre.h defines the receivers only `#if !defined(CLOUD_BUILD) && !defined(SITL)`, so
	# the SITL's line becomes a #define, not merely no #undef
	if grep -qE "^(// )?#undef $d( |\$)" "$H"; then
		sed -i -E "s#^(// )?\#undef $d( .*)?\$#\#define $d   // AIGP tools/betaflight/build_sitl.sh: was \#undef; the drone's receiver is CRSF on a UART#" "$H"
		echo "patched $H: $d defined"
		CLEAN=1
	fi
done
C=src/main/target/SITL/target.c
if grep -q 'dyad_setUpdateTimeout(0.5f);' "$C"; then
	sed -i 's|dyad_setUpdateTimeout(0.5f);|dyad_setUpdateTimeout(0.001f);   // AIGP build_sitl.sh: was 0.5f, a serial reply waited up to 500 ms|' "$C"
	echo "patched $C: the TCP thread waits 1 ms"
	CLEAN=1
fi
if ! grep -q 'microsISR' "$C"; then
	# rx/crsf.c times its frames with microsISR() (drivers/time.h), which the SITL never defined
	# because it had no serial receiver; on a PC it is micros()
	printf '\n// AIGP tools/betaflight/build_sitl.sh: rx/crsf.c needs microsISR(); on a PC it is micros()\ntimeUs_t microsISR(void)\n{\n    return micros();\n}\n' >> "$C"
	echo "patched $C: microsISR()"
	CLEAN=1
fi
if grep -q '^        simRate = deltaSim / (out_ts.tv_sec + 1e-9\*out_ts.tv_nsec);' "$C"; then
	# the SITL's clock runs at simRate x real time, simRate re-measured on every state packet as
	# (sim time between two packets) / (wall time between their arrivals). One packet delivered a
	# few ms late sets it near 0 and the scheduler stops (measured: motor packets stopping for
	# seconds, the boot grace stretched from 3 s to 7.5 s, with the sender under 1 ms late). The
	# simulator here runs in real time, so the SITL keeps real time, as the drone's FC does.
	sed -i 's|^        simRate = deltaSim / (out_ts.tv_sec + 1e-9\*out_ts.tv_nsec);|        // simRate = deltaSim / (out_ts.tv_sec + 1e-9*out_ts.tv_nsec);   // AIGP build_sitl.sh: real time, simRate stays 1|' "$C"
	echo "patched $C: simRate stays 1 (real time)"
	CLEAN=1
fi
if grep -q '^    return out\*1e-3;$' "$C"; then
	# micros64() / millis64() advance static accumulators with no lock; called from two threads
	# (the main loop, and the TCP thread through CRSF's microsISR()), an interleaving makes
	# `now - last` underflow and the clock leaps, and the scheduler stops running tasks (measured:
	# the main loop idling in run() with no task due, MSP and motor packets stopped). With simRate
	# 1 they are the real clock, read without shared state.
	sed -i 's|^    return out\*1e-3;$|    return micros64_real();   // AIGP build_sitl.sh: was out*1e-3, racy across threads|; s|^    return out\*1e-6;$|    return millis64_real();   // AIGP build_sitl.sh: was out*1e-6, racy across threads|' "$C"
	echo "patched $C: micros64/millis64 read the real clock"
	CLEAN=1
fi
A=src/main/drivers/accgyro/accgyro_fake.c
if grep -q '^#define ACC_SCALE (256 / 9.80665)' "$C"; then
	# the fake accelerometer at 2048 counts a g, as the drone's (an ICM-42688 at +-16 g): MSP_RAW_IMU
	# reports counts unscaled below 512 a g, so at the SITL's 256 the stack read half a g at rest
	# (PREFLIGHT "IMU at rest: |a| 4.90 m/s2"); on the drone it divides 2048 by 4 to 512, as here
	sed -i 's|^#define ACC_SCALE (256 / 9.80665)|#define ACC_SCALE (2048 / 9.80665)   // AIGP build_sitl.sh: was 256, the drone'"'"'s sensor is 2048 a g|' "$C"
	perl -0pi -e 's/(static void fakeAccInit\(accDev_t \*acc\)\n\{\n    fakeAccDev = acc;\n)/$1    acc->acc_1G = 2048;   \/\/ AIGP build_sitl.sh: with target.c ACC_SCALE, the drone'"'"'s 2048 a g\n/' "$A"
	grep -q 'acc->acc_1G = 2048' "$A" || { echo "build_sitl.sh: $A did not take the acc_1G patch" >&2; exit 1; }
	echo "patched $C, $A: the accelerometer at 2048 a g"
	CLEAN=1
fi
V=src/main/sensors/voltage.c
if ! grep -q 'battery_voltage' "$H"; then
	# the battery: the SITL has no ADC, and its voltage meter read 0 V (PREFLIGHT "battery: no
	# battery voltage"). The state packet gains the plant's pack voltage (V), after position_xyz,
	# and the meter reads it where it has no ADC to read (native/sim/bf_sitl.hpp FdmPacket)
	perl -0pi -e 's/(    double position_xyz\[3\];[^\n]*\n)(\} fdm_packet;)/$1    double battery_voltage;             \/\/ AIGP build_sitl.sh: V, the simulator'"'"'s pack (the SITL has no ADC)\n$2\nuint16_t simulatorBatteryVoltage(void);   \/\/ AIGP build_sitl.sh: 0.01 V\n/' "$H"
	perl -0pi -e 's/(static fdm_packet fdmPkt;\n)/$1static double simBatteryVoltage = 0.0;   \/\/ AIGP build_sitl.sh\nuint16_t simulatorBatteryVoltage(void)\n{\n    return (uint16_t)lrint(simBatteryVoltage * 100.0);\n}\n/' "$C"
	perl -0pi -e 's/(    int16_t x,y,z;\n    x = constrain\(-pkt->imu_linear_acceleration_xyz\[0\])/    simBatteryVoltage = pkt->battery_voltage;   \/\/ AIGP build_sitl.sh\n\n$1/' "$C"
	perl -0pi -e 's/(        UNUSED\(voltageAdcToVoltage\);\n\n)        state->voltageDisplayFiltered = 0;\n        state->voltageUnfiltered = 0;\n/$1#if defined(SIMULATOR_BUILD)   \/\/ AIGP build_sitl.sh: the simulator'"'"'s pack, from the state packet\n        state->voltageDisplayFiltered = simulatorBatteryVoltage();\n        state->voltageUnfiltered = simulatorBatteryVoltage();\n#else\n        state->voltageDisplayFiltered = 0;\n        state->voltageUnfiltered = 0;\n#endif\n/' "$V"
	for f in "$H" "$C" "$V"; do
		grep -q 'simulatorBatteryVoltage\|simBatteryVoltage' "$f" || { echo "build_sitl.sh: $f did not take the battery patch" >&2; exit 1; }
	done
	grep -q 'simBatteryVoltage = pkt->battery_voltage' "$C" || { echo "build_sitl.sh: $C did not take the battery read" >&2; exit 1; }
	echo "patched $H, $C, $V: the battery voltage from the state packet"
	CLEAN=1
fi
CU=src/main/sensors/current.c
if ! grep -q 'battery_current' "$H"; then
	# ...and its current: the SITL's current meter (the dump's ADC meter) read 0 A, having no ADC. The
	# state packet gains the plant's pack current (A, after battery_voltage; the simulator applies the
	# drone meter's calibration error before it sends), and the ADC meter takes it where it has no
	# ADC, through the same filter and mAh count as an ADC sample (sensors/current.c)
	perl -0pi -e 's/(    double battery_voltage;[^\n]*\n)/$1    double battery_current;             \/\/ AIGP build_sitl.sh: A, the simulator'"'"'s pack as the FC'"'"'s meter reads it\n/' "$H"
	perl -0pi -e 's/(uint16_t simulatorBatteryVoltage\(void\);[^\n]*\n)/$1int32_t simulatorBatteryCurrent(void);   \/\/ AIGP build_sitl.sh: 0.01 A\n/' "$H"
	perl -0pi -e 's/(static double simBatteryVoltage = 0.0;[^\n]*\n)/$1static double simBatteryCurrent = 0.0;   \/\/ AIGP build_sitl.sh\nint32_t simulatorBatteryCurrent(void)\n{\n    return (int32_t)lrint(simBatteryCurrent * 100.0);\n}\n/' "$C"
	perl -0pi -e 's/(    simBatteryVoltage = pkt->battery_voltage;[^\n]*\n)/$1    simBatteryCurrent = pkt->battery_current;   \/\/ AIGP build_sitl.sh\n/' "$C"
	perl -0pi -e 's/(#else\n    UNUSED\(lastUpdateAt\);\n    UNUSED\(currentMeterADCToCentiamps\);\n\n    currentMeterADCState.amperageLatest = 0;)/#elif defined(SIMULATOR_BUILD)   \/\/ AIGP build_sitl.sh: the simulator'"'"'s pack, as an ADC sample\n    UNUSED(currentMeterADCToCentiamps);\n    const int32_t centiAmps = simulatorBatteryCurrent();\n    currentMeterADCState.amperageLatest = centiAmps;\n    currentMeterADCState.amperage = (int32_t)pt1FilterApply(&adciBatFilter, centiAmps);\n    updateCurrentmAhDrawnState(&currentMeterADCState.mahDrawnState, centiAmps, lastUpdateAt);\n$1/' "$CU"
	for f in "$H" "$C" "$CU"; do
		grep -q 'simulatorBatteryCurrent\|battery_current' "$f" || { echo "build_sitl.sh: $f did not take the current patch" >&2; exit 1; }
	done
	echo "patched $H, $C, $CU: the battery current from the state packet"
	CLEAN=1
fi
if ! grep -q 'AIGP build_sitl.sh: not before the fake sensors' "$C"; then
	# the UDP thread starts in systemInit, before the sensors: a state packet then (the simulator
	# starts sending at once) wrote through fakeAccDev / fakeGyroDev, still NULL, and the SITL died
	# silently at start (measured: about one start in three with the sender already running)
	perl -0pi -e 's/(void updateState\(const fdm_packet\* pkt\)\n\{\n)/$1    if (!fakeAccDev || !fakeGyroDev) {   \/\/ AIGP build_sitl.sh: not before the fake sensors exist\n        return;\n    }\n/' "$C"
	grep -q 'AIGP build_sitl.sh: not before the fake sensors' "$C" || { echo "build_sitl.sh: $C did not take the start guard" >&2; exit 1; }
	echo "patched $C: no state packet before the fake sensors"
	CLEAN=1
fi
GS=src/main/drivers/accgyro/gyro_sync.c
if ! grep -q 'AIGP build_sitl.sh: the state packets' "$GS"; then
	# the fake gyro's sample rate is the state packets' (1 kHz, sim_node's step), not the 8 kHz an
	# unknown sensor gets: the scheduler is built round the gyro's period and fits the other tasks
	# into what is left of it, and at 8 kHz on a PC (the main loop sleeps 50 us a pass) it seldom
	# fitted any (measured: SERIAL 400 Hz of its 2000, MSP polls 18-290 a second with the RC stream
	# on the port, 40 % over 50 ms; at 1 kHz: SERIAL 1430 Hz, 740 polls a second, none late)
	perl -0pi -e 's/(uint16_t gyroSetSampleRate\(gyroDev_t \*gyro\)\n\{\n    uint16_t gyroSampleRateHz;\n    uint16_t accSampleRateHz;\n)/$1#if defined(SIMULATOR_BUILD)   \/\/ AIGP build_sitl.sh: the state packets come at 1 kHz\n    gyro->gyroRateKHz = GYRO_RATE_1_kHz;\n    gyro->mpuDividerDrops = 0;\n    gyro->accSampleRateHz = 1000;\n    return 1000;\n#endif\n/' "$GS"
	grep -q 'AIGP build_sitl.sh: the state packets' "$GS" || { echo "build_sitl.sh: $GS did not take the 1 kHz patch" >&2; exit 1; }
	# ...and a gyro tick reads the newest packet's rates whether or not a new one came since the
	# last tick: the drone's gyro task runs on the sensor's data-ready, so it never finds nothing;
	# two free-running 1 kHz clocks here would make it skip ticks (zero-order hold instead)
	perl -0pi -e 's/(bool fakeGyroRead\(gyroDev_t \*gyro\)\n\{\n    gyroDevLock\(gyro\);\n)    if \(gyro->dataReady == false\) \{\n        gyroDevUnLock\(gyro\);\n        return false;\n    \}\n    gyro->dataReady = false;\n/$1    gyro->dataReady = false;   \/\/ AIGP build_sitl.sh: hold the newest sample, as a data-ready gyro never misses\n/' "$A"
	grep -q 'hold the newest sample' "$A" || { echo "build_sitl.sh: $A did not take the hold patch" >&2; exit 1; }
	echo "patched $GS, $A: the gyro at the packets' 1 kHz, the newest sample held"
	CLEAN=1
fi
T=src/main/drivers/serial_tcp.c
if ! grep -q 'tcpDyadLock' "$T"; then
	# dyad (the SITL's TCP library) is not thread-safe, and the SITL called it from two threads:
	# the TCP thread's dyad_update (accepting, delivering data) and the main thread's dyad_write
	# (every serial reply) and stream set-up. At the stock 500 ms update it seldom met; at 1 ms
	# with MSP traffic it corrupted dyad's stream list (measured over 20 starts: a receiver port
	# whose connection never delivered a byte, RX_FAILSAFE, about one start in five; a heap abort
	# in the TCP thread, "malloc(): unaligned tcache chunk detected"). One mutex round every call.
	perl -0pi -e 's/(static bool tcpStart = false;\n)/$1pthread_mutex_t tcpDyadLock = PTHREAD_MUTEX_INITIALIZER;   \/\/ AIGP build_sitl.sh: dyad is called from two threads\n/' "$T"
	perl -0pi -e 's/(    s->serv = dyad_newStream\(\);\n    dyad_setNoDelay\(s->serv, 1\);\n    dyad_addListener\(s->serv, DYAD_EVENT_ACCEPT, onAccept, s\);\n\n    if \(dyad_listenEx\(s->serv, NULL, BASE_PORT \+ id \+ 1, 10\) == 0\) \{)/    pthread_mutex_lock(&tcpDyadLock);   \/\/ AIGP build_sitl.sh\n    s->serv = dyad_newStream();\n    dyad_setNoDelay(s->serv, 1);\n    dyad_addListener(s->serv, DYAD_EVENT_ACCEPT, onAccept, s);\n    const int listenResult = dyad_listenEx(s->serv, NULL, BASE_PORT + id + 1, 10);\n    pthread_mutex_unlock(&tcpDyadLock);\n\n    if (listenResult == 0) {/' "$T"
	perl -0pi -e 's/(void tcpDataOut\(tcpPort_t \*instance\)\n\{\n    tcpPort_t \*s = \(tcpPort_t \*\)instance;\n)    if \(s->conn == NULL\) return;\n    pthread_mutex_lock\(&s->txLock\);\n/$1    pthread_mutex_lock(&s->txLock);\n    pthread_mutex_lock(&tcpDyadLock);   \/\/ AIGP build_sitl.sh\n    if (s->conn == NULL) {\n        pthread_mutex_unlock(&tcpDyadLock);\n        pthread_mutex_unlock(&s->txLock);\n        return;\n    }\n/' "$T"
	perl -0pi -e 's/(    s->port\.txBufferTail = s->port\.txBufferHead;\n\n)(    pthread_mutex_unlock\(&s->txLock\);\n\}\n\nvoid tcpDataIn)/$1    pthread_mutex_unlock(&tcpDyadLock);\n$2/' "$T"
	perl -0pi -e 's/(    while \(workerRunning\) \{\n)(        dyad_update\(\);\n)/$1        pthread_mutex_lock(&tcpDyadLock);   \/\/ AIGP build_sitl.sh: dyad is called from two threads\n$2        pthread_mutex_unlock(&tcpDyadLock);\n/' "$C"
	perl -0pi -e 's/(static void\* tcpThread\(void\* data\)\n)/extern pthread_mutex_t tcpDyadLock;   \/\/ AIGP build_sitl.sh (drivers\/serial_tcp.c)\n\n$1/' "$C"
	n=$(grep -c 'tcpDyadLock' "$T"); m=$(grep -c 'tcpDyadLock' "$C")
	[ "$n" -ge 6 ] && [ "$m" -ge 3 ] || { echo "build_sitl.sh: the dyad lock went in $n times in $T, $m in $C" >&2; exit 1; }
	echo "patched $T, $C: one lock round dyad"
	CLEAN=1
fi
if ! grep -q 'AIGP build_sitl.sh: poll dyad, then wait outside the lock' "$C"; then
	# ...and the TCP thread must not wait inside that lock: dyad_update blocked in select() for its
	# update timeout holding it, let go and took it straight back, and a glibc mutex is not fair, so
	# the main thread's serial writes never got in (measured: MSP silent, the main thread parked in
	# tcpDataOut's lock, two starts in six). dyad_update polls (timeout 0) and the thread sleeps
	# 200 us between polls with the lock released: a reply waits at most that, as it did 1 ms before.
	sed -i -E 's/dyad_setUpdateTimeout\(0\.001f\);[^\n]*/dyad_setUpdateTimeout(0.0f);   \/\/ AIGP build_sitl.sh: was 0.5f; polled, the wait is outside the dyad lock/' "$C"
	perl -0pi -e 's/(        dyad_update\(\);\n        pthread_mutex_unlock\(&tcpDyadLock\);\n)/$1        delayMicroseconds_real(200);   \/\/ AIGP build_sitl.sh: poll dyad, then wait outside the lock\n/' "$C"
	grep -q 'AIGP build_sitl.sh: poll dyad, then wait outside the lock' "$C" && grep -q 'dyad_setUpdateTimeout(0.0f)' "$C" \
		|| { echo "build_sitl.sh: $C did not take the dyad poll patch" >&2; exit 1; }
	echo "patched $C: dyad polled, the TCP thread waits outside the lock"
	CLEAN=1
fi
if ! grep -q 'AIGP build_sitl.sh: a receiver takes' "$T"; then
	# a serial receiver takes its bytes through the port's rxCallback, as a UART's interrupt hands
	# them over (serial_uart_hal.c); the TCP port stored the callback and never called it, so
	# CRSF on a SITL port heard nothing (RX_FAILSAFE)
	perl -0pi -e 's/(void tcpDataIn\(tcpPort_t \*instance, uint8_t\* ch, int size\)\n\{\n    tcpPort_t \*s = \(tcpPort_t \*\)instance;\n)/$1    if (s->port.rxCallback) {   \/\/ AIGP build_sitl.sh: a receiver takes each byte as a UART interrupt gives it\n        while (size--) {\n            s->port.rxCallback(*(ch++), s->port.rxCallbackData);\n        }\n        return;\n    }\n/' "$T"
	grep -q 'AIGP build_sitl.sh' "$T" || { echo "build_sitl.sh: $T did not take the rxCallback patch" >&2; exit 1; }
	echo "patched $T: rxCallback"
	CLEAN=1
fi
if ! grep -q 'AIGP dshot.patch' "$H"; then
	git apply "$PATCH_DSHOT" || { echo "build_sitl.sh: $PATCH_DSHOT does not apply on these patches" >&2; exit 1; }
	echo "patched: tools/betaflight/dshot.patch (DShot, its telemetry from the packet, the RPM filter, dynamic idle and notch)"
	CLEAN=1
fi
if [ "$LOCKSTEP" = 1 ] && ! grep -q 'define SIMULATOR_LOCKSTEP' "$H"; then
	git apply "$PATCH_LOCKSTEP" || { echo "build_sitl.sh: $PATCH_LOCKSTEP does not apply on these patches" >&2; exit 1; }
	echo "patched: tools/betaflight/lockstep.patch (SIMULATOR_LOCKSTEP)"
	CLEAN=1
fi
git --no-pager diff --stat

if [ "$CLEAN" = 1 ]; then make TARGET=SITL clean; fi
make TARGET=SITL -j"$JOBS"
ls -la obj/main/betaflight_SITL.elf
