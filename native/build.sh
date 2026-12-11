#!/usr/bin/env bash
# Build the native (C++) modules for THIS machine's Python, into flight_client/.
#
#   native/build.sh                 all eight modules
#   native/build.sh eskf            _eskf15_native   (native/eskf/*.cpp, Eigen)
#   native/build.sh detector        _gate_native     (native/detector/*.cpp, OpenCV)
#   native/build.sh detector_v2     _gate_v2_native  (native/detector_v2/*.cpp + the classical
#                                   detector's native/detector/detect.cpp, whose _red_gate_mask
#                                   the v2 path REUSES so the two masks cannot drift; OpenCV)
#   native/build.sh fc_link         _fc_link_native  (native/fc_link/*.cpp: the MSP driver, the
#                                   poller, the RC transmitter with the stall guard; POSIX
#                                   termios and threads, no other library)
#   native/build.sh control         _control_native  (native/control/*.cpp: the guidance and
#                                   control laws, stage 3 of the C++ port; no library)
#   native/build.sh logging         _log_native      (native/logging/*.cpp: the .aigplog sink,
#                                   the pre-roll ring, the run directories; stage 5; no library)
#   native/build.sh sequencer       _sequencer_native (native/sequencer/*.cpp: the control tick, the
#                                   phase machine, PREFLIGHT's verdict; stage 6; no library)
#   native/build.sh gate_net        _gate_net_native (native/gate_net/*.cpp: the learned corner
#                                   detector on TensorRT, gnet::LearnedFrameDriver; OpenCV,
#                                   TensorRT 10 and the CUDA runtime, skipped with a line by
#                                   `all` when there is no TensorRT; --trt-root)
#   native/build.sh camera          _camera_native   (native/camera/*.cpp + native/recording: the
#                                   image sources and the run's video recording; stage 5;
#                                   OpenCV and GStreamer's development files, skipped with a
#                                   line when pkg-config has no gstreamer-1.0)
#   native/build.sh sim_camera      _sim_camera_native (native/sim_camera/*.cpp: the SIMULATOR's
#                                   camera stage -- lens, rolling shutter, exposure, sensor --
#                                   between Gazebo's render and the detector; OpenCV. Not in
#                                   `all`: nothing on a board uses it)
#   native/build.sh gsc             _gsc_native      (native/gsc/*.cpp: GSC, the out-of-frame net's chain --
#                                   keep + group, IPPE RANSAC, Cauchy LM, solve, print, E2g, E2h, NN,
#                                   R0', with numpy's own random draws (np_random.hpp); OpenCV + Eigen
#                                   + numpy's LAPACK. Not in `all`: the offline tools load it (the live gsc_node links native/gsc itself). With nvcc (--cuda auto|1)
#                                   also native/gsc/cuda/gsc_cuda.cu for --cuda-archs (default "87 89"):
#                                   the CUDA path, off until set_cuda(True) (gsc_cuda.hpp);
#                                   without nvcc or with --cuda 0 the stub, the CPU path only)
#
# Options, before the module's name. No environment variable is read (2026-10-02: the options
# below were OUT, PYTHON, CXX, EXTRA_CXXFLAGS, NVCC, GATE_V2_CUDA and GATE_V2_CUDA_ARCHS until
# then; a variable left in a shell changed a build without a word):
#   --python python3.10             another interpreter (the module is per Python ABI)
#   --out DIR                       where the modules are written (default flight_client/)
#   --cxx g++-12                    another compiler (default g++)
#   --cxxflags "-g -O1"             more compiler flags, after the fixed ones
#   --cuda 1                        compile native/detector_v2/cuda/mask_cuda.cu with nvcc
#                                   (--nvcc PATH, default /usr/local/cuda/bin/nvcc, then PATH)
#                                   for sm_87 (Orin) and sm_89 (this laptop); --cuda-archs
#                                   "87 89" picks other architectures. Links it into the module.
#   --cuda 0                        the CPU stub instead: mask_cuda_stub.cpp, every gv2::gpu
#                                   entry point returns false and the CPU path runs, as it
#                                   always has.
#   --cuda auto                     the default since 2026-09-20: the kernels when nvcc
#                                   is on this machine (Frodo since that day), the stub when it
#                                   is not. It is what `sync-drone.sh push` runs on the board,
#                                   so a push no longer replaces a CUDA module with the stub
#                                   without a word -- which it did every time (DEPLOY_V2_JETSON
#                                   3b). The kernels are integer-exact and the digest is the
#                                   same either way; DET_V2_GPU=0 turns them off at run time.
#   --trt-root DIR                  TensorRT for native/build.sh gate_net (_gate_net_native, the
#                                   learned detector's runtime) when it is not in the system's
#                                   places: DIR/include, DIR/lib or DIR/tensorrt_libs, and the CUDA
#                                   runtime in DIR/nvidia/cuda_runtime (the pip wheels' layout;
#                                   docs/learned/RUNTIME.md). The board needs no option.
#   --if-changed                    skip a module whose sources, headers, flags and
#                                   compiler are unchanged since its last build (a hash, not
#                                   file times: the boards have no RTC). sync-drone.sh push uses it.
#
# Needs only g++ and the headers: pybind11 and Eigen are vendored in native/third_party (the
# boards have no internet), OpenCV comes from the system (pkg-config opencv4; the boards'
# NVIDIA 4.8.0, this laptop's Ubuntu 4.5.4 -- the same library the system python3-opencv
# links, so Python and C++ can be compared exactly under python3 -s).
#
# Numerics: -ffp-contract=off so the compiler never fuses a*b+c (GCC does by default on
# aarch64); Python never fuses either. No -ffast-math, no -march=native.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HERE/../flight_client
PY=python3
CXX=g++
EXTRA_CXXFLAGS=
NVCC=/usr/local/cuda/bin/nvcc
GATE_V2_CUDA=auto
GATE_V2_CUDA_ARCHS="87 89"
IF_CHANGED=0
TRT_ROOT=
USAGE="usage: native/build.sh [--if-changed] [--out DIR] [--python PY] [--cxx CXX] [--cxxflags FLAGS]
                       [--cuda auto|0|1] [--cuda-archs \"87 89\"] [--nvcc PATH] [--trt-root DIR]
                       [eskf|detector|detector_v2|fc_link|control|logging|camera|sequencer|gate_net|sim_camera|sim|gsc|all]"
what=all
while [ $# -gt 0 ]; do
	case $1 in
		--if-changed) IF_CHANGED=1 ;;
		--out) OUT=$2; shift ;;
		--python) PY=$2; shift ;;
		--cxx) CXX=$2; shift ;;
		--cxxflags) EXTRA_CXXFLAGS=$2; shift ;;
		--cuda) GATE_V2_CUDA=$2; shift ;;
		--cuda-archs) GATE_V2_CUDA_ARCHS=$2; shift ;;
		--nvcc) NVCC=$2; shift ;;
		--trt-root) TRT_ROOT=$2; shift ;;
		-h|--help) echo "$USAGE"; exit 0 ;;
		-*) echo "native/build.sh: unknown option $1"; echo "$USAGE"; exit 2 ;;
		*) what=$1 ;;
	esac
	shift
done
case $GATE_V2_CUDA in auto|0|1) ;; *) echo "native/build.sh: --cuda $GATE_V2_CUDA (auto, 0 or 1)"; exit 2 ;; esac
PYINC=$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['include'])")
EXT=$("$PY" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
CXXFLAGS=(-O3 -std=c++17 -shared -fPIC -fvisibility=hidden -ffp-contract=off -DNDEBUG
          -Wall -Wextra -Wno-unused-parameter -Wno-maybe-uninitialized
          -I"$PYINC" -I"$HERE/third_party/pybind11/include" -I"$HERE/common")
[ -n "$EXTRA_CXXFLAGS" ] && CXXFLAGS+=($EXTRA_CXXFLAGS)

# The vendored Eigen goes in with -idirafter, NOT -I: third_party/eigen3 holds a file called
# VERSION beside Eigen/, and on a case-insensitive filesystem (the repo checked out on a Windows
# drive and built through WSL on /mnt/c) an -I on that directory makes pybind11's
# `#include <version>` find VERSION instead of libstdc++'s header, and nothing compiles.
# -idirafter is searched after the standard system directories, where no Eigen lives
# (Ubuntu and JetPack both put it in /usr/include/eigen3, which is not on the default path),
# so the vendored copy is still the one used and a case-sensitive build is unchanged.
opencv_flags() {
	if pkg-config --exists opencv4 2>/dev/null; then
		pkg-config --cflags --libs opencv4
	else
		echo "-I/usr/include/opencv4 -lopencv_core -lopencv_imgproc -lopencv_calib3d"
	fi
}

# The include flags only, for nvcc's compile-only pass over mask_cuda.cu (-l / -L would be
# handed to a link step that -c never runs).
opencv_cflags() {
	if pkg-config --exists opencv4 2>/dev/null; then
		pkg-config --cflags opencv4
	else
		echo "-I/usr/include/opencv4"
	fi
}

build() {    # name srcdir extra-flags...   ($EXTRA_SRCS: sources from OTHER directories)
	local name=$1 dir=$2; shift 2
	local extra=(${EXTRA_SRCS[@]+"${EXTRA_SRCS[@]}"})
	local srcs=() f
	# test_*.cpp are standalone test programs, each with its own main(): never part of a module
	for f in "$HERE/$dir"/*.cpp; do [[ "$(basename "$f")" == test_* ]] || srcs+=("$f"); done
	srcs+=(${extra[@]+"${extra[@]}"})
	[ -e "${srcs[0]}" ] || { echo "$name: no sources in native/$dir, skipped"; return 0; }
	local so="$OUT/$name$EXT" stamp hash
	stamp="$so.build-hash"
	hash=$( { cat "$HERE/$dir"/*.[ch]pp ${extra[@]+"${extra[@]}"} ${EXTRA_HASH[@]+"${EXTRA_HASH[@]}"} "$HERE"/common/* 2>/dev/null;
	          echo "${CXXFLAGS[*]} $* $CXX";
	          "$CXX" --version | head -1; } | sha256sum | cut -d' ' -f1)
	if [ "$IF_CHANGED" = 1 ] && [ -f "$so" ] && [ "$(cat "$stamp" 2>/dev/null)" = "$hash" ]; then
		echo "$name: up to date"; return 0
	fi
	local t0=$SECONDS
	rm -f "$stamp" "$so"                   # a failed build leaves NO module, never a stale one
	"$CXX" "${CXXFLAGS[@]}" "${srcs[@]}" "$@" -o "$so.tmp"
	mv -f "$so.tmp" "$so"
	echo "$hash" > "$stamp"
	echo "$name -> $(realpath --relative-to="$HERE/.." "$so") ($((SECONDS - t0)) s)"
}

# --- the optional GPU dense stage (native/detector_v2/cuda/mask_cuda.hpp) ----------------
# An nvcc on the machine and --cuda not 0: mask_cuda.cu is compiled to an object under
# native/detector_v2/cuda/build/ and linked into _gate_v2_native, and -DGATE_V2_CUDA=1 goes
# to the C++ sources too. No nvcc, or --cuda 0: mask_cuda_stub.cpp joins the sources
# and NOTHING else about the command line changes. The kernels are integer-exact ports of
# the CPU law and the CPU stays the fallback, so this switch is a speed knob, never a
# behaviour one. No option used to mean the stub, and `sync-drone.sh push` gives none, so
# every push silently rebuilt a CUDA board CPU-only; the default is auto now (header above).
CUDA_FLAGS=()
cuda_setup() {
	local cdir="$HERE/detector_v2/cuda"
	CUDA_FLAGS=()
	local want=$GATE_V2_CUDA
	if [ "$want" = 0 ]; then
		EXTRA_SRCS+=("$cdir/mask_cuda_stub.cpp" "$cdir/lane_cuda_stub.cpp"); return 0
	fi
	local nvcc
	nvcc=$(command -v "$NVCC" 2>/dev/null || command -v nvcc 2>/dev/null || true)
	if [ -z "$nvcc" ]; then
		[ "$want" = 1 ] && echo "--cuda 1 but no nvcc (tried $NVCC and PATH); building the CPU stub instead"
		EXTRA_SRCS+=("$cdir/mask_cuda_stub.cpp" "$cdir/lane_cuda_stub.cpp"); return 0
	fi
	echo "_gate_v2_native: with the CUDA dense stage ($(basename "$nvcc"), --cuda $GATE_V2_CUDA)"
	# Orin NX (the deployment target) is sm_87 and this laptop's RTX 4090 is sm_89, so both
	# go in by default; --cuda-archs "87 89" overrides the list. Each one is probed with
	# an empty compile and dropped if this nvcc has retired it (CUDA drops old architectures
	# every few releases), and a list that ends up empty falls back to the local device.
	local archs="$GATE_V2_CUDA_ARCHS"
	local probe a; probe=$(mktemp -d)
	: > "$probe/probe.cu"
	local arch=()
	for a in $archs; do
		if "$nvcc" -gencode arch=compute_$a,code=sm_$a -std=c++17 -c "$probe/probe.cu" \
			-o "$probe/probe.o" >/dev/null 2>&1; then
			arch+=(-gencode arch=compute_$a,code=sm_$a)
		else
			echo "$(basename "$nvcc") cannot target sm_$a; leaving it out"
		fi
	done
	rm -rf "$probe"
	[ ${#arch[@]} -gt 0 ] || arch=(-arch=native)
	local obj="$cdir/build/mask_cuda.o" stamp h
	mkdir -p "$cdir/build"
	local nvflags=(-O3 -std=c++17 -Xcompiler -fPIC -Xcompiler -fvisibility=hidden
	               -DGATE_V2_CUDA=1 "${arch[@]}")
	stamp="$obj.build-hash"
	h=$( { cat "$cdir/mask_cuda.cu" "$cdir/mask_cuda.hpp" "$cdir/comps_cuda.cuh";
	       echo "${nvflags[*]} $(opencv_cflags)";
	       "$nvcc" --version | tail -1; } | sha256sum | cut -d' ' -f1)
	if [ ! -f "$obj" ] || [ "$(cat "$stamp" 2>/dev/null)" != "$h" ]; then
		local t0=$SECONDS
		rm -f "$stamp" "$obj"
		"$nvcc" "${nvflags[@]}" $(opencv_cflags) -c "$cdir/mask_cuda.cu" -o "$obj"
		echo "$h" > "$stamp"
		echo "mask_cuda.cu -> native/detector_v2/cuda/build/mask_cuda.o (${arch[*]}, $((SECONDS - t0)) s)"
	fi
	local cudalib; cudalib=$(dirname "$(dirname "$nvcc")")/lib64
	# the classical lane's chamfer maps (lane_cuda.hpp), the same way
	local lobj="$cdir/build/lane_cuda.o" lstamp lh
	lstamp="$lobj.build-hash"
	lh=$( { cat "$cdir/lane_cuda.cu" "$cdir/lane_cuda.hpp";
	        echo "${nvflags[*]} -fmad=false $(opencv_cflags)";
	        "$nvcc" --version | tail -1; } | sha256sum | cut -d' ' -f1)
	if [ ! -f "$lobj" ] || [ "$(cat "$lstamp" 2>/dev/null)" != "$lh" ]; then
		local t1=$SECONDS
		rm -f "$lstamp" "$lobj"
		"$nvcc" "${nvflags[@]}" -fmad=false $(opencv_cflags) -c "$cdir/lane_cuda.cu" -o "$lobj"
		echo "$lh" > "$lstamp"
		echo "lane_cuda.cu -> native/detector_v2/cuda/build/lane_cuda.o (${arch[*]}, $((SECONDS - t1)) s)"
	fi
	CUDA_FLAGS=(-DGATE_V2_CUDA=1 "$obj" "$lobj" -L"$cudalib" -lcudart -Wl,-rpath,"$cudalib")
	EXTRA_HASH=("$cdir/mask_cuda.cu" "$cdir/mask_cuda.hpp" "$cdir/comps_cuda.cuh" "$cdir/lane_cuda.cu" "$cdir/lane_cuda.hpp")
}


# --- the simulator camera stage on CUDA (native/sim_camera/cuda) -------------------------------
# An nvcc on the machine: camera_stage_cuda.cu to an object linked into _sim_camera_native (the
# closed loop's GpuStage); none: camera_stage_cuda_stub.cpp, whose GpuStage refuses to construct and
# whose gpu_available() says why. The CPU Stage is in the module either way (the reference).
simcam_cuda_setup() {
	local cdir="$HERE/sim_camera/cuda" nvcc
	CUDA_FLAGS=()
	nvcc=$(command -v "$NVCC" 2>/dev/null || command -v nvcc 2>/dev/null || true)
	if [ -z "$nvcc" ] || [ "$GATE_V2_CUDA" = 0 ]; then
		echo "_sim_camera_native: no nvcc, the CPU stage only (GpuStage refuses)"
		EXTRA_SRCS+=("$cdir/camera_stage_cuda_stub.cpp"); return 0
	fi
	local obj="$cdir/build/camera_stage_cuda.o" stamp h
	mkdir -p "$cdir/build"
	local nvflags=(-O3 -std=c++17 -Xcompiler -fPIC -Xcompiler -fvisibility=hidden -arch=native)
	stamp="$obj.build-hash"
	h=$( { cat "$cdir/camera_stage_cuda.cu" "$HERE/sim_camera/camera_stage.hpp";
	       echo "${nvflags[*]} $(opencv_cflags)"; "$nvcc" --version | tail -1; } | sha256sum | cut -d' ' -f1)
	if [ ! -f "$obj" ] || [ "$(cat "$stamp" 2>/dev/null)" != "$h" ]; then
		local t0=$SECONDS
		rm -f "$stamp" "$obj"
		"$nvcc" "${nvflags[@]}" $(opencv_cflags) -c "$cdir/camera_stage_cuda.cu" -o "$obj"
		echo "$h" > "$stamp"
		echo "camera_stage_cuda.cu -> native/sim_camera/cuda/build/camera_stage_cuda.o ($((SECONDS - t0)) s)"
	fi
	local cudalib; cudalib=$(dirname "$(dirname "$nvcc")")/lib64
	CUDA_FLAGS=("$obj" -L"$cudalib" -lcudart -Wl,-rpath,"$cudalib")
	EXTRA_HASH=("$cdir/camera_stage_cuda.cu")
}
# --- _gsc_native's CUDA path (native/gsc/cuda: gsc_cuda.cu, "GPU proposes, CPU certifies") ------------------------------
# nvcc and --cuda not 0: gsc_cuda.cu to an object under native/gsc/cuda/build/ for each --cuda-archs architecture this nvcc
# can target (default "87 89": the Orin NX's sm_87 and this laptop's sm_89; probed as cuda_setup does), linked with the CUDA
# runtime. Otherwise gsc_cuda_stub.cpp (the CPU path only). The CUDA path is chosen at run time (set_cuda(True))
# and gives the CPU path's outputs bit for bit.
GSC_CUDA_FLAGS=()
gsc_cuda_setup() {
	local cdir="$HERE/gsc/cuda" nvcc
	GSC_CUDA_FLAGS=()
	nvcc=$(command -v "$NVCC" 2>/dev/null || command -v nvcc 2>/dev/null || true)
	if [ -z "$nvcc" ] || [ "$GATE_V2_CUDA" = 0 ]; then
		[ "$GATE_V2_CUDA" = 1 ] && echo "--cuda 1 but no nvcc (tried $NVCC and PATH); _gsc_native CPU only"
		echo "_gsc_native: the CPU path only (gsc_cuda_stub.cpp)"
		EXTRA_SRCS+=("$cdir/gsc_cuda_stub.cpp" "$cdir/gsc_fast_stub.cpp"); EXTRA_HASH+=("$cdir/gsc_cu.hpp" "$cdir/gsc_fast.hpp"); return 0
	fi
	local probe a arch=(); probe=$(mktemp -d)
	: > "$probe/probe.cu"
	for a in $GATE_V2_CUDA_ARCHS; do
		if "$nvcc" -gencode arch=compute_$a,code=sm_$a -std=c++17 -c "$probe/probe.cu" -o "$probe/probe.o" >/dev/null 2>&1; then
			arch+=(-gencode arch=compute_$a,code=sm_$a)
		else
			echo "$(basename "$nvcc") cannot target sm_$a; leaving it out of _gsc_native"
		fi
	done
	rm -rf "$probe"
	[ ${#arch[@]} -gt 0 ] || arch=(-arch=native)
	local obj="$cdir/build/gsc_cuda.o" stamp h
	mkdir -p "$cdir/build"
	local nvflags=(-O3 -std=c++17 -Xcompiler -fPIC -Xcompiler -fvisibility=hidden "${arch[@]}")
	stamp="$obj.build-hash"
	h=$( { cat "$cdir/gsc_cuda.cu" "$cdir/gsc_cu.hpp"; echo "${nvflags[*]}"; "$nvcc" --version | tail -1; } | sha256sum | cut -d' ' -f1)
	if [ ! -f "$obj" ] || [ "$(cat "$stamp" 2>/dev/null)" != "$h" ]; then
		local t0=$SECONDS
		rm -f "$stamp" "$obj"
		"$nvcc" "${nvflags[@]}" -c "$cdir/gsc_cuda.cu" -o "$obj"
		echo "$h" > "$stamp"
		echo "gsc_cuda.cu -> native/gsc/cuda/build/gsc_cuda.o (${arch[*]}, $((SECONDS - t0)) s)"
	fi
	# the real-time kernels (gsc_fast.cu, FP32, no certification: gsc_fastpath.hpp)
	local fobj="$cdir/build/gsc_fast.o" fstamp fh
	fstamp="$fobj.build-hash"
	fh=$( { cat "$cdir/gsc_fast.cu" "$cdir/gsc_fast.hpp"; echo "${nvflags[*]}"; "$nvcc" --version | tail -1; } | sha256sum | cut -d' ' -f1)
	if [ ! -f "$fobj" ] || [ "$(cat "$fstamp" 2>/dev/null)" != "$fh" ]; then
		local t1=$SECONDS
		rm -f "$fstamp" "$fobj"
		"$nvcc" "${nvflags[@]}" -c "$cdir/gsc_fast.cu" -o "$fobj"
		echo "$fh" > "$fstamp"
		echo "gsc_fast.cu -> native/gsc/cuda/build/gsc_fast.o (${arch[*]}, $((SECONDS - t1)) s)"
	fi
	local cudalib; cudalib=$(dirname "$(dirname "$nvcc")")/lib64
	GSC_CUDA_FLAGS=("$obj" "$fobj" -L"$cudalib" -lcudart -Wl,-rpath,"$cudalib")
	EXTRA_HASH+=("$cdir/gsc_cuda.cu" "$cdir/gsc_cu.hpp" "$cdir/gsc_fast.cu" "$cdir/gsc_fast.hpp")
}

# --- TensorRT for _gate_net_native (native/gate_net, the learned detector's runtime) ------------
# The board (JetPack 6.2: TensorRT 10.3 in /usr/include|lib/aarch64-linux-gnu, CUDA 12.6 in
# /usr/local/cuda) needs no option. A laptop gives --trt-root DIR: DIR/include holds the TensorRT
# headers, DIR/lib or DIR/tensorrt_libs libnvinfer.so*, and DIR/nvidia/cuda_runtime the CUDA runtime
# the libraries were built against (the pip wheels' layout: docs/learned/RUNTIME.md). No TensorRT:
# the module is skipped with a message, as _camera_native is without GStreamer, and the learned
# mode's `trt` backend refuses at PREFLIGHT (the `ort` backend needs no module).
TRT_FLAGS=()
trt_setup() {
	local d inc= lib= cinc= clib= nv cr
	for d in ${TRT_ROOT:+"$TRT_ROOT/include"} /usr/include/aarch64-linux-gnu /usr/include/x86_64-linux-gnu \
	         /usr/include /usr/local/TensorRT/include; do
		[ -f "$d/NvInferRuntime.h" ] && { inc=$d; break; }
	done
	for d in ${TRT_ROOT:+"$TRT_ROOT/lib" "$TRT_ROOT/tensorrt_libs"} /usr/lib/aarch64-linux-gnu \
	         /usr/lib/x86_64-linux-gnu /usr/local/TensorRT/lib; do
		ls "$d"/libnvinfer.so* >/dev/null 2>&1 && { lib=$d; break; }
	done
	for d in ${TRT_ROOT:+"$TRT_ROOT/nvidia/cuda_runtime"} /usr/local/cuda; do
		if [ -f "$d/include/cuda_runtime_api.h" ]; then
			cinc=$d/include
			if [ -d "$d/lib64" ]; then clib=$d/lib64; else clib=$d/lib; fi
			break
		fi
	done
	[ -n "$inc" ] && [ -n "$lib" ] && [ -n "$cinc" ] || return 1
	nv=$(ls "$lib"/libnvinfer.so "$lib"/libnvinfer.so.[0-9]* 2>/dev/null | head -1)
	cr=$(ls "$clib"/libcudart.so "$clib"/libcudart.so.[0-9]* 2>/dev/null | head -1)
	[ -n "$nv" ] && [ -n "$cr" ] || return 1
	TRT_FLAGS=(-I"$cinc")
	# the pip runtime wheel has no crt/ (cuda_runtime_api.h includes crt/host_defines.h): the nvcc
	# wheel's include/ carries it (docs/learned/RUNTIME.md section 5); the toolkit has it beside cinc
	[ -f "$cinc/crt/host_defines.h" ] || { [ -n "$TRT_ROOT" ] && [ -d "$TRT_ROOT/nvidia/cuda_nvcc/include/crt" ] &&
		TRT_FLAGS+=(-I"$TRT_ROOT/nvidia/cuda_nvcc/include"); }
	case $inc in /usr/include|/usr/include/*-linux-gnu) ;; *) TRT_FLAGS+=(-I"$inc") ;; esac
	TRT_FLAGS+=(-L"$lib" "-l:$(basename "$nv")" -L"$clib" "-l:$(basename "$cr")"
	            -Wl,-rpath,"$lib" -Wl,-rpath,"$clib")
	echo "_gate_net_native: TensorRT headers $inc, libnvinfer $nv, CUDA runtime $cr"
}

EXTRA_SRCS=()
EXTRA_HASH=()
case $what in
	# -l:liblapack.so.3: numpy's own LAPACK, for the map fusion's eigh (dsyevd: the partial rows' bias map, the row covariance)
	eskf|all) build _eskf15_native eskf -idirafter "$HERE/third_party/eigen3" -DEIGEN_DONT_PARALLELIZE -l:liblapack.so.3 ;;&
	detector|all) build _gate_native detector -idirafter "$HERE/third_party/eigen3" $(opencv_flags) ;;&
	detector_v2|all)
		# detect.cpp carries gn::Core::red_gate_mask (and nothing that calls another
		# translation unit), so the v2 module links it instead of re-porting the mask.
		# observe.cpp + chamfer.cpp join it for the COMPLETE-BLOB path
		# (native/detector_v2/corners_complete.cpp): on a whole gate ring v2 must produce the
		# classical detector's regime-1 answer, so it calls the classical functions themselves
		# -- gn::Core::quad_corners_from_contour and ::refine_quad_edges -- instead of carrying
		# a second copy of them that could drift. chamfer.cpp is there only because observe.cpp
		# references Core::chamfer_observe; nothing in v2 calls it.
		EXTRA_SRCS=("$HERE/detector/detect.cpp" "$HERE/detector/observe.cpp" \
		            "$HERE/detector/chamfer.cpp")
		# ... and native/detector_v2/cuda contributes exactly one file: mask_cuda.cu compiled by
		# nvcc (--cuda 1), or mask_cuda_stub.cpp compiled by g++ with everything else (the
		# default), which is the only difference the switch makes to this command line.
		cuda_setup
		# -l:liblapack.so.3: numpy's own LAPACK (the system's; dgelsd for the stage-4 partial
		# solve, frame_v2.cpp), by its runtime name so no -dev package is needed
		build _gate_v2_native detector_v2 -idirafter "$HERE/third_party/eigen3" $(opencv_flags) \
			${CUDA_FLAGS[@]+"${CUDA_FLAGS[@]}"} -l:liblapack.so.3
		EXTRA_SRCS=(); EXTRA_HASH=(); CUDA_FLAGS=() ;;&
	fc_link|all) build _fc_link_native fc_link -pthread ;;&
	control|all)
		# --course-law se3: the guidance's geometric tracker and its flatness (native/control/traj, Eigen)
		EXTRA_SRCS=("$HERE/control/traj/se3_tracker.cpp" "$HERE/control/traj/flatness.cpp")
		EXTRA_HASH=("$HERE/control/traj/se3_tracker.hpp" "$HERE/control/traj/flatness.hpp")
		build _control_native control -I"$HERE" -idirafter "$HERE/third_party/eigen3"
		EXTRA_SRCS=(); EXTRA_HASH=() ;;&
	logging|all) build _log_native logging -pthread ;;&
	camera|all)
		if pkg-config --exists gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0 2>/dev/null; then
			# the recording (native/recording) is fed by the camera, and MkvSource reads a run's
			# frame stamps with the log's reader (native/logging/topic_log.cpp)
			EXTRA_SRCS=("$HERE/recording/video_recorder.cpp" "$HERE/logging/topic_log.cpp")
			EXTRA_HASH=("$HERE/recording/video_recorder.hpp" "$HERE/logging/topic_log.hpp")
			build _camera_native camera $(opencv_flags) -lopencv_videoio \
				$(pkg-config --cflags --libs gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0) -pthread
			EXTRA_SRCS=(); EXTRA_HASH=()
		else
			echo "_camera_native: no GStreamer development files (pkg-config gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0;" \
			     "apt: libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev), skipped"
		fi ;;&
	sequencer|all)
		EXTRA_HASH=("$HERE/control/pynum.hpp" "$HERE/logging/topic_log.hpp")
		build _sequencer_native sequencer
		EXTRA_HASH=() ;;&
	gate_net|all)
		if trt_setup; then
			build _gate_net_native gate_net $(opencv_flags) ${TRT_FLAGS[@]+"${TRT_FLAGS[@]}"}
		elif [ "$what" = gate_net ]; then
			echo "_gate_net_native: no TensorRT (NvInferRuntime.h + libnvinfer + the CUDA runtime) found;" \
			     "give --trt-root DIR (docs/learned/RUNTIME.md)"; exit 1
		else
			echo "_gate_net_native: no TensorRT development files, skipped (the learned mode's ort backend needs none)"
		fi
		TRT_FLAGS=() ;;&
	gsc)
		# _gsc_native: native/gsc/*.cpp, OpenCV calib3d (IPPE, Rodrigues, undistortPoints), imgproc (the print scorer's blurs),
		# imgcodecs (the print template png), the vendored Eigen, -l:liblapack.so.3 (numpy's LAPACK: the RANSAC strata's dgesdd)
		EXTRA_SRCS=(); EXTRA_HASH=(); gsc_cuda_setup
		build _gsc_native gsc -idirafter "$HERE/third_party/eigen3" -DEIGEN_DONT_PARALLELIZE $(opencv_flags) -lopencv_imgcodecs -l:liblapack.so.3 -pthread ${GSC_CUDA_FLAGS[@]+"${GSC_CUDA_FLAGS[@]}"} ;;
	sim)
		# _sim_native (native/sim/*.cpp: the SIMULATOR quadcopter and corner camera for the
		# virtual-clock bench, tools/sim_racing/robust_bench.py). Not in all: no board uses it.
		# The corner camera runs the classical detector PnP (gn::Core), the plant the rate curve.
		EXTRA_SRCS=("$HERE/control/control_core.cpp" "$HERE/detector/detect.cpp" "$HERE/detector/observe.cpp" \
		            "$HERE/detector/chamfer.cpp")
		build _sim_native sim -idirafter "$HERE" -idirafter "$HERE/third_party/eigen3" $(opencv_flags)
		EXTRA_SRCS=() ;;
	sim_camera) EXTRA_SRCS=(); EXTRA_HASH=(); simcam_cuda_setup
		build _sim_camera_native sim_camera $(opencv_flags) -pthread "${CUDA_FLAGS[@]}" ;;
	eskf|detector|detector_v2|fc_link|control|logging|camera|sequencer|gate_net|sim|gsc|all) ;;
	*) echo "$USAGE"; exit 2 ;;
esac
