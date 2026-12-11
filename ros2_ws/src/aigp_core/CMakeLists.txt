# aigp_core: the stack's C++ library for the ROS 2 nodes (stage R1). The sources are the
# repository's native/ tree -- the same files native/build.sh compiles into the Python modules,
# minus the bindings (*_native.cpp, *_bind.cpp) -- with the same numerics flags: -O3,
# -ffp-contract=off, no -march=native, no fast-math (native/build.sh says why). Nothing is copied:
# a node and a Python module are built from one file.
cmake_minimum_required(VERSION 3.8)
project(aigp_core LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d videoio)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GST REQUIRED IMPORTED_TARGET gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0)

get_filename_component(NATIVE "${CMAKE_CURRENT_SOURCE_DIR}/../../../native" ABSOLUTE)
if(NOT EXISTS "${NATIVE}/build.sh")
	message(FATAL_ERROR "aigp_core: the repository's native/ tree is expected at ${NATIVE}")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
	set(CMAKE_CXX_FLAGS_${cfg} "")
endforeach()

file(GLOB V2_SRCS CONFIGURE_DEPENDS ${NATIVE}/detector_v2/*.cpp)
list(FILTER V2_SRCS EXCLUDE REGEX "gate_v2_native\.cpp$")
list(SORT V2_SRCS)

# v3_cuda (vision_node's parameter; docs/runbooks/fly-v3.md "V3 on the GPU"): V3's GPU stages -- the per-pixel passes
# (native/detector_v2/cuda/mask_cuda.hpp) and the classical lane's chamfer maps (cuda/lane_cuda.hpp). A CORE feature of the flight
# build (Neel 2026-11-17: "Can it instead fail if it can't find the cuda?"): with AIGP_CORE_CUDA ON (the default) a missing nvcc
# is a configure ERROR, never a quiet CPU build. The CPU stub (mask_cuda_stub.cpp, lane_cuda_stub.cpp) is built only on an
# explicit -DAIGP_CORE_CUDA=OFF, said loudly here; vision_node then refuses v3_cuda:=true at start (v3_cuda_startup_error).
option(AIGP_CORE_CUDA "compile V3's GPU stages (native/detector_v2/cuda/*.cu); OFF builds the CPU stub on purpose" ON)
# One -gencode per entry, the list native/build.sh uses: 87 = the Orin NX (JetPack 6.2, CUDA 12.6), 89 = the laptop's RTX 4090.
# A build made anywhere carries both; an nvcc that cannot target one fails the build (no architecture is dropped quietly).
set(AIGP_CORE_CUDA_ARCH "87 89" CACHE STRING "SM architectures for V3's kernels, one -gencode each (87: Orin NX; 89: RTX 4090)")
if(AIGP_CORE_CUDA_ARCH STREQUAL "native")                 # the default until 2026-11-17, still in an older build directory's cache
	set(AIGP_CORE_CUDA_ARCH "87 89" CACHE STRING "SM architectures for V3's kernels, one -gencode each (87: Orin NX; 89: RTX 4090)" FORCE)
	message(STATUS "aigp_core: AIGP_CORE_CUDA_ARCH 'native' (the old default) replaced by '87 89'")
endif()
set(V2_CUDA_SRC ${NATIVE}/detector_v2/cuda/mask_cuda_stub.cpp ${NATIVE}/detector_v2/cuda/lane_cuda_stub.cpp)
set(AIGP_CORE_CUDA_LINK "")
set(AIGP_CORE_GENCODE)
if(AIGP_CORE_CUDA)
	find_program(AIGP_CORE_NVCC nvcc HINTS /usr/local/cuda/bin)
	if(NOT AIGP_CORE_NVCC OR NOT EXISTS "${AIGP_CORE_NVCC}")
		message(FATAL_ERROR "aigp_core: AIGP_CORE_CUDA is ON (the default) but nvcc was not found (searched /usr/local/cuda/bin, "
			"then PATH; -DAIGP_CORE_NVCC=/path/to/nvcc names it). V3's GPU stages are part of the flight build: install CUDA, or "
			"configure with -DAIGP_CORE_CUDA=OFF to build the CPU stub ON PURPOSE (vision_node then refuses v3_cuda:=true).")
	endif()
	string(REPLACE " " ";" _archs "${AIGP_CORE_CUDA_ARCH}")
	foreach(a ${_archs})
		if(NOT a MATCHES "^[0-9]+$")
			message(FATAL_ERROR "aigp_core: AIGP_CORE_CUDA_ARCH entry '${a}': SM numbers like \"87 89\"")
		endif()
		list(APPEND AIGP_CORE_GENCODE -gencode arch=compute_${a},code=sm_${a})
	endforeach()
	if(NOT AIGP_CORE_GENCODE)
		message(FATAL_ERROR "aigp_core: AIGP_CORE_CUDA_ARCH is empty")
	endif()
	get_filename_component(AIGP_CORE_CUDA_ROOT ${AIGP_CORE_NVCC} DIRECTORY)
	get_filename_component(AIGP_CORE_CUDA_ROOT ${AIGP_CORE_CUDA_ROOT} DIRECTORY)
	set(OCV_INC_FLAGS)
	foreach(d ${OpenCV_INCLUDE_DIRS})
		list(APPEND OCV_INC_FLAGS -I${d})
	endforeach()
	set(MASK_CUDA_OBJ ${CMAKE_CURRENT_BINARY_DIR}/mask_cuda.o)
	# -fmad=false and the host's -ffp-contract=off: no multiply is fused into an add on either side (the chroma law's
	# floats must round as the CPU's do; the kernels also spell every operation with an __f*_rn intrinsic)
	add_custom_command(OUTPUT ${MASK_CUDA_OBJ}
		COMMAND ${AIGP_CORE_NVCC} -O3 -std=c++17 -fmad=false -Xcompiler -fPIC -Xcompiler -ffp-contract=off -DNDEBUG
			${AIGP_CORE_GENCODE} -I${NATIVE} ${OCV_INC_FLAGS} -c ${NATIVE}/detector_v2/cuda/mask_cuda.cu -o ${MASK_CUDA_OBJ}
		DEPENDS ${NATIVE}/detector_v2/cuda/mask_cuda.cu ${NATIVE}/detector_v2/cuda/mask_cuda.hpp
			${NATIVE}/detector_v2/cuda/comps_cuda.cuh VERBATIM)
	set_source_files_properties(${MASK_CUDA_OBJ} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
	# the classical lane's chamfer maps (native/detector_v2/cuda/lane_cuda.hpp; v3_fast() only): every float operation is
	# spelled as an __f*_rn intrinsic, so -fmad=false only keeps nvcc from fusing anything else
	set(LANE_CUDA_OBJ ${CMAKE_CURRENT_BINARY_DIR}/lane_cuda.o)
	add_custom_command(OUTPUT ${LANE_CUDA_OBJ}
		COMMAND ${AIGP_CORE_NVCC} -O3 -std=c++17 -fmad=false -Xcompiler -fPIC -Xcompiler -ffp-contract=off -DNDEBUG
			${AIGP_CORE_GENCODE} -I${NATIVE} ${OCV_INC_FLAGS} -c ${NATIVE}/detector_v2/cuda/lane_cuda.cu -o ${LANE_CUDA_OBJ}
		DEPENDS ${NATIVE}/detector_v2/cuda/lane_cuda.cu ${NATIVE}/detector_v2/cuda/lane_cuda.hpp VERBATIM)
	set_source_files_properties(${LANE_CUDA_OBJ} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
	set(V2_CUDA_SRC ${MASK_CUDA_OBJ} ${LANE_CUDA_OBJ})
	set(AIGP_CORE_CUDA_LINK -L${AIGP_CORE_CUDA_ROOT}/lib64 cudart -Wl,-rpath,${AIGP_CORE_CUDA_ROOT}/lib64)
	message(STATUS "aigp_core: V3's GPU stages on CUDA (${AIGP_CORE_NVCC}, ${AIGP_CORE_GENCODE})")
else()
	message(WARNING "
########################################################################
## aigp_core: -DAIGP_CORE_CUDA=OFF: V3's GPU stages are NOT built (the CPU stub).
## vision_node refuses v3_cuda:=true; this is not a flight build.
########################################################################")
endif()

add_library(aigp_core STATIC
	${NATIVE}/eskf/eskf15_core.cpp ${NATIVE}/eskf/eskf15_orch.cpp ${NATIVE}/eskf/estimator.cpp
	${NATIVE}/eskf/map_fusion.cpp ${NATIVE}/eskf/fusion_host.cpp
	${NATIVE}/fc_link/fc_link_core.cpp ${NATIVE}/fc_link/serial_link.cpp
	${NATIVE}/control/control_core.cpp ${NATIVE}/control/guidance.cpp ${NATIVE}/control/course_build.cpp
	${NATIVE}/control/traj/se3_tracker.cpp ${NATIVE}/control/traj/flatness.cpp
	${NATIVE}/logging/topic_log.cpp
	${NATIVE}/sequencer/sequencer_core.cpp ${NATIVE}/sequencer/preflight.cpp
	${NATIVE}/camera/mkv_source.cpp ${NATIVE}/camera/gst_camera.cpp
	${NATIVE}/recording/video_recorder.cpp
	${NATIVE}/detector/detect.cpp ${NATIVE}/detector/observe.cpp ${NATIVE}/detector/chamfer.cpp
	${V2_SRCS} ${V2_CUDA_SRC}
	${NATIVE}/sim/quad_plant.cpp ${NATIVE}/sim/bf_sitl.cpp ${NATIVE}/sim/contact.cpp
	${NATIVE}/sim/rigid_body.cpp ${NATIVE}/sim/rotor.cpp ${NATIVE}/sim/motor.cpp ${NATIVE}/sim/battery.cpp
	${NATIVE}/sim/aero.cpp ${NATIVE}/sim/plant.cpp ${NATIVE}/sim/sensors/imu.cpp ${NATIVE}/sim/plant_file.cpp
	${NATIVE}/sim/corner_sensor.cpp ${NATIVE}/sim/disturbance.cpp)
target_compile_options(aigp_core PRIVATE -O3 -fvisibility=default -ffp-contract=off -DNDEBUG
	-Wall -Wextra -Wno-unused-parameter -Wno-maybe-uninitialized -DEIGEN_DONT_PARALLELIZE)
# Eigen with -idirafter, never -I (native/build.sh: a VERSION file beside Eigen/ shadows <version>
# on a case-insensitive filesystem)
target_compile_options(aigp_core PUBLIC "SHELL:-idirafter \"${NATIVE}/third_party/eigen3\"" -ffp-contract=off)
target_include_directories(aigp_core PUBLIC
	$<BUILD_INTERFACE:${NATIVE}> $<BUILD_INTERFACE:${NATIVE}/common> ${OpenCV_INCLUDE_DIRS})
target_link_libraries(aigp_core PUBLIC ${OpenCV_LIBS} PkgConfig::GST ${AIGP_CORE_CUDA_LINK} pthread -l:liblapack.so.3)

install(TARGETS aigp_core EXPORT export_aigp_core ARCHIVE DESTINATION lib)

# the simulator's quadcopter (native/sim): colcon test --packages-select aigp_core
if(BUILD_TESTING)
	find_package(ament_cmake_gtest REQUIRED)
	ament_add_gtest(test_quad_plant test/test_quad_plant.cpp)
	target_link_libraries(test_quad_plant aigp_core)
	ament_add_gtest(test_guidance_se3 test/test_guidance_se3.cpp)
	target_link_libraries(test_guidance_se3 aigp_core)
	ament_add_gtest(test_rate_level test/test_rate_level.cpp)
	target_link_libraries(test_rate_level aigp_core)
	ament_add_gtest(test_lap_timer test/test_lap_timer.cpp)
	target_link_libraries(test_lap_timer aigp_core)
	ament_add_gtest(test_plant test/test_plant.cpp)
	target_link_libraries(test_plant aigp_core)
	target_compile_definitions(test_plant PRIVATE FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/test/fixtures")
	ament_add_gtest(test_imu test/test_imu.cpp)
	target_link_libraries(test_imu aigp_core)
	ament_add_gtest(test_disturbance test/test_disturbance.cpp)
	target_link_libraries(test_disturbance aigp_core)
	ament_add_gtest(test_corner_sensor test/test_corner_sensor.cpp)
	target_link_libraries(test_corner_sensor aigp_core)
	ament_add_gtest(test_net_occlusion test/test_net_occlusion.cpp)
	target_link_libraries(test_net_occlusion aigp_core)
	# the main net's corner refiner (net_refine.hpp): edges, abstain, GPU = CPU, the weighted re-fit, the flags
	ament_add_gtest(test_net_refine test/test_net_refine.cpp TIMEOUT 120)
	target_link_libraries(test_net_refine aigp_core)
	# V3's GPU stages against the CPU, byte for byte (skipped without CUDA)
	ament_add_gtest(test_v3_cuda test/test_v3_cuda.cpp TIMEOUT 300)
	target_link_libraries(test_v3_cuda aigp_core)
	# V3's v3_fast() square solve (corners_pose_fast.hpp) against the OpenCV reference
	ament_add_gtest(test_v3_solve test/test_v3_solve.cpp TIMEOUT 300)
	target_link_libraries(test_v3_solve aigp_core)
	# V3's two publish guards (2026-11-20): the clipped-gate corner set's affine shear, the far fit's solid-red opening
	ament_add_gtest(test_v3_far_guards test/test_v3_far_guards.cpp TIMEOUT 120)
	target_link_libraries(test_v3_far_guards aigp_core)
	# V3's segmentation per-component stage on the pool against the same stage serial, byte for byte
	ament_add_gtest(test_seg_comps test/test_seg_comps.cpp TIMEOUT 300)
	target_link_libraries(test_seg_comps aigp_core)
	# the classical lane's speedups: the exact CPU ones against the code they replace, its GPU stage against the CPU
	ament_add_gtest(test_v3_lane test/test_v3_lane.cpp TIMEOUT 300)
	target_link_libraries(test_v3_lane aigp_core)
	# the V3 fast path's run-length components against OpenCV's labelling, and its fused exposure map against the reference
	ament_add_gtest(test_v3_runs test/test_v3_runs.cpp TIMEOUT 300)
	target_link_libraries(test_v3_runs aigp_core)
	# the segmentation's components on the GPU (v3_gpu_comps): the contours against cv::findContours, the grow's mask and the
	# candidates against the CPU's v3_fast() path
	ament_add_gtest(test_v3_gpu_comps test/test_v3_gpu_comps.cpp TIMEOUT 300)
	target_link_libraries(test_v3_gpu_comps aigp_core)
	# every gate detection fused at its camera capture time: the mapgate stamp, the ESKF rewind against in-order fusion,
	# the two producers' frames offered oldest first, the nodes' stamp arithmetic
	ament_add_gtest(test_capture_stamp test/test_capture_stamp.cpp)
	target_link_libraries(test_capture_stamp aigp_core)
endif()
# the headers stay in native/: the nodes include them by module ("eskf/estimator.hpp")
ament_package(CONFIG_EXTRAS cmake/aigp_core-extras.cmake.in)
