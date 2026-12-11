# aigp_nodes: one rclcpp node per module of the C++ library (stages R1-R4 of
# docs/architecture/cpp-port-and-ros2.md). Each node is a thin shell over aigp_core -- the same
# C++ the Python process flies under its --native-* switches.
cmake_minimum_required(VERSION 3.8)
project(aigp_nodes LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(rosgraph_msgs REQUIRED)
find_package(aigp_msgs REQUIRED)
find_package(aigp_core REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(yaml-cpp REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE Release)
endif()

function(aigp_node name)
	add_executable(${name} src/${name}.cpp)
	target_include_directories(${name} PRIVATE include)
	target_compile_options(${name} PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
	ament_target_dependencies(${name} rclcpp std_msgs sensor_msgs rosgraph_msgs aigp_msgs ${ARGN})
	aigp_core_setup(${name})
	target_link_libraries(${name} yaml-cpp)
	install(TARGETS ${name} DESTINATION lib/${PROJECT_NAME})
endfunction()

aigp_node(sim_node)
aigp_node(estimator_node)
aigp_node(guidance_node)
aigp_node(sequencer_node)
aigp_node(logger_node rosbag2_cpp)
aigp_node(fc_link_node)
aigp_node(look_node)
aigp_node(image_source_node)
aigp_node(gate_detector_node)
aigp_node(vision_node)
aigp_node(log_replay_node)

# the image source's `source:=gz` (Gazebo's pictures off its own transport, not through the
# bridge and DDS): only where Gazebo Harmonic's transport is installed; the drone has none
find_package(gz-transport13 QUIET)
find_package(gz-msgs10 QUIET)
if(gz-transport13_FOUND AND gz-msgs10_FOUND)
	foreach(t image_source_node vision_node)
		target_compile_definitions(${t} PRIVATE AIGP_HAVE_GZ)
		target_link_libraries(${t} gz-transport13::gz-transport13 gz-msgs10::gz-msgs10)
	endforeach()
	message(STATUS "aigp_nodes: image source with source:=gz (gz-transport13)")
endif()

# the simulator's camera stage (native/sim_camera; image_source_node stage:=): with Gazebo only,
# on CUDA where nvcc is (camera_stage_cuda.cu compiled by nvcc itself, as native/build.sh does,
# so CMake needs no CUDA language), else the stub whose GpuStage refuses at the node's start
if(gz-transport13_FOUND AND gz-msgs10_FOUND)
	set(SIMCAM ${AIGP_NATIVE_DIR}/sim_camera)
	set(SIMCAM_SRCS ${SIMCAM}/camera_stage.cpp)
	find_program(AIGP_NVCC nvcc HINTS /usr/local/cuda/bin)
	if(AIGP_NVCC)
		set(SIMCAM_OBJ ${CMAKE_CURRENT_BINARY_DIR}/camera_stage_cuda.o)
		set(SIMCAM_INC)
		foreach(d ${OpenCV_INCLUDE_DIRS})
			list(APPEND SIMCAM_INC -I${d})
		endforeach()
		add_custom_command(OUTPUT ${SIMCAM_OBJ}
			COMMAND ${AIGP_NVCC} -O3 -std=c++17 -Xcompiler -fPIC -arch=native ${SIMCAM_INC} -c ${SIMCAM}/cuda/camera_stage_cuda.cu -o ${SIMCAM_OBJ}
			DEPENDS ${SIMCAM}/cuda/camera_stage_cuda.cu ${SIMCAM}/camera_stage.hpp VERBATIM)
		set_source_files_properties(${SIMCAM_OBJ} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
		get_filename_component(AIGP_CUDA_BIN ${AIGP_NVCC} DIRECTORY)
		list(APPEND SIMCAM_SRCS ${SIMCAM_OBJ})
		set(SIMCAM_LIBS -L${AIGP_CUDA_BIN}/../lib64 cudart -Wl,-rpath,${AIGP_CUDA_BIN}/../lib64)
		message(STATUS "aigp_nodes: the camera stage on CUDA (${AIGP_NVCC})")
	else()
		list(APPEND SIMCAM_SRCS ${SIMCAM}/cuda/camera_stage_cuda_stub.cpp)
		set(SIMCAM_LIBS)
		message(STATUS "aigp_nodes: the camera stage without CUDA (stage:= refuses)")
	endif()
	add_library(aigp_simcam STATIC ${SIMCAM_SRCS})
	target_compile_options(aigp_simcam PRIVATE -O3 -ffp-contract=off -DNDEBUG)
	target_include_directories(aigp_simcam PRIVATE ${AIGP_NATIVE_DIR} ${OpenCV_INCLUDE_DIRS})
	target_link_libraries(aigp_simcam PUBLIC ${OpenCV_LIBS})
	foreach(t image_source_node vision_node)
		target_compile_definitions(${t} PRIVATE AIGP_HAVE_SIMCAM)
		target_link_libraries(${t} aigp_simcam ${SIMCAM_LIBS})
	endforeach()
endif()

# gsc_node: GSC, the out-of-frame net, in C++ and CUDA (docs/architecture/gsc-realtime.md): native/gsc's chain with its real-time
# GPU solver (cuda/gsc_fast.cu) and native/gsc/net (TensorRT, the GPU resize and decode, net/gsc_net_cu.cu). Built where nvcc and
# TensorRT are: the board (JetPack: TensorRT in /usr/include|lib/aarch64-linux-gnu) needs nothing; a laptop gives
# -DAIGP_TRT_ROOT=DIR (the pip wheels' layout: DIR/include, DIR/tensorrt_libs). Elsewhere the configure fails (AIGP_GPU_NODES
# below) unless -DAIGP_GPU_NODES=OFF leaves it out on purpose.
find_program(AIGP_GSC_NVCC nvcc HINTS /usr/local/cuda/bin)
set(AIGP_TRT_ROOT "" CACHE PATH "TensorRT root (include/, lib/ or tensorrt_libs/) for gsc_node; empty: the system's")
set(AIGP_GSC_CUDA_ARCH "87 89" CACHE STRING "SM architectures for gsc_node's kernels, one -gencode each (87: Orin NX, JetPack 6.2 / CUDA 12.6; 89: RTX 4090)")
if(AIGP_GSC_CUDA_ARCH STREQUAL "native")                  # the default until 2026-11-17, still in an older build directory's cache
	set(AIGP_GSC_CUDA_ARCH "87 89" CACHE STRING "SM architectures for gsc_node's kernels, one -gencode each (87: Orin NX, JetPack 6.2 / CUDA 12.6; 89: RTX 4090)" FORCE)
	message(STATUS "aigp_nodes: AIGP_GSC_CUDA_ARCH 'native' (the old default) replaced by '87 89'")
endif()
find_path(AIGP_TRT_INC NvInferRuntime.h HINTS ${AIGP_TRT_ROOT}/include PATHS /usr/include/aarch64-linux-gnu /usr/include/x86_64-linux-gnu
	/usr/include /usr/local/TensorRT/include NO_DEFAULT_PATH)
find_file(AIGP_NVINFER NAMES libnvinfer.so libnvinfer.so.10 HINTS ${AIGP_TRT_ROOT}/lib ${AIGP_TRT_ROOT}/tensorrt_libs
	PATHS /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu /usr/local/TensorRT/lib NO_DEFAULT_PATH)
find_package(ament_index_cpp QUIET)
# The flight path's GPU nodes (gsc_node, ml_detector_node, ml_vision_node, ml_gsc_node, mode_probe and the benches) need nvcc's CUDA
# and TensorRT. Neel 2026-11-17 ("Can it instead fail if it can't find the cuda? That sounds like it's going to silently pass over a
# core feature"): with AIGP_GPU_NODES ON (the default) a missing piece is a configure ERROR naming it, never a quiet skip; only an
# explicit -DAIGP_GPU_NODES=OFF leaves them out, said loudly.
option(AIGP_GPU_NODES "build gsc_node, the ML nodes, mode_probe and the benches (nvcc + TensorRT); OFF leaves them out on purpose" ON)
string(REPLACE " " ";" _gsc_archs "${AIGP_GSC_CUDA_ARCH}")
set(AIGP_GSC_GENCODE)
foreach(a ${_gsc_archs})
	if(NOT a MATCHES "^[0-9]+$")
		message(FATAL_ERROR "aigp_nodes: AIGP_GSC_CUDA_ARCH entry '${a}': SM numbers like \"87 89\"")
	endif()
	list(APPEND AIGP_GSC_GENCODE -gencode arch=compute_${a},code=sm_${a})
endforeach()
if(AIGP_GPU_NODES)
	set(_miss)
	if(NOT AIGP_GSC_NVCC OR NOT EXISTS "${AIGP_GSC_NVCC}")
		list(APPEND _miss "nvcc (searched /usr/local/cuda/bin, then PATH; -DAIGP_GSC_NVCC=PATH)")
	endif()
	if(NOT AIGP_TRT_INC OR NOT AIGP_NVINFER)
		list(APPEND _miss "TensorRT (NvInferRuntime.h '${AIGP_TRT_INC}', libnvinfer '${AIGP_NVINFER}'; searched -DAIGP_TRT_ROOT='${AIGP_TRT_ROOT}', "
			"/usr/include|lib/aarch64-linux-gnu, /usr/include|lib/x86_64-linux-gnu, /usr/local/TensorRT)")
	endif()
	if(NOT ament_index_cpp_FOUND)
		list(APPEND _miss "ament_index_cpp")
	endif()
	if(NOT AIGP_GSC_GENCODE)
		list(APPEND _miss "AIGP_GSC_CUDA_ARCH (empty)")
	endif()
	if(_miss)
		string(REPLACE ";" "; " _miss "${_miss}")
		message(FATAL_ERROR "aigp_nodes: AIGP_GPU_NODES is ON (the default) but the flight path's GPU nodes cannot be built: missing ${_miss}. "
			"Install them (the board: JetPack), or configure with -DAIGP_GPU_NODES=OFF to leave gsc_node, the ML nodes and mode_probe out "
			"ON PURPOSE (detector_mode v3_gsc / ml_gsc then have no nodes to start).")
	endif()
else()
	message(WARNING "
########################################################################
## aigp_nodes: -DAIGP_GPU_NODES=OFF: gsc_node, ml_detector_node, ml_vision_node,
## ml_gsc_node, mode_probe and the benches are NOT built. Not a flight build.
########################################################################")
endif()
if(AIGP_GPU_NODES)
	get_filename_component(AIGP_GSC_CUDA ${AIGP_GSC_NVCC} DIRECTORY)
	get_filename_component(AIGP_GSC_CUDA ${AIGP_GSC_CUDA} DIRECTORY)
	set(GSC ${AIGP_NATIVE_DIR}/gsc)
	set(GSC_OBJS)
	foreach(cu cuda/gsc_fast net/gsc_net_cu)
		get_filename_component(stem ${cu} NAME)
		set(obj ${CMAKE_CURRENT_BINARY_DIR}/${stem}.o)
		add_custom_command(OUTPUT ${obj}
			COMMAND ${AIGP_GSC_NVCC} -O3 -std=c++17 -Xcompiler -fPIC ${AIGP_GSC_GENCODE} -c ${GSC}/${cu}.cu -o ${obj}
			DEPENDS ${GSC}/${cu}.cu ${GSC}/${cu}.hpp VERBATIM)
		set_source_files_properties(${obj} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
		list(APPEND GSC_OBJS ${obj})
	endforeach()
	file(GLOB GSC_SRCS CONFIGURE_DEPENDS ${GSC}/*.cpp)
	list(FILTER GSC_SRCS EXCLUDE REGEX "gsc_native\\.cpp$")     # the Python bindings
	list(SORT GSC_SRCS)
	# the same numerics flags as native/build.sh's _gsc_native (-O3, -ffp-contract=off, no fast-math)
	add_library(aigp_gsc STATIC ${GSC_SRCS} ${GSC}/cuda/gsc_cuda_stub.cpp ${GSC}/net/gsc_net.cpp ${GSC_OBJS})
	target_compile_options(aigp_gsc PRIVATE -O3 -ffp-contract=off -DNDEBUG -Wno-deprecated-declarations
		"SHELL:-idirafter \"${AIGP_NATIVE_DIR}/third_party/eigen3\"" -DEIGEN_DONT_PARALLELIZE)
	target_include_directories(aigp_gsc PRIVATE ${AIGP_NATIVE_DIR} ${OpenCV_INCLUDE_DIRS} ${AIGP_TRT_INC} ${AIGP_GSC_CUDA}/include)
	find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d)
	set(GSC_LIBS ${AIGP_NVINFER} ${OpenCV_LIBS})
	if(EXISTS ${AIGP_TRT_INC}/NvOnnxParser.h)                  # the engine built on the device from the ONNX (gsc_net.cpp)
		find_file(AIGP_NVONNXPARSER NAMES libnvonnxparser.so libnvonnxparser.so.10 HINTS ${AIGP_TRT_ROOT}/lib ${AIGP_TRT_ROOT}/tensorrt_libs
			PATHS /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu /usr/local/TensorRT/lib NO_DEFAULT_PATH)
		list(APPEND GSC_LIBS ${AIGP_NVONNXPARSER})
	endif()
	get_filename_component(AIGP_TRT_LIBDIR ${AIGP_NVINFER} DIRECTORY)
	target_link_libraries(aigp_gsc PUBLIC ${GSC_LIBS} -L${AIGP_GSC_CUDA}/lib64 cudart -Wl,-rpath,${AIGP_GSC_CUDA}/lib64
		-Wl,-rpath,${AIGP_TRT_LIBDIR} -l:liblapack.so.3 pthread)
	aigp_node(gsc_node ament_index_cpp)
	target_link_libraries(gsc_node aigp_gsc)
	message(STATUS "aigp_nodes: gsc_node (nvcc ${AIGP_GSC_NVCC}, TensorRT ${AIGP_TRT_INC}, ${AIGP_NVINFER})")
else()
	message(STATUS "aigp_nodes: gsc_node left out (-DAIGP_GPU_NODES=OFF)")
endif()

# ml_detector_node: the main net (the learned detector) in C++ on TensorRT: native/gate_net's runner and decoder (LearnedFrameDriver), then
# gv2::NetStage (native/detector_v2/net_stage.cpp, in aigp_core) -- the same source as gate_detector_node with AIGP_WITH_ML. Needs the
# CUDA runtime and TensorRT (no nvcc kernels); a configure error where they are not (AIGP_GPU_NODES above). No launch file starts
# ml_detector_node on its own: its class runs inside ml_vision_node and ml_gsc_node (aigp_launch_common.gate_nodes).
if(AIGP_GPU_NODES)
	get_filename_component(AIGP_ML_CUDA ${AIGP_GSC_NVCC} DIRECTORY)
	get_filename_component(AIGP_ML_CUDA ${AIGP_ML_CUDA} DIRECTORY)
	find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d videoio)
	set(MLN ${AIGP_NATIVE_DIR}/gate_net)
	add_library(aigp_mlnet STATIC ${MLN}/trt_runner.cpp ${MLN}/net_decode.cpp ${MLN}/learned_driver.cpp ${MLN}/dcc_cpu.cpp)
	target_compile_options(aigp_mlnet PRIVATE -O3 -ffp-contract=off -DNDEBUG)
	# the stage-D DCC (decode rtmo_dcc_cpu): FMA contraction allowed (aarch64's fused multiply-add; x86-64's baseline has none), its parity is a
	# tolerance (tools/test_dcc_cpu.py builds both forms), not the bit-exact decode the rest of the library keeps
	set_source_files_properties(${MLN}/dcc_cpu.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=fast)
	target_include_directories(aigp_mlnet PUBLIC ${AIGP_NATIVE_DIR} ${OpenCV_INCLUDE_DIRS} ${AIGP_TRT_INC} ${AIGP_ML_CUDA}/include)
	get_filename_component(AIGP_TRT_LIBDIR ${AIGP_NVINFER} DIRECTORY)
	target_link_libraries(aigp_mlnet PUBLIC ${AIGP_NVINFER} ${OpenCV_LIBS} -L${AIGP_ML_CUDA}/lib64 cudart -Wl,-rpath,${AIGP_ML_CUDA}/lib64
		-Wl,-rpath,${AIGP_TRT_LIBDIR} pthread)
	foreach(t ml_detector_node ml_detector_run)
		if(t STREQUAL ml_detector_node)
			add_executable(${t} src/gate_detector_node.cpp)
			ament_target_dependencies(${t} rclcpp std_msgs sensor_msgs rosgraph_msgs aigp_msgs ament_index_cpp)
			target_compile_definitions(${t} PRIVATE AIGP_WITH_ML)
		else()
			add_executable(${t} src/ml_detector_run.cpp)
			ament_target_dependencies(${t} rclcpp std_msgs sensor_msgs rosgraph_msgs aigp_msgs ament_index_cpp)
		endif()
		target_include_directories(${t} PRIVATE include)
		target_compile_options(${t} PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
		aigp_core_setup(${t})
		target_link_libraries(${t} yaml-cpp aigp_mlnet)
		install(TARGETS ${t} DESTINATION lib/${PROJECT_NAME})
	endforeach()
	# the composed process (vision_node's counterpart for --gate-detector learned)
	add_executable(ml_vision_node src/ml_vision_node.cpp)
	ament_target_dependencies(ml_vision_node rclcpp std_msgs sensor_msgs rosgraph_msgs aigp_msgs ament_index_cpp)
	target_compile_definitions(ml_vision_node PRIVATE AIGP_WITH_ML)
	target_include_directories(ml_vision_node PRIVATE include src)
	target_compile_options(ml_vision_node PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
	aigp_core_setup(ml_vision_node)
	target_link_libraries(ml_vision_node yaml-cpp aigp_mlnet)
	if(gz-transport13_FOUND AND gz-msgs10_FOUND)
		target_compile_definitions(ml_vision_node PRIVATE AIGP_HAVE_GZ AIGP_HAVE_SIMCAM)
		target_link_libraries(ml_vision_node gz-transport13::gz-transport13 gz-msgs10::gz-msgs10 aigp_simcam ${SIMCAM_LIBS})
	endif()
	install(TARGETS ml_vision_node DESTINATION lib/${PROJECT_NAME})
	message(STATUS "aigp_nodes: ml_detector_node (TensorRT ${AIGP_TRT_INC}, ${AIGP_NVINFER})")
	# mode_probe: the launch's advisory startup self-check (probe:=true, docs/runbooks/mode-probe.md; it never picks the mode:
	# detector_mode:=auto was removed 2026-11-10) -- the ml_gsc form that runs, timed on a canned clip as child processes of itself
	# (--form one: one child, as ml_gsc_node; --form two: two, as ml_vision_node + gsc_node), the same classes; no ROS in the measurement
	if(TARGET aigp_gsc)
		add_executable(mode_probe src/mode_probe.cpp)
		ament_target_dependencies(mode_probe rclcpp std_msgs sensor_msgs rosgraph_msgs aigp_msgs ament_index_cpp)
		target_include_directories(mode_probe PRIVATE include)
		target_compile_options(mode_probe PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
		aigp_core_setup(mode_probe)
		target_link_libraries(mode_probe yaml-cpp aigp_mlnet aigp_gsc)
		install(TARGETS mode_probe DESTINATION lib/${PROJECT_NAME})
		# ml_gsc_node: detector_mode ml_gsc in ONE process (ml_gsc_combined:=true, the default in every launch file since 2026-11-12): the
		# camera, the main net and GSC composed (src/ml_gsc_node.cpp); ml_gsc_combined:=false is the two-process graph (ml_vision_node + gsc_node)
		add_executable(ml_gsc_node src/ml_gsc_node.cpp)
		ament_target_dependencies(ml_gsc_node rclcpp std_msgs sensor_msgs rosgraph_msgs aigp_msgs ament_index_cpp)
		target_compile_definitions(ml_gsc_node PRIVATE AIGP_WITH_ML)
		target_include_directories(ml_gsc_node PRIVATE include src)
		target_compile_options(ml_gsc_node PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
		aigp_core_setup(ml_gsc_node)
		target_link_libraries(ml_gsc_node yaml-cpp aigp_mlnet aigp_gsc)
		if(gz-transport13_FOUND AND gz-msgs10_FOUND)
			target_compile_definitions(ml_gsc_node PRIVATE AIGP_HAVE_GZ AIGP_HAVE_SIMCAM)
			target_link_libraries(ml_gsc_node gz-transport13::gz-transport13 gz-msgs10::gz-msgs10 aigp_simcam ${SIMCAM_LIBS})
		endif()
		install(TARGETS ml_gsc_node DESTINATION lib/${PROJECT_NAME})
		# ml_gsc_bench: the per-frame GPU timing of ml_gsc, serial (main net then GSC) against the one-process form (two streams), on a clip;
		# --gsc-green-sms N for an N-SM green context (an offline tool; no ROS in the measurement)
		add_executable(ml_gsc_bench src/ml_gsc_bench.cpp)
		ament_target_dependencies(ml_gsc_bench rclcpp std_msgs sensor_msgs rosgraph_msgs aigp_msgs ament_index_cpp)
		target_include_directories(ml_gsc_bench PRIVATE include)
		target_compile_options(ml_gsc_bench PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
		aigp_core_setup(ml_gsc_bench)
		target_link_libraries(ml_gsc_bench yaml-cpp aigp_mlnet aigp_gsc)
		install(TARGETS ml_gsc_bench DESTINATION lib/${PROJECT_NAME})
		# v3_gsc_bench: V3's per-stage cost and v3_gsc's frame (V3 + GSC, one GPU) on a recorded run, --v3-cuda 0|1, --gsc-green-sms N
		# (docs/runbooks/fly-v3.md "V3 on the GPU"; an offline tool, no ROS in the measurement)
		add_executable(v3_gsc_bench src/v3_gsc_bench.cpp)
		ament_target_dependencies(v3_gsc_bench rclcpp std_msgs sensor_msgs rosgraph_msgs aigp_msgs ament_index_cpp)
		target_include_directories(v3_gsc_bench PRIVATE include ${AIGP_GSC_CUDA}/include ${AIGP_TRT_INC})
		target_compile_options(v3_gsc_bench PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
		aigp_core_setup(v3_gsc_bench)
		target_link_libraries(v3_gsc_bench yaml-cpp aigp_gsc)
		install(TARGETS v3_gsc_bench DESTINATION lib/${PROJECT_NAME})
	endif()
else()
	message(STATUS "aigp_nodes: ml_detector_node and the ML nodes left out (-DAIGP_GPU_NODES=OFF)")
endif()
# a TensorRT outside the system's (-DAIGP_TRT_ROOT: the laptop's pip wheels) stays in the installed nodes' RUNPATH, which the
# install step otherwise strips (the directory of a library linked by full path), so they start with no LD_LIBRARY_PATH;
# libnvinfer finds its own CUDA runtime by its $ORIGIN rpath. The board's system TensorRT needs nothing.
if(AIGP_TRT_ROOT AND AIGP_TRT_LIBDIR)
	foreach(t gsc_node ml_detector_node ml_detector_run ml_vision_node mode_probe ml_gsc_node ml_gsc_bench v3_gsc_bench)
		if(TARGET ${t})
			set_property(TARGET ${t} APPEND PROPERTY INSTALL_RPATH ${AIGP_TRT_LIBDIR})
		endif()
	endforeach()
endif()

# stage R3: the simulator's pose into Gazebo Harmonic (Python, on Gazebo's own bindings)
install(PROGRAMS scripts/gz_pose.py DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
# the repository this workspace was built from: the launch files make the bundle with its tools
get_filename_component(AIGP_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/repo_path.txt" "${AIGP_REPO}
")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/repo_path.txt" DESTINATION share/${PROJECT_NAME})
ament_package()
