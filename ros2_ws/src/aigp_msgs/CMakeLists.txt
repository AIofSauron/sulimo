# aigp_msgs: stage R0 of the ROS 2 port. One message per struct of the C++ library's module
# seams (docs/architecture/cpp-port-and-ros2.md); the log topics' fields are
# native/logging/topics.hpp's.
cmake_minimum_required(VERSION 3.8)
project(aigp_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/AssocStatus.msg"
  "msg/CameraFrame.msg"
  "msg/Cmd.msg"
  "msg/EncodedFrame.msg"
  "msg/EstimatorCommand.msg"
  "msg/EstimatorState.msg"
  "msg/Event.msg"
  "msg/FcAltitude.msg"
  "msg/FcAttitude.msg"
  "msg/FcBattery.msg"
  "msg/FcLink.msg"
  "msg/FcRc.msg"
  "msg/FcStatus.msg"
  "msg/FusionStatus.msg"
  "msg/GuidanceCommand.msg"
  "msg/GuidanceStatus.msg"
  "msg/ImuSample.msg"
  "msg/LogRecord.msg"
  "msg/LoggerStatus.msg"
  "msg/MapGateResult.msg"
  "msg/PhaseEvent.msg"
  "msg/RunCommand.msg"
  "msg/SequencerStatus.msg"
  "msg/Sighting.msg"
  "msg/SightingArray.msg"
  "msg/StickCommand.msg"
  "srv/RestWindow.srv"
  "srv/Seed.srv"
  DEPENDENCIES std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
