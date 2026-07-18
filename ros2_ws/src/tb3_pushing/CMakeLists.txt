cmake_minimum_required(VERSION 3.8)
project(tb3_pushing)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(rosbag2_storage REQUIRED)
find_package(tb3_pushing_msgs REQUIRED)

include_directories(include)

# ── episode-segmented rosbag2 recorder ──────────────────────────────────
add_executable(episode_recorder_node
  src/episode_recorder_node.cpp
)
ament_target_dependencies(episode_recorder_node
  rclcpp std_msgs sensor_msgs nav_msgs rosbag2_cpp rosbag2_storage tb3_pushing_msgs
)

# ── keyboard teleop ─────────────────────────────────────────────────────
add_executable(teleop_keyboard_node
  src/teleop_keyboard_node.cpp
)
ament_target_dependencies(teleop_keyboard_node
  rclcpp geometry_msgs std_msgs
)

install(TARGETS
  episode_recorder_node
  teleop_keyboard_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
