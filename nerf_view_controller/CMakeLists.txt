cmake_minimum_required(VERSION 3.8)
project(nerf_view_controller)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nerf_teleoperation_msgs REQUIRED)
find_package(rviz_common REQUIRED)
find_package(rviz_rendering REQUIRED)
find_package(rviz_default_plugins REQUIRED)
find_package(pluginlib REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(OpenCV REQUIRED)

# Qt5
find_package(Qt5 REQUIRED COMPONENTS Core Widgets)
set(QT_LIBRARIES Qt5::Widgets)

set(CMAKE_AUTOMOC ON)
set(CMAKE_INCLUDE_CURRENT_DIR ON)

add_definitions(-DQT_NO_KEYWORDS)


set(HEADERS
    include/${PROJECT_NAME}/nerf_cam.hpp
)

set(SOURCES
    src/${PROJECT_NAME}/nerf_cam.cpp
)

include_directories(
    include
    ${OpenCV_INCLUDE_DIRS}
)

add_library(${PROJECT_NAME} SHARED
    ${SOURCES}
    ${HEADERS}
)

ament_target_dependencies(${PROJECT_NAME}
    rclcpp
    rclcpp_action
    std_msgs
    geometry_msgs
    sensor_msgs
    nerf_teleoperation_msgs
    rviz_common
    rviz_rendering
    rviz_default_plugins
    pluginlib
    cv_bridge
    image_transport
    tf2_ros
)

target_link_libraries(${PROJECT_NAME}
    ${QT_LIBRARIES}
    ${OpenCV_LIBRARIES}
)

target_compile_definitions(${PROJECT_NAME} PRIVATE "RVIZ_DEFAULT_PLUGINS_BUILDING_LIBRARY")

pluginlib_export_plugin_description_file(rviz_common plugin_description.xml)

install(
    TARGETS ${PROJECT_NAME}
    EXPORT ${PROJECT_NAME}
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(
    DIRECTORY include/
    DESTINATION include
)

install(
    FILES plugin_description.xml
    DESTINATION share/${PROJECT_NAME}
)

ament_export_include_directories(include)
ament_export_targets(${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(
    rclcpp
    rclcpp_action
    std_msgs
    geometry_msgs
    sensor_msgs
    nerf_teleoperation_msgs
    rviz_common
    rviz_rendering
    rviz_default_plugins
    pluginlib
    cv_bridge
    image_transport
    tf2_ros
)

ament_package()