cmake_minimum_required(VERSION 3.8)
project(araba)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  config
  launch
  maps
  meshes
  missions
  models
  urdf
  worlds
  DESTINATION share/${PROJECT_NAME}/
)

install(DIRECTORY
  onnx
  DESTINATION share/${PROJECT_NAME}/models/
)

install(DIRECTORY
  algorithms/deos_algorithms
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  algorithms/sensors/
  DESTINATION lib/${PROJECT_NAME}/sensors
  FILES_MATCHING PATTERN "*.py"
)

# ── ROS wrapper nodeları (algı + kontrol altyapısı) ──
install(PROGRAMS
  nodes/perception/camera_perception_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME camera_perception_node
)

install(PROGRAMS
  nodes/perception/lane_perception_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME lane_perception_node
)

install(PROGRAMS
  nodes/perception/perception_pipeline_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME perception_pipeline_node
)

install(PROGRAMS
  nodes/control/speed_controller_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME speed_controller_node
)

install(PROGRAMS
  nodes/control/keyboard_teleop.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME keyboard_teleop
)

# NOT: DENEME node'ları — RENAME YOK. Böylece --symlink-install gerçek symlink kurar ve
# kod değişiklikleri yeniden derleme olmadan anında geçerli olur.
# Çalıştırma: ros2 run araba <ad>.py  (launch'ta executable='<ad>.py')
install(PROGRAMS
  nodes/perception/lane_test_node.py
  nodes/perception/lane_yolo_node.py
  nodes/control/autonomous_control_node.py
  nodes/perception/lidar_obstacle_node.py
  nodes/planning/avoidance_node.py
  nodes/localization/final_odom_node.py
  nodes/planning/mission_planning_node.py
  nodes/control/vehicle_controller_node.py
  DESTINATION lib/${PROJECT_NAME}
)

# ── Algoritma modülleri (pure Python, import edilebilir) ──
install(PROGRAMS
  algorithms/geo_utils.py
  algorithms/ros_topic_layout.py
  algorithms/safety_logic.py
  algorithms/obstacle_logic.py
  algorithms/gap_avoid_logic.py
  algorithms/traffic_light_logic.py
  algorithms/traffic_sign_logic.py
  algorithms/parking_logic.py
  algorithms/slalom_logic.py
  algorithms/decision_arbiter.py
  algorithms/perception_fusion.py
  algorithms/lane_violation.py
  algorithms/geojson_mission_reader.py
  algorithms/route_graph.py
  algorithms/route_planner.py
  algorithms/waypoint_manager.py
  algorithms/mission_manager.py
  algorithms/side_clearance.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
