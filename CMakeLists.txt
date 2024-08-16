cmake_minimum_required(VERSION 3.0.2)
project(hydra_control_sandbox)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif(NOT CMAKE_BUILD_TYPE)
set(CMAKE_CXX_STANDARD 17)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
)

catkin_python_setup()

catkin_package(CATKIN_DEPENDS
  roscpp
  rospy
)

include_directories(${catkin_INCLUDE_DIRS})

catkin_install_python(PROGRAMS
  scripts/hypotrochoid_rob1.py
  scripts/hypotrochoid_rob2.py
  scripts/hypotrochoid_rob3.py
  scripts/baseframe_control_demo.py
  scripts/coordinated_control_demo_rob1.py
  scripts/coordinated_control_demo_rob2.py
  scripts/coordinated_control_demo_rob3.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY
  config
  launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
