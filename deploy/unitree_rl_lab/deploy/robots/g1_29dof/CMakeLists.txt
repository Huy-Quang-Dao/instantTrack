# Modified for InstantTrack from unitree_rl_lab (Apache-2.0, Copyright (c) 2025 Unitree Robotics):
# the unitree_sdk2 install prefix is a variable (UNITREE_SDK_PREFIX, default /usr/local), the ONNX Runtime directory
# follows the architecture, and the observation parity test is built.
cmake_minimum_required(VERSION 3.12)
project(g1_29dof_controller)

set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(UNITREE_SDK_PREFIX "/usr/local" CACHE PATH "install prefix of unitree_sdk2")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  set(ORT_DIR ${PROJECT_SOURCE_DIR}/../../thirdparty/onnxruntime-linux-aarch64-1.22.0)
else()
  set(ORT_DIR ${PROJECT_SOURCE_DIR}/../../thirdparty/onnxruntime-linux-x64-1.22.0)
endif()
if(NOT EXISTS ${ORT_DIR})
  message(FATAL_ERROR "ONNX Runtime not found at ${ORT_DIR}")
endif()

find_package(Boost REQUIRED COMPONENTS program_options)
find_package(yaml-cpp REQUIRED)

include_directories(
  /usr/include/eigen3
  ${UNITREE_SDK_PREFIX}/include
  ${UNITREE_SDK_PREFIX}/include/ddscxx
  ${UNITREE_SDK_PREFIX}/include/iceoryx/v2.0.2
  include
  ${ORT_DIR}/include
  ${PROJECT_SOURCE_DIR}/../../include/
)
link_directories(${UNITREE_SDK_PREFIX}/lib)
set(CMAKE_BUILD_RPATH ${UNITREE_SDK_PREFIX}/lib ${ORT_DIR}/lib)
set(CMAKE_INSTALL_RPATH ${UNITREE_SDK_PREFIX}/lib ${ORT_DIR}/lib)
# On the robot, ~/.bashrc sources ROS 2, whose LD_LIBRARY_PATH holds another libddsc (CycloneDDS built with
# iceoryx). LD_LIBRARY_PATH overrides RUNPATH but not RPATH: link with RPATH so the SDK's CycloneDDS is used.
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--disable-new-dtags")

file(GLOB ORT_LIB ${ORT_DIR}/lib/libonnxruntime.so.*.*.*)
link_libraries(
  unitree_sdk2 ddsc ddscxx rt pthread # dds
  libboost_program_options.a yaml-cpp fmt
  ${ORT_LIB}
)

file(GLOB_RECURSE ADD_SRC_LIST
  ${PROJECT_SOURCE_DIR}/src/*.cpp
)

add_library(${PROJECT_NAME}_lib ${ADD_SRC_LIST})
link_libraries(${PROJECT_NAME}_lib)

add_executable(g1_ctrl main.cpp)

# observation parity test (deploy/test_obs_parity.py): header-only, no robot connection
add_executable(instanttrack_obs_test test/instanttrack_obs_test.cpp)
