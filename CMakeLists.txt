cmake_minimum_required(VERSION 3.18)
project(franka_xr_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_package(Poco REQUIRED COMPONENTS Foundation Net)
find_package(Franka 0.21.2 EXACT CONFIG REQUIRED)

pybind11_add_module(_franka_bridge
  cpp/src/bindings.cpp
  cpp/src/franka_bridge.cpp
  cpp/src/loop_core.cpp)
target_include_directories(_franka_bridge PRIVATE cpp/include)
target_link_libraries(_franka_bridge PRIVATE Franka::Franka Threads::Threads)
set_target_properties(_franka_bridge PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/franka_xr_teleop"
  BUILD_RPATH "/home/k324/franka_my_code/libfranka-0.21.2/build")

add_executable(test_loop_core cpp/tests/test_loop_core.cpp cpp/src/loop_core.cpp)
target_include_directories(test_loop_core PRIVATE cpp/include)
target_link_libraries(test_loop_core PRIVATE Franka::Franka Threads::Threads)
target_compile_options(test_loop_core PRIVATE -UNDEBUG)

enable_testing()
add_test(NAME loop_core COMMAND test_loop_core)

add_executable(test_franka_command
  cpp/tests/test_franka_command.cpp
  cpp/src/franka_bridge.cpp
  cpp/src/loop_core.cpp)
target_include_directories(test_franka_command PRIVATE cpp/include)
target_link_libraries(test_franka_command PRIVATE Franka::Franka Threads::Threads)
target_compile_options(test_franka_command PRIVATE -UNDEBUG)
add_test(NAME franka_command COMMAND test_franka_command)
