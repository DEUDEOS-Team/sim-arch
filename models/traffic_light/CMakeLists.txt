cmake_minimum_required(VERSION 3.16)
project(TrafficLightPluginYuv2)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(gz-sim8 REQUIRED)

add_library(TrafficLightPluginYuv2 SHARED TrafficLightPluginYuv2.cc)

target_link_libraries(TrafficLightPluginYuv2
  PUBLIC
    gz-sim8::gz-sim8
)
