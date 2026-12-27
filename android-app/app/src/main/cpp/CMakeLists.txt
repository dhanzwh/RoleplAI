cmake_minimum_required(VERSION 3.22.1)
project(roleplai_node LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(NODE_MOBILE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../node-mobile")
add_library(roleplai-node SHARED native-lib.cpp)

target_include_directories(roleplai-node PRIVATE "${NODE_MOBILE_DIR}/include/node")
add_library(libnode SHARED IMPORTED)
set_target_properties(libnode PROPERTIES
    IMPORTED_LOCATION "${NODE_MOBILE_DIR}/lib/arm64-v8a/libnode.so"
)
find_library(log-lib log)
target_link_libraries(roleplai-node libnode ${log-lib})
target_link_options(roleplai-node PRIVATE "-Wl,-z,max-page-size=16384")
