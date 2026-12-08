cmake_minimum_required(VERSION 3.20)
project(TegraNova VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(MSVC)
  add_compile_options(/utf-8 /W3 /permissive- /Zc:__cplusplus /EHsc)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
  add_compile_options(-Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
endif()

file(GLOB_RECURSE TN_CORE_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/core/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/engines/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/memory/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/providers/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/modelhub/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/api/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/tools/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/diag/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/platform/desktop/*.cpp"
)

file(GLOB TN_LUA_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/lua/*.c")
add_library(tn_core STATIC ${TN_CORE_SOURCES} ${TN_LUA_SOURCES})
target_include_directories(tn_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(tn_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb"
                                           "${CMAKE_CURRENT_SOURCE_DIR}/third_party/lua")

find_package(Threads REQUIRED)
target_link_libraries(tn_core PUBLIC Threads::Threads)
if(WIN32)
  target_link_libraries(tn_core PUBLIC ws2_32 winhttp)
endif()

add_executable(tegranova tools/cli/main.cpp)
target_link_libraries(tegranova PRIVATE tn_core)

option(TN_BUILD_TESTS "Build the host test suite" ON)
if(TN_BUILD_TESTS)
  file(GLOB TN_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp")
  add_executable(tn_tests ${TN_TEST_SOURCES})
  target_link_libraries(tn_tests PRIVATE tn_core)
  target_include_directories(tn_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
  enable_testing()
  add_test(NAME tn_tests COMMAND tn_tests)
endif()

install(TARGETS tegranova RUNTIME DESTINATION bin)
