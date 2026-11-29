cmake_minimum_required(VERSION 3.22.1)
project(localai)

# The Android Gradle debug variant otherwise configures every llama.cpp target
# as Debug (-O0). Keep the APK debuggable while optimizing native inference.
if(ANDROID)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Native inference optimization" FORCE)
    set(CMAKE_C_FLAGS_DEBUG "-O3 -DNDEBUG" CACHE STRING "" FORCE)
    set(CMAKE_CXX_FLAGS_DEBUG "-O3 -DNDEBUG" CACHE STRING "" FORCE)
    set(CMAKE_C_FLAGS_RELEASE "-O3 -DNDEBUG" CACHE STRING "" FORCE)
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG" CACHE STRING "" FORCE)
endif()
include(FetchContent)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI ON CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN ON CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)

# Build SPIRV-Headers from source for Android cross-compilation.
# Ubuntu's spirv-headers package installs headers, but not a package config
# visible to the Android CMake toolchain's find_package(CONFIG) lookup.
set(SPIRV_HEADERS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(SPIRV_HEADERS_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(spirv_headers
    GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Headers.git
    GIT_TAG main
    GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(spirv_headers)

# llama.cpp calls find_package(SPIRV-Headers CONFIG REQUIRED). The target has
# already been created above; provide a config-file entry point for that call.
set(_spirv_headers_package_dir "${CMAKE_BINARY_DIR}/spirv-headers-package")
file(MAKE_DIRECTORY "${_spirv_headers_package_dir}")
file(WRITE "${_spirv_headers_package_dir}/SPIRV-HeadersConfig.cmake"
    "# SPIRV-Headers target is provided by FetchContent in the parent project.\\n")
set(SPIRV-Headers_DIR "${_spirv_headers_package_dir}" CACHE PATH
    "SPIRV-Headers package supplied by FetchContent" FORCE)

# Vulkan-Hpp (vulkan/vulkan.hpp) is not included in the Android NDK's
# Vulkan C headers, but current ggml-vulkan sources include it directly.
set(VULKAN_HEADERS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(VULKAN_HEADERS_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(VULKAN_HEADERS_ENABLE_MODULE OFF CACHE BOOL "" FORCE)
FetchContent_Declare(vulkan_headers
    GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
    GIT_TAG main
    GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(vulkan_headers)
# Make Vulkan-Hpp headers visible to ggml-vulkan while retaining the NDK's
# Vulkan loader library selected by find_package(Vulkan).
include_directories("${vulkan_headers_SOURCE_DIR}/include")
FetchContent_Declare(llama_cpp
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG master
    GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(llama_cpp)
add_library(localai SHARED llama_jni.cpp)
find_library(android-log log)
target_compile_features(localai PRIVATE cxx_std_17)
find_library(android-vulkan vulkan)
target_link_libraries(localai PRIVATE llama ${android-log} ${android-vulkan})
