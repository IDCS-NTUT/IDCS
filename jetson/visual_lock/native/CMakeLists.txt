cmake_minimum_required(VERSION 3.22)
project(idcs_visual_lock LANGUAGES CXX)
find_package(vpi 4.1 REQUIRED)
find_package(CUDAToolkit REQUIRED)
# Flow kernels are compiled to an embedded Orin cubin and loaded through the
# driver API (lk.h explains why the CUDA runtime is not used). A cubin builds
# byte for byte the same anywhere; nvcc fatbins differ on every build.
find_program(IDCS_NVCC nvcc HINTS ${CUDAToolkit_BIN_DIR} /usr/local/cuda/bin REQUIRED)
find_program(IDCS_BIN2C bin2c HINTS ${CUDAToolkit_BIN_DIR} /usr/local/cuda/bin REQUIRED)
add_custom_command(
    OUTPUT lk_kernels.cubin
    COMMAND ${IDCS_NVCC} -cubin -arch=sm_87 -O3 -Werror all-warnings -o lk_kernels.cubin
            ${CMAKE_CURRENT_SOURCE_DIR}/lk_kernels.cu
    DEPENDS lk_kernels.cu VERBATIM)
add_custom_command(
    OUTPUT lk_kernels_cubin.h
    COMMAND ${IDCS_BIN2C} -c --const --type longlong --name lk_kernels_cubin lk_kernels.cubin > lk_kernels_cubin.h
    DEPENDS lk_kernels.cubin)
add_library(idcs_visual_lock SHARED tracker.cpp lk.cpp ${CMAKE_CURRENT_BINARY_DIR}/lk_kernels_cubin.h)
target_compile_features(idcs_visual_lock PRIVATE cxx_std_17)
target_compile_options(idcs_visual_lock PRIVATE -Wall -Wextra -Werror)
target_include_directories(idcs_visual_lock PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(idcs_visual_lock PRIVATE vpi CUDA::cuda_driver)

option(IDCS_BUILD_TEST_SURFACE "Build standalone NVMM/EGL replay uploader (not production)" OFF)
if(IDCS_BUILD_TEST_SURFACE)
    find_path(NVBUF_INCLUDE nvbufsurface.h PATHS /usr/src/jetson_multimedia_api/include REQUIRED)
    find_library(NVBUF_LIBRARY nvbufsurface PATHS
        /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/nvidia
        /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/tegra REQUIRED)
    add_library(idcs_visual_lock_test_surface SHARED test_surface.cpp)
    target_compile_features(idcs_visual_lock_test_surface PRIVATE cxx_std_17)
    target_compile_options(idcs_visual_lock_test_surface PRIVATE -Wall -Wextra -Werror)
    target_include_directories(idcs_visual_lock_test_surface PRIVATE ${NVBUF_INCLUDE})
    target_link_libraries(idcs_visual_lock_test_surface PRIVATE ${NVBUF_LIBRARY})
endif()

option(IDCS_BUILD_LIVE_SURFACE "Build bounded borrowed GstBuffer NVMM adapter" OFF)
if(IDCS_BUILD_LIVE_SURFACE)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(GST REQUIRED IMPORTED_TARGET gstreamer-1.0)
    find_path(NVBUF_INCLUDE nvbufsurface.h PATHS /usr/src/jetson_multimedia_api/include REQUIRED)
    find_library(NVBUF_LIBRARY nvbufsurface PATHS
        /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/nvidia
        /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/tegra REQUIRED)
    find_path(CUDA_EGL_INCLUDE cudaEGL.h PATHS /usr/local/cuda/include REQUIRED)
    find_library(CUDA_DRIVER_LIBRARY cuda PATHS /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE} REQUIRED)
    add_library(idcs_visual_lock_live_surface SHARED live_surface.cpp)
    target_compile_features(idcs_visual_lock_live_surface PRIVATE cxx_std_17)
    target_compile_options(idcs_visual_lock_live_surface PRIVATE -Wall -Wextra -Werror)
    target_include_directories(idcs_visual_lock_live_surface PRIVATE ${NVBUF_INCLUDE} ${CUDA_EGL_INCLUDE})
    target_link_libraries(idcs_visual_lock_live_surface PRIVATE ${NVBUF_LIBRARY} ${CUDA_DRIVER_LIBRARY} PkgConfig::GST)
endif()
