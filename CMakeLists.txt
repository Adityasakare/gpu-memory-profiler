cmake_minimum_required(VERSION 3.20)
project(gpuprofiler LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_executable(cupti_hello
	csrc/cupti_core/cupti_hello.cu
)

target_include_directories(cupti_hello PRIVATE
    $ENV{CUPTI_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(cupti_hello PRIVATE
    $ENV{CUPTI_DIR}/lib/libcupti.so
    CUDA::cudart
    CUDA::cuda_driver
)

set_target_properties(cupti_hello PROPERTIES
  	CUDA_SEPARABLE_COMPILATION ON
)
