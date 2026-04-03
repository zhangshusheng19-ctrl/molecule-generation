# CMakeLists.txt for CUDA-accelerated Molecule Utilities
cmake_minimum_required(VERSION 3.18)
project(molecule_generation_cuda VERSION 1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Find OpenBabel
find_package(openbabel REQUIRED)
if(NOT openbabel_FOUND)
    message(FATAL_ERROR "OpenBabel not found")
endif()

# Find CUDA
find_package(CUDA REQUIRED)
if(NOT CUDA_FOUND)
    message(WARNING "CUDA not found, building CPU-only version")
endif()

# Include directories
include_directories(${OPENBABEL_INCLUDE_DIRS})
include_directories(${CUDA_INCLUDE_DIRS})

# Source files
set(CPU_SOURCES
    molecule_utils.cpp
    molecule_utils_wrapper.cpp
)

set(CUDA_SOURCES
    molecule_utils_cuda.cu
)

set(TEST_SOURCES
    test_molecule_cuda.cpp
)

# Compile options for CUDA
if(CUDA_FOUND)
    set(CUDA_SEPARABLE_COMPILATION ON)
    set(CUDA_PROPAGATE_HOST_FLAGS ON)
    
    # Set CUDA architecture (adjust based on your GPU)
    set(CMAKE_CUDA_ARCHITECTURES 60 61 70 75 80 86)
    
    # Compile CUDA sources
    cuda_add_library(molecule_utils_cuda SHARED
        ${CPU_SOURCES}
        ${CUDA_SOURCES}
    )
    
    target_link_libraries(molecule_utils_cuda
        ${OPENBABEL_LIBRARIES}
        ${CUDA_LIBRARIES}
        cudart
    )
    
    # Build test executable
    cuda_add_executable(test_molecule_cuda
        ${TEST_SOURCES}
    )
    
    target_link_libraries(test_molecule_cuda
        molecule_utils_cuda
        ${OPENBABEL_LIBRARIES}
        ${CUDA_LIBRARIES}
    )
    
    message(STATUS "Building with CUDA support")
else()
    # CPU-only build
    add_library(molecule_utils_cpu SHARED
        ${CPU_SOURCES}
    )
    
    target_link_libraries(molecule_utils_cpu
        ${OPENBABEL_LIBRARIES}
    )
    
    add_executable(test_molecule_cpu
        ${TEST_SOURCES}
    )
    
    target_link_libraries(test_molecule_cpu
        molecule_utils_cpu
        ${OPENBABEL_LIBRARIES}
    )
    
    message(STATUS "Building CPU-only version (CUDA not found)")
endif()

# Installation
install(TARGETS molecule_utils_cuda DESTINATION lib)
install(FILES 
    molecule_utils.h
    molecule_utils_cuda.h
    molecule_utils_wrapper.h
    DESTINATION include
)

# Print configuration summary
message(STATUS "")
message(STATUS "=== Configuration Summary ===")
message(STATUS "OpenBabel found: ${openbabel_FOUND}")
message(STATUS "OpenBabel include dirs: ${OPENBABEL_INCLUDE_DIRS}")
message(STATUS "OpenBabel libraries: ${OPENBABEL_LIBRARIES}")
message(STATUS "CUDA found: ${CUDA_FOUND}")
if(CUDA_FOUND)
    message(STATUS "CUDA include dirs: ${CUDA_INCLUDE_DIRS}")
    message(STATUS "CUDA libraries: ${CUDA_LIBRARIES}")
    message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()
message(STATUS "")
