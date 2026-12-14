cmake_minimum_required(VERSION 3.18)
project(jacobi LANGUAGES C)

option(JACOBI_CUDA   "Compila as versões CUDA (se houver nvcc)" ON)
option(JACOBI_FLOAT  "Precisão simples (padrão: double)"        OFF)
option(JACOBI_NATIVE "-march=native (compile no nó onde vai rodar)" ON)
option(JACOBI_PTXAS_VERBOSE "Mostra registradores/smem por kernel (-Xptxas -v)" OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Release (medições) ou Debug (desenvolvimento)" FORCE)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
# Sem -ffast-math: a ordem das operações em ponto flutuante é a do código fonte.
set(CMAKE_C_FLAGS_RELEASE "-O3")
set(CMAKE_C_FLAGS_DEBUG   "-O0 -g -fno-omit-frame-pointer")

find_package(OpenMP REQUIRED)

add_executable(jacobi
  src/main.c src/config.c src/grid.c src/jacobi_cpu.c src/verify.c)
target_link_libraries(jacobi PRIVATE OpenMP::OpenMP_C m)
target_compile_options(jacobi PRIVATE $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra>)
if(JACOBI_NATIVE)
  target_compile_options(jacobi PRIVATE $<$<COMPILE_LANGUAGE:C>:-march=native>)
endif()
if(JACOBI_FLOAT)
  target_compile_definitions(jacobi PRIVATE JACOBI_FLOAT)
endif()

if(JACOBI_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    # Arquitetura: scripts/build.sh passa a da GPU do nó (nvidia-smi compute_cap).
    # Sem isso, compila para uma lista ampla (Pascal ... Hopper).
    if(NOT CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 61 70 75 80 86 89 90)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_sources(jacobi PRIVATE src/jacobi_cuda.cu)
    target_compile_definitions(jacobi PRIVATE JACOBI_HAVE_CUDA)
    target_link_libraries(jacobi PRIVATE CUDA::cudart)
    set_target_properties(jacobi PROPERTIES CUDA_STANDARD 17)
    target_compile_options(jacobi PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;-Wno-deprecated-gpu-targets>"
      $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>)
    if(JACOBI_PTXAS_VERBOSE)
      target_compile_options(jacobi PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
    endif()
    message(STATUS "CUDA: ${CMAKE_CUDA_COMPILER_VERSION}, arquiteturas ${CMAKE_CUDA_ARCHITECTURES}")
  else()
    message(WARNING "nvcc não encontrado: compilando só as versões CPU")
  endif()
endif()

if(JACOBI_FLOAT)
  message(STATUS "Jacobi: ${CMAKE_BUILD_TYPE}, real=float")
else()
  message(STATUS "Jacobi: ${CMAKE_BUILD_TYPE}, real=double")
endif()
