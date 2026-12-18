# Builds the C++ core of pcb-analysis, the extension ``electrical._pcbcore``,
# in place next to the Python package that loads it.  This file is the one
# place that knows every native source, so a new kernel is added here and
# nowhere else.
#
#   cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/native
#
# ``-DPCB_NATIVE_OPENMP=OFF`` drops OpenMP, ``-DPCB_NATIVE_MARCH=`` overrides
# the ``-march=native`` default (set it to a fixed ISA for a shared wheel).
# ``Python_EXECUTABLE`` selects the interpreter whose ABI tag the modules get;
# pybind11 is found through that interpreter's ``python -m pybind11 --cmakedir``.

cmake_minimum_required(VERSION 3.18)
project(pcb_analysis_native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(PCB_NATIVE_OPENMP "Compile the native kernels with OpenMP" ON)
set(PCB_NATIVE_MARCH "native" CACHE STRING "Value for -march (empty disables; ignored by MSVC)")
option(PCB_NATIVE_CUDA "Also build the CUDA module electrical._pcbcore_cuda" OFF)
option(PCB_NATIVE_MUMPS "Link MUMPS (sequential, complex double) for the CPU near preconditioner" OFF)

include(CheckCXXCompilerFlag)

# Compiler flags, spelled per compiler family.  GCC and Clang: -O3, no errno
# from math functions, and the limited-range complex arithmetic NumPy uses.
# MSVC: /O2, and it contracts nothing into an FMA unless asked to.  Every
# flag a compiler might not know is checked before it is used.
if(MSVC)
  set(PCB_OPT_FLAGS /O2 /DNDEBUG /bigobj /wd4068 /wd4244 /wd4267)
  set(PCB_NO_CONTRACT_FLAGS "")
else()
  set(PCB_OPT_FLAGS -O3 -fno-math-errno -DNDEBUG)
  check_cxx_compiler_flag(-fcx-limited-range PCB_HAVE_CX_LIMITED_RANGE)
  if(PCB_HAVE_CX_LIMITED_RANGE)
    list(APPEND PCB_OPT_FLAGS -fcx-limited-range)
  endif()
  set(PCB_NO_CONTRACT_FLAGS -ffp-contract=off)
endif()

# -march: the build machine's ISA by default; a fixed ISA (x86-64-v3,
# armv8.2-a, ...) for a binary that runs elsewhere; empty for the compiler's
# default.  A value the compiler rejects is dropped with a warning.
set(PCB_ARCH_FLAGS "")
set(PCB_WIDE_VECTOR_FLAGS "")
if(PCB_NATIVE_MARCH AND NOT MSVC)
  check_cxx_compiler_flag("-march=${PCB_NATIVE_MARCH}" PCB_HAVE_MARCH)
  if(PCB_HAVE_MARCH)
    set(PCB_ARCH_FLAGS "-march=${PCB_NATIVE_MARCH}")
  else()
    message(WARNING "the compiler rejects -march=${PCB_NATIVE_MARCH}; building for its default ISA")
  endif()
  check_cxx_compiler_flag(-mprefer-vector-width=512 PCB_HAVE_PREFER_WIDTH)
  if(PCB_HAVE_PREFER_WIDTH)
    set(PCB_WIDE_VECTOR_FLAGS -mprefer-vector-width=512)
  endif()
endif()

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
if(NOT pybind11_DIR AND NOT pybind11_ROOT)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE _pybind11_cmakedir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _pybind11_result)
  if(_pybind11_result EQUAL 0)
    set(pybind11_DIR "${_pybind11_cmakedir}")
  endif()
endif()
find_package(pybind11 CONFIG REQUIRED)

if(PCB_NATIVE_OPENMP)
  # MSVC's own runtime is OpenMP 2.0 (no simd); its LLVM runtime is not.
  set(OpenMP_RUNTIME_MSVC llvm)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()

include(FetchContent)
# Eigen 3.4 (MPL-2.0): the installed one, else the release tarball.
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  FetchContent_Declare(eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
    # Headers only: point at a directory without a CMakeLists so Eigen's
    # own build (tests, docs) is not configured.
    SOURCE_SUBDIR headers-only)
  FetchContent_MakeAvailable(eigen)
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${eigen_SOURCE_DIR}")
endif()


# The kernels that were separate modules (_layered_dc_native,
# _scalar_maxwell_native, _thermal_native, _dipole_native, _voxelize_native,
# _sheet_pfft_native) are submodules of electrical._pcbcore now, built with
# the flags they always had.
add_library(pcbcore_kernels STATIC
  src/electrical/matrix_free_mpir_fem/native/scalar_maxwell_q1.cpp
  src/electrical/matrix_free_mpir_fem/native/layered_dc_q1.cpp
  src/thermal/matrix_free_mpir_fem/native/hex_q1.cpp
  src/emc/tiled_dipole_superposition/native/dipole_fields.cpp
  src/geometry/cad_import/native/point_in_mesh.cpp
  src/electrical/sheet_peec/native/pfft_near.cpp)
# No contraction anywhere: a loop the vectoriser splits into a vector body
# and scalar head and tail must round the same in all three, or the bits
# depend on where an array lands and on how a team splits it.
target_compile_options(pcbcore_kernels PRIVATE ${PCB_OPT_FLAGS} ${PCB_NO_CONTRACT_FLAGS} ${PCB_ARCH_FLAGS} ${PCB_WIDE_VECTOR_FLAGS})
target_compile_definitions(pcbcore_kernels PRIVATE EIGEN_DONT_PARALLELIZE EIGEN_MPL2_ONLY)
target_include_directories(pcbcore_kernels PRIVATE cpp/include)
target_link_libraries(pcbcore_kernels PRIVATE Eigen3::Eigen pybind11::module)
if(PCB_NATIVE_OPENMP)
  target_link_libraries(pcbcore_kernels PUBLIC OpenMP::OpenMP_CXX)
endif()

# ---------------------------------------------------------------------------
# pcbcore: the C++ solver core (cpp/) and its one extension module,
# ``electrical._pcbcore``.  New solver code goes here rather than into another
# per-package module.
#
# SuperLU is built from its release source with its bundled CBLAS, as a static
# library inside the module: the factorisations then run on one thread with
# the same BLAS on every machine, never on whatever multithreaded BLAS the
# system's libblas happens to be.  SuperLU is BSD-licensed.
set(enable_internal_blaslib ON CACHE BOOL "" FORCE)
set(enable_single OFF CACHE BOOL "" FORCE)
set(enable_complex OFF CACHE BOOL "" FORCE)
set(enable_double ON CACHE BOOL "" FORCE)
set(enable_complex16 ON CACHE BOOL "" FORCE)
set(enable_tests OFF CACHE BOOL "" FORCE)
set(enable_examples OFF CACHE BOOL "" FORCE)
set(enable_fortran OFF CACHE BOOL "" FORCE)
set(enable_matlabmex OFF CACHE BOOL "" FORCE)
set(enable_doc OFF CACHE BOOL "" FORCE)
set(TPL_ENABLE_METISLIB OFF CACHE BOOL "" FORCE)
set(_pcb_shared_libs ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)
FetchContent_Declare(superlu
  URL https://github.com/xiaoyeli/superlu/archive/refs/tags/v7.0.1.tar.gz
  URL_HASH SHA256=86dcca1e086f8b8079990d07f00eb707fc9ef412cf3b2ce808b37956f0de2cb8)
FetchContent_MakeAvailable(superlu)
set(BUILD_SHARED_LIBS ${_pcb_shared_libs})

# pocketfft (BSD), header only: the FFT NumPy and SciPy use.  Compiled without
# its own threads; the operators run independent transforms on OpenMP teams.
FetchContent_Declare(pocketfft
  URL https://github.com/mreineck/pocketfft/archive/c90e55b3d529f8efa40ed01a20de22405f45fc65.tar.gz
  URL_HASH SHA256=2d90016da31a8cc1dd0ac0c89c1f2fb55df8f4ccc3f0386dcfbad09ac6d1c3ba)
FetchContent_MakeAvailable(pocketfft)

add_library(pcbcore STATIC
  cpp/src/fft.cpp
  cpp/src/linalg/gmres_ortho.cpp
  cpp/src/linalg/sparse_lu.cpp
  cpp/src/network/dc_network.cpp
  cpp/src/sheet/convolution_operator.cpp
  cpp/src/sheet/hoer_love.cpp
  cpp/src/sheet/near_field.cpp
  cpp/src/sheet/strand_correction.cpp
  cpp/src/sheet/pfft_operator.cpp
  cpp/src/sheet/sheet_solve.cpp
  cpp/src/sheet/mesh.cpp
  cpp/src/sheet/pfft_build.cpp
  cpp/src/fem/layered_dc_system.cpp
  cpp/src/fem/dc_ports.cpp
  cpp/src/fem/two_level.cpp
  cpp/src/fem/scalar_maxwell_system.cpp
  cpp/src/emc/post.cpp
  cpp/src/coupling/coupling.cpp
  cpp/src/coupling/enclosure.cpp
  cpp/src/thermal/thermal_system.cpp
  cpp/src/thermal/thermal_solve.cpp)
target_include_directories(pcbcore PUBLIC cpp/include)
target_include_directories(pcbcore PRIVATE ${pocketfft_SOURCE_DIR})
target_compile_definitions(pcbcore PRIVATE POCKETFFT_NO_MULTITHREADING POCKETFFT_CACHE_SIZE=16)
# No FMA contraction: a*b + c*d rounds twice, as in NumPy, whatever the ISA,
# so results do not change with -march (or between wheels for different CPUs).
target_compile_options(pcbcore PRIVATE ${PCB_OPT_FLAGS} ${PCB_NO_CONTRACT_FLAGS} ${PCB_ARCH_FLAGS})
target_compile_definitions(pcbcore PRIVATE EIGEN_DONT_PARALLELIZE EIGEN_MPL2_ONLY)
find_package(Threads REQUIRED)
target_link_libraries(pcbcore PRIVATE superlu Eigen3::Eigen)
# std::thread: the N-port basis runs its unit solves on a pool of its own.
target_link_libraries(pcbcore PUBLIC Threads::Threads)
if(PCB_NATIVE_OPENMP)
  target_link_libraries(pcbcore PUBLIC OpenMP::OpenMP_CXX)
endif()

# MUMPS (CeCILL-C), optional: the LDL^T of the sheet PEEC near saddle-point
# matrix in its quasi-definite form, on the CPU.  It is found, not fetched: a
# Fortran library with METIS and a BLAS, built once per machine with the same
# compilers as this module (see cpp/third_party/build_mumps.sh), and found
# through its CMake package (-DMUMPS_ROOT=<prefix>).  The BLAS it links must be
# single-threaded; MUMPS's OpenMP team is the only parallelism.
if(PCB_NATIVE_MUMPS)
  enable_language(Fortran)
  # AOCC's flang names its OpenMP stub among the Fortran runtime libraries a
  # link needs; beside the real libomp it answers omp_* calls made through it
  # with one thread (threadpoolctl saw a pool stuck at 1).  MUMPS is built with
  # OpenMP, so the stub has nothing to stand in for.
  list(REMOVE_ITEM CMAKE_Fortran_IMPLICIT_LINK_LIBRARIES ompstub)
  find_package(MUMPS CONFIG REQUIRED COMPONENTS z)  # z: complex double
  target_sources(pcbcore PRIVATE cpp/src/linalg/symmetric_ldlt_mumps.cpp)
  # METIS 5.1's scivision build installs GKlib as a library of its own, which
  # MUMPS's package does not name; link it after METIS when it is there.
  find_library(PCB_GKLIB_LIBRARY NAMES GKlib HINTS ${MUMPS_ROOT} PATH_SUFFIXES lib lib64)
  target_link_libraries(pcbcore PRIVATE MUMPS::MUMPS $<$<BOOL:${PCB_GKLIB_LIBRARY}>:${PCB_GKLIB_LIBRARY}>)
  target_compile_definitions(pcbcore PUBLIC PCB_HAVE_MUMPS)
endif()

pybind11_add_module(_pcbcore MODULE cpp/bindings/module.cpp cpp/bindings/fem.cpp cpp/bindings/thermal.cpp cpp/bindings/emc.cpp cpp/bindings/coupling.cpp cpp/bindings/linalg.cpp)
target_compile_options(_pcbcore PRIVATE ${PCB_OPT_FLAGS})
target_link_libraries(_pcbcore PRIVATE pcbcore pcbcore_kernels)
# The generator expression keeps multi-config generators (Visual Studio)
# from appending a Release/ directory.
set_target_properties(_pcbcore PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_SOURCE_DIR}/src/electrical>")

# ---------------------------------------------------------------------------
# electrical._pcbcore_cuda (-DPCB_NATIVE_CUDA=ON): the FP32 inner solves of
# the prepared systems on a CUDA device.  It links the same pcbcore code as
# _pcbcore and takes the systems that module builds.  --fmad=false keeps
# products and sums apart, as the CPU gathers do.  CMAKE_CUDA_ARCHITECTURES
# defaults to Turing, Ampere and Ada (sm_75, sm_86, sm_89).
if(PCB_NATIVE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 86 89)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(pcbcore_cuda STATIC cpp/cuda/inner_pcg.cu)
  set_target_properties(pcbcore_cuda PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  target_include_directories(pcbcore_cuda PUBLIC cpp/include)
  target_compile_options(pcbcore_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -O3>)
  target_link_libraries(pcbcore_cuda PUBLIC CUDA::cudart_static)

  pybind11_add_module(_pcbcore_cuda MODULE cpp/bindings/cuda_module.cpp)
  target_compile_options(_pcbcore_cuda PRIVATE ${PCB_OPT_FLAGS})
  target_link_libraries(_pcbcore_cuda PRIVATE pcbcore pcbcore_kernels pcbcore_cuda)
  set_target_properties(_pcbcore_cuda PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_SOURCE_DIR}/src/electrical>")
endif()
