cmake_minimum_required(VERSION 3.24)

# -- Supported platform -------------------------------------------------------------------------
# Wheels exist for Linux (x86-64 and aarch64), Windows x64 and macOS arm64; anywhere else pip falls
# back to THIS source distribution, and the build dies inside project() with "No CMAKE_CXX_COMPILER
# could be found" -- a message about a missing compiler when the real answer is usually "not this
# operating system". Say the real answer first. A source build on a supported platform is fine and
# is exactly what the sdist is for; it is the unknown ones that get stopped here.
# (History: a Windows user met the CMake message on 2026-09-13; the wheel probe that followed showed
#  Windows and macOS build cleanly, so they became supported rather than rejected. Linux keeps the
#  OpenMP host backend; Windows and macOS get Serial, because AppleClang ships no OpenMP and MSVC
#  reports 2.0 whatever runtime is selected. suite/docs/RELEASE_PREP.md section 11.1.)
cmake_host_system_information(RESULT PECLET_HOST_OS QUERY OS_NAME)
if(NOT PECLET_HOST_OS MATCHES "^(Linux|Windows|macOS|Darwin)$" AND NOT PECLET_ALLOW_UNSUPPORTED_PLATFORM)
  message(FATAL_ERROR
    "peclet-amr is built and tested on Linux, Windows and macOS; this host reports ${PECLET_HOST_OS}.\n"
    "  Nothing here is known to be wrong with your platform -- it has simply never been tried.\n"
    "  To try it anyway, configure with -DPECLET_ALLOW_UNSUPPORTED_PLATFORM=ON and tell us how it\n"
    "  went: https://github.com/computational-chemical-engineering/peclet/issues\n"
    "  To run peclet right now with no install at all, open the quick start in a browser --\n"
    "    https://colab.research.google.com/github/computational-chemical-engineering/peclet/blob/main/docs/notebooks/quickstart_sphere.ipynb")
endif()

# --- Version: single-sourced from pyproject.toml (suite/docs/QUALITY_PLAN.md D4) ---
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" _peclet_amr_version_line REGEX "^version = \"")
string(REGEX MATCH "[0-9]+(\\.[0-9]+)*" PECLET_AMR_VERSION "${_peclet_amr_version_line}")
if(NOT PECLET_AMR_VERSION)
  message(FATAL_ERROR "peclet-amr: could not read `version = \"x.y.z\"` from pyproject.toml")
endif()
project(peclet_amr VERSION ${PECLET_AMR_VERSION} LANGUAGES CXX)

# peclet-amr — the block-local-Morton AMR octree and the collocated-projection Navier–Stokes solver
# on it (peclet::amr; Python `peclet.amr`), relocated out of peclet-core with its history on
# 2026-09-10 (suite/docs/QUALITY_PLAN.md D6 / G.2). Header-only C++20 over peclet-core (the
# decomposition, halos, geometry and the face-CSR solver layer) and peclet-morton (Z-order codes),
# compiled through Kokkos (CUDA / HIP / OpenMP — the backend is whatever prefix CMAKE_PREFIX_PATH
# points at, e.g. ../extern/install/host-openmp from ../tools/bootstrap_deps.sh) over MPI.
#
# Build (the suite layout, core + morton as siblings):
#   cmake -S . -B build -DCMAKE_PREFIX_PATH="$PWD/../extern/install/host-openmp" \
#         -DPECLET_AMR_BUILD_TESTS=ON      # MPI + a Kokkos prefix are required
#   cmake --build build -j       ->  build/peclet/amr/_amr.*.so  (import peclet.amr)
#   ctest --test-dir build --output-on-failure -LE bench

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# MPI is REQUIRED: the distributed octree / flow (LeafHalo, DistributedOctree, rebalance, the
# multi-rank step) and the Python module (whose DistributedOctree runs over MPI_COMM_WORLD) link
# it, and the device flow reaches core's Kokkos grid halo, which has no no-MPI stub (core's
# mpi_stub.hpp covers the host halo only — a Kokkos + no-MPI build was never a core configuration).
# The Python module `peclet.amr` (nanobind, found via the active interpreter).
option(PECLET_AMR_BUILD_PYTHON "Build the peclet.amr Python module" ON)
# Tests: registers the C++ battery (tests/), the benchmarks + measurement studies (label `bench`)
# and the Python ctests (test_amr.py serial + np=2, state_hash.py). OFF by default so a
# `pip install .` is unaffected; ON in CI and the dev recipe.
option(PECLET_AMR_BUILD_TESTS "Build and register the peclet-amr test battery (ctest)" OFF)
# Redistributable single-GPU CUDA wheel: libcudart from the `nvidia-cuda-runtime` PyPI wheel.
option(PECLET_CUDA_RUNTIME_WHEEL "RPATH the module to the nvidia-cuda-runtime wheel's libcudart" OFF)

# --- Dependencies (cmake/PecletDeps.cmake): Kokkos from the prefix (or vendored), the core + morton
#     headers from the sibling checkouts ../core and ../morton (or fetched at their pins). ---
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(PecletDeps)
peclet_require_kokkos()
peclet_sibling_include(peclet-core   "${PECLET_CORE_TAG}"   "../core"   PECLET_CORE_INCLUDE)
peclet_sibling_include(peclet-morton "${PECLET_MORTON_TAG}" "../morton" PECLET_MORTON_INCLUDE)

# Host floating-point contraction (the rule core and flow follow, suite/docs/DECISIONS.md "Host
# launch rule" and "core host builds compile with -ffp-contract=off"): on a HOST Kokkos backend (no
# CUDA, no HIP) every amr target -- the Python module, the tests and the benchmarks, which is why
# this is directory-scoped and precedes them -- compiles with -ffp-contract=off, so no compiler
# default can fuse a*b+c into an FMA. Where GCC's default -ffp-contract=fast fuses depends on the
# inlining context: a verbatim split of buildGhostOverlaySampled once changed the module's state
# hashes, and with the flag base and head were identical. With contraction off, the module's -mfma
# (below) only turns the explicit std::fma of core's scene layer into an instruction instead of a
# libm call. Device builds are untouched: nvcc keeps --fmad=true for device code.
set(_peclet_amr_host_backend OFF)
if(NOT Kokkos_ENABLE_CUDA AND NOT Kokkos_ENABLE_HIP)
  set(_peclet_amr_host_backend ON)
endif()
if(_peclet_amr_host_backend AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  message(STATUS "peclet-amr: host build -> -ffp-contract=off")
endif()

# --- Header-only library target: peclet::amr = include/ + core + morton + Kokkos (+ MPI). ---
add_library(peclet_amr INTERFACE)
add_library(peclet::amr ALIAS peclet_amr)
target_include_directories(peclet_amr INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${PECLET_CORE_INCLUDE}>
  $<BUILD_INTERFACE:${PECLET_MORTON_INCLUDE}>
  $<INSTALL_INTERFACE:include>)
target_compile_features(peclet_amr INTERFACE cxx_std_20)
# morton in Kokkos mode: MORTON_HD resolves to KOKKOS_FUNCTION, so the block octree, the cut-cell
# closures and the face-CSR row kernels are device-callable on every backend.
target_link_libraries(peclet_amr INTERFACE Kokkos::kokkos)
target_compile_definitions(peclet_amr INTERFACE MORTON_ENABLE_KOKKOS=1)

find_package(MPI REQUIRED COMPONENTS CXX)
# Pin MPIEXEC_EXECUTABLE to the launcher next to mpicxx (cmake/PecletAmrPinMpiexec.cmake): a
# foreign launcher on PATH silently runs every rank as a singleton.
include(PecletAmrPinMpiexec)
target_link_libraries(peclet_amr INTERFACE MPI::MPI_CXX)
message(STATUS "peclet-amr: MPI ${MPI_CXX_COMPILER}")

# --- Python module: peclet.amr (private extension `_amr`, re-exported by peclet/amr/__init__.py,
#     kept as a plain file under packaging/ and staged into <build>/peclet/amr so
#     `PYTHONPATH=<build> python …` works in the dev loop). ---
if(PECLET_AMR_BUILD_PYTHON)
  peclet_require_nanobind()
  # NB_STATIC: bundle nanobind's runtime. NOMINSIZE: nanobind's default -Os is rejected by nvcc
  # ("'s': expected a number") since the Kokkos device sources compile as CXX through the launch
  # compiler.
  nanobind_add_module(amr NB_STATIC NOMINSIZE python/amr_bindings.cpp)
  set_target_properties(amr PROPERTIES OUTPUT_NAME _amr   # -> peclet.amr._amr (NB_MODULE(_amr))
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/peclet/amr")
  target_link_libraries(amr PRIVATE peclet_amr)
  # `peclet.amr.build_toolchain`: the byte gate (python/state_hash.py) compares hashes only between
  # builds of one toolchain — the last bits of a Krylov solve depend on the compiler, its version and
  # the optimisation level — and SKIPS (77) against a reference recorded elsewhere.
  target_compile_definitions(amr PRIVATE
    "PECLET_AMR_BUILD_TOOLCHAIN=\"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} ${CMAKE_BUILD_TYPE} ${CMAKE_SYSTEM_PROCESSOR} Kokkos ${Kokkos_VERSION}\"")
  # -mfma on the HOST halves of the MODULE only (docs/amr_setup_parallel_plan.md rung 0b): the
  # scene layer's fma-canonical expressions otherwise compile std::fma to a libm CALL — measured
  # ~15% of setSolid at one thread. nvcc route: -Xcompiler. std::fma itself is correctly rounded
  # either way; the flag also lets gcc CONTRACT ordinary a*b+c, which is why it stays off the test
  # binaries (amr_multigrid / amr_fv_openness gate host vs device BIT-exact on host backends — with
  # the flag on both halves they drift by 1 ulp) — exactly the placement peclet-core had.
  target_compile_options(amr PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-mfma>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-mfma>)
  if(Kokkos_ENABLE_HIP)
    # HIP/lld: nanobind's hidden visibility + --gc-sections drop Kokkos vtables the host objects
    # reference (see flow/CMakeLists.txt); default visibility, keep sections, on the HIP path only.
    set_target_properties(amr PROPERTIES CXX_VISIBILITY_PRESET default)
    target_link_options(amr PRIVATE -Wl,--no-gc-sections)
  endif()
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/packaging/amr_init.py
                 ${CMAKE_CURRENT_BINARY_DIR}/peclet/amr/__init__.py COPYONLY)
  # Type stub (packaging/_amr.pyi, generated by `python -m nanobind.stubgen -m peclet.amr._amr`
  # against the built module — regenerate after changing a binding), staged beside the extension
  # with the PEP 561 marker. python/test_stub_sync.py (ctest python_stub_sync) fails when a public
  # name is missing from it or a stub name no longer exists.
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/packaging/_amr.pyi
                 ${CMAKE_CURRENT_BINARY_DIR}/peclet/amr/_amr.pyi COPYONLY)
  file(TOUCH ${CMAKE_CURRENT_BINARY_DIR}/peclet/amr/py.typed)
  if(PECLET_CUDA_RUNTIME_WHEEL)
    set_target_properties(amr PROPERTIES
      INSTALL_RPATH "$ORIGIN/../../nvidia/cu13/lib" INSTALL_RPATH_USE_LINK_PATH OFF)
  endif()
  if(DEFINED SKBUILD)
    install(TARGETS amr LIBRARY DESTINATION peclet/amr COMPONENT python)
    install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/packaging/amr_init.py
            DESTINATION peclet/amr RENAME __init__.py COMPONENT python)
    install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/packaging/_amr.pyi
                  ${CMAKE_CURRENT_BINARY_DIR}/peclet/amr/py.typed
            DESTINATION peclet/amr COMPONENT python)
  endif()
  message(STATUS "peclet-amr: Python module peclet.amr (Kokkos ${Kokkos_VERSION}, ${Kokkos_DEVICES})")
endif()

# --- Install: the headers + an exported header-only target (find_package(peclet-amr CONFIG)). The
#     core / morton includes are BUILD_INTERFACE-only; an installed consumer supplies its own. ---
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set_target_properties(peclet_amr PROPERTIES EXPORT_NAME amr)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS peclet_amr EXPORT peclet-amrTargets)
install(EXPORT peclet-amrTargets NAMESPACE peclet::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/peclet-amr)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/peclet-amrConfigVersion.cmake"
                                 COMPATIBILITY SameMajorVersion)
configure_package_config_file(cmake/peclet-amrConfig.cmake.in
                              "${CMAKE_CURRENT_BINARY_DIR}/peclet-amrConfig.cmake"
                              INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/peclet-amr)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/peclet-amrConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/peclet-amrConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/peclet-amr)

# --- Tests + benchmarks: ONE registration protocol (cmake/PecletAmrTest.cmake: SKIP_RETURN_CODE 77,
#     labels mpi / np8 / bench / python). ---
if(PECLET_AMR_BUILD_TESTS)
  enable_testing()
  include(PecletAmrTest)
  add_subdirectory(tests)
  add_subdirectory(benchmarks)
  if(TARGET amr)
    # The Python ctests run against the module staged in this build tree (PYTHONPATH=<build>).
    # PECLET_AMR_TEST_NP tells the script how many ranks ctest launched; it exits non-zero if
    # comm.size differs, so a launcher/mpi4py mismatch (N singletons) is a FAILURE, not a pass.
    set(_py_env "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME python_amr COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python/test_amr.py")
    set_tests_properties(python_amr PROPERTIES LABELS "python"
      ENVIRONMENT "${_py_env};PECLET_AMR_TEST_NP=1")
    add_test(NAME python_amr_np2
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python/test_amr.py" ${MPIEXEC_POSTFLAGS})
    set_tests_properties(python_amr_np2 PROPERTIES LABELS "mpi;python"
      ENVIRONMENT "${_py_env};PECLET_AMR_TEST_NP=2")
    # The seam-reconstruction tables (docs/amr_cf_convective.md §5.2, WO1 acceptance b/c): every
    # record checked cell by cell against an independent numpy rule on the graded N=32 mesh, and
    # the owned descriptors compared against the single-rank build at np = 2 and 4.
    add_test(NAME python_amr_seam_records
             COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python/test_amr_seam_records.py")
    set_tests_properties(python_amr_seam_records PROPERTIES LABELS "python"
      ENVIRONMENT "${_py_env};PECLET_AMR_TEST_NP=1;OMP_NUM_THREADS=1")
    foreach(_np 2 4)
      add_test(NAME python_amr_seam_records_np${_np}
               COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${_np} ${MPIEXEC_PREFLAGS}
                       "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python/test_amr_seam_records.py"
                       ${MPIEXEC_POSTFLAGS})
      set_tests_properties(python_amr_seam_records_np${_np} PROPERTIES LABELS "mpi;python"
        ENVIRONMENT "${_py_env};PECLET_AMR_TEST_NP=${_np};OMP_NUM_THREADS=1")
    endforeach()
    # The octree and the solid shifted together give the same flow, on one rank and on two.
    add_test(NAME python_origin_shift
             COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python/test_origin_shift.py")
    set_tests_properties(python_origin_shift PROPERTIES LABELS "python"
      ENVIRONMENT "${_py_env};PECLET_AMR_TEST_NP=1;OMP_NUM_THREADS=1")
    add_test(NAME python_origin_shift_np2
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python/test_origin_shift.py"
                     ${MPIEXEC_POSTFLAGS})
    set_tests_properties(python_origin_shift_np2 PROPERTIES LABELS "mpi;python"
      ENVIRONMENT "${_py_env};PECLET_AMR_TEST_NP=2;OMP_NUM_THREADS=1")
    # The binding refuses a NaN/Inf or inadmissible argument with ValueError naming the parameter,
    # and a valid one still passes (python/amr_bindings_checks.hpp). Table-driven pytest, one rank.
    add_test(NAME python_input_validation
             COMMAND "${Python_EXECUTABLE}" -m pytest -q -p no:cacheprovider
                     "${CMAKE_CURRENT_SOURCE_DIR}/python/test_input_validation.py")
    set_tests_properties(python_input_validation PROPERTIES LABELS "python"
      ENVIRONMENT "${_py_env};OMP_NUM_THREADS=1")
    # Flow.set_domain_bc: accepted strings and values, and what is refused (docs/amr_domain_bc.md).
    add_test(NAME python_domain_bc
             COMMAND "${Python_EXECUTABLE}" -m pytest -q -p no:cacheprovider
                     "${CMAKE_CURRENT_SOURCE_DIR}/python/test_domain_bc.py")
    set_tests_properties(python_domain_bc PROPERTIES LABELS "python"
      ENVIRONMENT "${_py_env};OMP_NUM_THREADS=1")
    # Cells of unequal width with a solid: the rotated problem gives the rotated answer.
    add_test(NAME python_stretched_cells
             COMMAND "${Python_EXECUTABLE}" -m pytest -q -p no:cacheprovider
                     "${CMAKE_CURRENT_SOURCE_DIR}/python/test_stretched_cells.py")
    set_tests_properties(python_stretched_cells PROPERTIES LABELS "python"
      ENVIRONMENT "${_py_env};OMP_NUM_THREADS=1")
    # The shipped type stub packaging/_amr.pyi lists every public name of the extension.
    add_test(NAME python_stub_sync
             COMMAND "${Python_EXECUTABLE}" -m pytest -q -p no:cacheprovider
                     "${CMAKE_CURRENT_SOURCE_DIR}/python/test_stub_sync.py")
    set_tests_properties(python_stub_sync PROPERTIES LABELS "python"
      ENVIRONMENT "${_py_env};OMP_NUM_THREADS=1")
    # The structural byte gate (QUALITY_PLAN §3.G): fixed-seed reference runs of every public entry
    # path, hashed; `--check python/state_hash_reference.json` fails on any drift. The reference is
    # toolchain-specific (its `toolchain` key); a build of another compiler / version / build type
    # exits 77 and ctest reports the gate SKIPPED (CI), never passed.
    add_test(NAME python_state_hash
             COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python/state_hash.py"
                     --check "${CMAKE_CURRENT_SOURCE_DIR}/python/state_hash_reference.json")
    set_tests_properties(python_state_hash PROPERTIES LABELS "python" SKIP_RETURN_CODE 77
      ENVIRONMENT "${_py_env};OMP_NUM_THREADS=1")
    # Uniform-grid parity against peclet.flow's collocated solver (docs/amr_flow_uniform_parity.md):
    # at lmax=0 the octree IS flow's structured brick, so the two engines must agree to solver
    # tolerance. flow lives in a SIBLING REPO and the two modules cannot share an interpreter, so
    # the gate shells out one subprocess per engine and is told where flow's build tree is by
    # PECLET_AMR_FLOW_PYTHONPATH (a PATH, not a numerics switch — QUALITY_PLAN D3). Unset or
    # missing => the gate exits 77 and ctest reports it SKIPPED, exactly as the morton-guarded
    # tests do; CI, which checks out no flow, therefore shows it skipped rather than absent.
    set(PECLET_AMR_FLOW_PYTHONPATH "" CACHE PATH
        "Build tree of a peclet.flow Python module; enables the uniform-grid parity ctest")
    add_test(NAME python_flow_parity
             COMMAND "${Python_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/study/flow_parity/parity_gate.py")
    set_tests_properties(python_flow_parity PROPERTIES LABELS "python" SKIP_RETURN_CODE 77
      ENVIRONMENT "PECLET_AMR_PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR};PECLET_AMR_FLOW_PYTHONPATH=${PECLET_AMR_FLOW_PYTHONPATH}")
    # The graded time-accurate gate (docs/amr_tg_graded.md): decaying Taylor-Green on a graded
    # octree with advection on, against the exact solution. Three facts, ~20 s: the advecting face
    # field is still a conservative flux there, a 2:1 sub-face is not a worse place for it than an
    # ordinary face, and the graded solver is second order in h. `bench` because it is a solve, not
    # a unit test -- it runs with the studies, not in the default battery.
    add_test(NAME python_amr_tg_graded
             COMMAND "${Python_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/study/amr_tg_graded.py" --gate)
    set_tests_properties(python_amr_tg_graded PROPERTIES LABELS "python;bench" SKIP_RETURN_CODE 77
      ENVIRONMENT "${_py_env}")
    # Lid cavity at Re 100 against Ghia et al. (docs/amr_domain_bc.md, gate G2).
    add_test(NAME python_amr_lid_cavity
             COMMAND "${Python_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/tests/study/amr_lid_cavity.py")
    set_tests_properties(python_amr_lid_cavity PROPERTIES LABELS "python;bench"
      ENVIRONMENT "${_py_env}")
  endif()
endif()
