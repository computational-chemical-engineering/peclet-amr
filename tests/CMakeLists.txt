# Every test is registered through peclet_amr_add_test / peclet_amr_add_mpi_test
# (cmake/PecletAmrTest.cmake): SKIP_RETURN_CODE 77 and the mpi / np8 / bench labels live there.
# Every binary links peclet::amr (the headers + core + morton + Kokkos + MPI).
# The ctest NAMES are the ones the battery had in peclet-core (relocated 2026-09-10), so the
# per-test history in that repo's logs still applies.

function(_amr_test_exe target)
  add_executable(${target} ${target}.cpp)
  target_link_libraries(${target} PRIVATE peclet::amr)
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endfunction()

# ---- single-rank, host octree + serial oracle -----------------------------------------------------
# block_octree       per-block adaptive octree vs the tests/oracle/morton_octree.hpp std::map oracle
# amr_vtu            leaf fields + VTU (UnstructuredGrid) output
# amr_sdf            SDF-driven refinement (refineToSdf) over the shared peclet::core::geom SDF
# amr_poisson        cell-centred FV Poisson on the octree + geometric multigrid
# amr_transfer       restriction / prolongation transfers
# amr_adapt          solution-adaptive refinement (Löhner indicator, conservative remap)
# amr_adapt_transport  adaptivity under explicit scalar transport
# amr_cf_quadratic   quadratic coarse-fine flux + refluxing (2nd-order C/F interface)
# amr_openness       cut-cell openness folded into operator + MG coarsening
# amr_cut_cell       cut-cell Dirichlet sub-cell BC (the xi-polynomial scheme) + kappa
# amr_flow           collocated Stokes momentum+pressure step (host oracle)
# amr_drag           Stokes sphere-array drag vs Zick & Homsy: convergence trend
# amr_face_field     ABC/Basilisk divergence-free face field (uniform + graded 2:1)
# amr_barnes_hut     Barnes-Hut particle-tree mode over the octree
# amr_transport      explicit FV scalar transport (advection-diffusion) on the octree
# amr_cf_vector      C/F interface schemes (cf_scheme.hpp): Martin–Cartwright quadratic deltas
# amr_seam_split     the face value at and beside 2:1 seams vs an independent assembly of its rules,
#                    and the source it gives the odd-even pressure mode
# amr_mg_predict     the predicted pressure-MG ladder (docs/amr_mg_depth.md §6.7) vs the built one
foreach(t IN ITEMS block_octree amr_vtu amr_sdf amr_poisson amr_transfer amr_adapt amr_adapt_transport
                   amr_cf_quadratic amr_openness amr_cut_cell amr_flow amr_drag amr_face_field
                   amr_barnes_hut amr_transport amr_cf_vector amr_seam_split amr_mg_predict)
  _amr_test_exe(test_${t})
  peclet_amr_add_test(${t} test_${t})
endforeach()

# ---- single-rank, device (Kokkos) solver stack ----------------------------------------------------
# block_octree_view  device locate / face-neighbour queries vs the host BlockOctree
# amr_fv_op          device FV operator
# amr_assembly       device operator assembly
# amr_momentum_assembly  device momentum (cut-cell + FOU advection) assembly
# amr_facegeom       device face-geometry assembly
# amr_multigrid      device multigrid V-cycle
# amr_domain_poisson per-face domain boundary conditions of the pressure operator + MG-PCG, docs/amr_domain_bc.md
# amr_domain_bc      closed domain faces (wall, inflow, slip) of the collocated flow, docs/amr_domain_bc.md
# amr_fluid_parts    a solid that cuts the fluid into parts: one pressure constant each (aperture projection)
# amr_divergence_stop  AUTO refuses the aperture projection with closed faces; step throws on a blow-up
# amr_mg_lift        the level below the root brick (root lift) vs the deeper-tree emulation
# amr_mg_bottom      the exact (agglomerated GraphAMG-PCG) coarsest-level solve, docs/amr_mg_depth.md §6.6
# amr_fv_openness    device openness-folded operator
# amr_kappa_restrict / amr_kappa_dirichlet  kappa restriction / Dirichlet closure on device
# amr_pcg            MG-preconditioned CG over the device V-cycle
# amr_momentum       device momentum operator + BiCGStab vs the host AmrCutCell
# amr_flow_solver    the device AmrFlow step vs the host oracle + analytic solutions
# amr_stability_guard  no face-acceleration kick: seeded-checkerboard growth + dt-independent steady
#                    state (flow doc/collocated_varrho_forces.md §7.6; suite-wide register)
# amr_stability_guard_domain  the same with walls and slip planes on all six faces (gate G6)
# amr_domain_orders  orders of a manufactured steady Stokes flow in a no-slip box (gate G5)
foreach(t IN ITEMS block_octree_view amr_fv_op amr_assembly amr_momentum_assembly amr_facegeom
                   amr_multigrid amr_domain_poisson amr_domain_bc amr_fluid_parts amr_divergence_stop amr_mg_lift amr_mg_bottom amr_fv_openness amr_kappa_restrict
                   amr_kappa_dirichlet
                   amr_pcg amr_momentum amr_flow_solver amr_stability_guard)
  _amr_test_exe(test_${t})
  peclet_amr_add_test(${t} test_${t})
endforeach()
# Each takes minutes: `bench`.
_amr_test_exe(test_amr_domain_orders)
# The patched mesh of G5 takes hours and is run by hand (`test_amr_domain_orders patch`).
peclet_amr_add_test(amr_domain_orders test_amr_domain_orders ARGS uniform check LABELS bench)
peclet_amr_add_test(amr_stability_guard_domain test_amr_stability_guard ARGS domain LABELS bench)
# Lid cavity with a refined lid corner against a uniform fine run: built, not registered (over a
# minute); run build/tests/study_amr_domain_cavity.
_amr_test_exe(study_amr_domain_cavity)

# ---- measurement studies (label `bench`: printed tables, no correctness gate) ---------------------
# study_amr_ghost_apriori      a-priori defect study for the collocated projection (ghost port step 0)
# study_amr_seam_census        M1 seam census (docs/amr_mixed_level_cut_band_plan.md §8)
# study_amr_seam_sample_order  M2 virtual-sample order study (§8 M2)
# study_amr_seam_march         M3 seam stability probe (§8 M3; ~3 min)
foreach(t IN ITEMS study_amr_ghost_apriori study_amr_seam_census study_amr_seam_sample_order
                   study_amr_seam_march)
  _amr_test_exe(${t})
  peclet_amr_add_test(${t} ${t} LABELS bench)
endforeach()

# ---- distributed (MPI): every test at np = 1, 2, 4, 8 (np8 = a local gate) -----------------------
  # host octree / halo / adapt / rebalance / Poisson + MG, and the device-resident distributed
  # view, leaf halo, momentum, flow MG, flow step, adaptive flow and the mixed-level seam, plus
  # the ladder below the root brick (amr_mg_lift_dist: the lockstep lift vs predictPressureLadder)
  # the throw of a diverged step (amr_distributed_divergence), and the connected sets of leaves
  # (amr_leaf_sets).
set(_mpi_tests amr_distributed amr_distributed_poisson amr_distributed_mg amr_distributed_fv
               amr_distributed_graded_mg amr_distributed_openness amr_distributed_adapt
               amr_distributed_rebalance amr_leaf_halo
               amr_distributed_view amr_leaf_halo_view amr_distributed_momentum
               amr_distributed_flow_mg amr_distributed_flow amr_distributed_adaptflow
               amr_distributed_seam amr_distributed_cf amr_distributed_outer_stop
               amr_distributed_divergence amr_distributed_ghost_parts amr_mg_lift_dist
               amr_leaf_sets
               amr_mg_tail amr_mg_bottom_dist amr_mg_stages)
foreach(t IN LISTS _mpi_tests)
  _amr_test_exe(test_${t}_mpi)
endforeach()
foreach(np IN ITEMS 1 2 4 8)
  foreach(t IN LISTS _mpi_tests)
    peclet_amr_add_mpi_test(${t}_np${np} test_${t}_mpi ${np})
  endforeach()
  # A regression here is a hang (ranks in different collectives), not a wrong number.
  set_tests_properties(amr_distributed_outer_stop_np${np} amr_distributed_divergence_np${np}
                       PROPERTIES TIMEOUT 300)
endforeach()

# Three blocks: a cut that no power of two gives.
peclet_amr_add_mpi_test(amr_leaf_sets_np3 test_amr_leaf_sets_mpi 3)

# ---- byte-gate driver (NOT a ctest): tests/regression/state_hash.py runs it under mpirun ----------
# regression_fv_dump  DistributedFvOperator (not exposed in peclet.amr) applied + Jacobi, hex dump
add_executable(regression_fv_dump regression/fv_dump.cpp)
target_link_libraries(regression_fv_dump PRIVATE peclet::amr)
