import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes, MPOAlgorithmTypes
from pyblock2._pyscf import mcscf as b2mcscf
from cqed_rhf import CQED_RHF
from pyscf import gto
from pyscf.tools import molden

# const
model = "Naphtalene"
lam = np.array([0.0, 0.05, 0.00])
# act_idx
act_idx = [ix - 1 for ix in [27, 31, 32, 33, 34, 35, 36, 37, 44, 48]]
# DMRG
bond_dims = [250] * 4 + [500] * 4 + [1000]
noises = [1e-4] * 4 + [1e-5] * 4 + [0]
thrds = [1e-10] * 8


# molecular
mol = gto.M(
    atom="""
 C                  1.24488419    1.40227290    0.00000000
 H                 -1.24259572    2.48937110    0.00000000
 H                 -3.37724803   -1.24575773    0.00000000
 H                 -1.24259572   -2.48937110    0.00000000
 C                 -2.43345098   -0.70828680    0.00000000
 C                 -2.43345098    0.70828680   -0.00000000
 C                 -0.00000000    0.71720500    0.00000000
 H                  3.37724803    1.24575773    0.00000000
 H                 -3.37724803    1.24575773   -0.00000000
 C                  0.00000000   -0.71720500    0.00000000
 C                 -1.24488419   -1.40227290    0.00000000
 H                  3.37724803   -1.24575773   -0.00000000
 C                 -1.24488419    1.40227290    0.00000000
 C                  1.24488419   -1.40227290    0.00000000
 H                  1.24259572   -2.48937110    0.00000000
 H                  1.24259572    2.48937110   -0.00000000
 C                  2.43345098    0.70828680    0.00000000
 C                  2.43345098   -0.70828680   -0.00000000
        """,
    basis="cc-pvDZ",
    spin=0,
)

mol.set_common_orig((0.0, 0.0, 0.0))


# run cqed_rhf
cqed_rhf = CQED_RHF(mol, lam)
cqed_e, C = cqed_rhf.kernel()
print(f"Final SCF energy (PySCF): {cqed_rhf.pyscf_rhf_energy_:.10f}")
print(f"Final CQED_RHF energy: {cqed_e:.10f}")

mf = cqed_rhf.mf
mf.mo_occ = cqed_rhf.mo_occ_
mf.mo_energy = cqed_rhf.mo_energies_
mf.mo_coeff = C

with open(model + "_rhf.molden", "w") as f:
    molden.header(mol, f)
    molden.orbital_coeff(mol, f, mf.mo_coeff, ene=mf.mo_energy, occ=mf.mo_occ)


lo_coeff, lo_occ, lo_energy, nactorb, nactelec = b2mcscf.sort_orbitals(
    mol,
    mf.mo_coeff,
    mf.mo_occ,
    mf.mo_energy,
    cas_list=act_idx,
    do_loc=True,
    split_low=0.1,
    split_high=1.9,
)

assert nactorb == nactelec == 10
mf.mo_coeff = lo_coeff
mf.mo_occ = lo_occ
mf.mo_energy = lo_energy

with open(model + "_cas.molden", "w") as f:
    molden.header(mol, f)
    molden.orbital_coeff(mol, f, mf.mo_coeff, ene=mf.mo_energy, occ=mf.mo_occ)

# Get mo integral
ncas, n_elec, spin, ecore, h1e, g2e, dpq, de, orb_sym = cqed_rhf.get_mo_integrals(
    mf.mo_coeff, ncore=29, ncas=nactorb
)
print("ncas:", ncas, "n_elec:", n_elec, "spin:", spin, "ecore:", ecore)


# ============================================================
# CQED-DMRG: photon site at the LEFTMOST position
#
# site layout:
#
#   [ photon | orb 0 | orb 1 | ... | orb ncas-1 ]
#       0        1       2              ncas
#
# ============================================================

N_SITES_ELEC, N_SITES_PH = ncas, 1
L = N_SITES_ELEC + N_SITES_PH

N_ELEC, N_PH = n_elec, 7
OMEGA = 0.160984

PH_SITE = 0


# electronic orbital i -> DMRG site i + 1
def esite(i):
    return i + 1


driver = DMRGDriver(
    scratch="/nvme/Yxwxwx/nap_left",
    symm_type=SymmetryTypes.SZ,
    n_threads=16,
)

driver.initialize_system(
    n_sites=L,
    n_elec=N_ELEC,
    spin=spin,
    orb_sym=None,
)


# ============================================================
# Fiedler reorder electronic orbitals
# ============================================================

idx = driver.orbital_reordering(
    np.abs(h1e),
    np.abs(g2e),
)
print("reordering = ", idx)

h1e = h1e[np.ix_(idx, idx)]
g2e = g2e[np.ix_(idx, idx, idx, idx)]
dpq = dpq[np.ix_(idx, idx)]


# ============================================================
# Define local basis
#
# site 0       : photon
# sites 1..ncas: electronic orbitals
# ============================================================

site_basis = []
site_ops = []

Q = driver.bw.SX

for k in range(L):
    if k == PH_SITE:
        # ----------------------------------------------------
        # photon site
        # ----------------------------------------------------
        basis = [
            (Q(0, 0, 0), N_PH),
        ]

        ops = {
            "": np.identity(N_PH),
            # photon creation operator
            "E": np.diag(
                np.sqrt(np.arange(1, N_PH)),
                k=-1,
            ),
            # photon annihilation operator
            "F": np.diag(
                np.sqrt(np.arange(1, N_PH)),
                k=1,
            ),
        }

    else:
        # ----------------------------------------------------
        # electronic site
        # ----------------------------------------------------
        basis = [
            (Q(0, 0, 0), 1),
            (Q(1, 1, 0), 1),
            (Q(1, -1, 0), 1),
            (Q(2, 0, 0), 1),
        ]

        ops = {
            "": np.array(
                [
                    [1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ]
            ),
            # alpha creation
            "c": np.array(
                [
                    [0, 0, 0, 0],
                    [1, 0, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 1, 0],
                ]
            ),
            # alpha annihilation
            "d": np.array(
                [
                    [0, 1, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 1],
                    [0, 0, 0, 0],
                ]
            ),
            # beta creation
            "C": np.array(
                [
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                    [1, 0, 0, 0],
                    [0, -1, 0, 0],
                ]
            ),
            # beta annihilation
            "D": np.array(
                [
                    [0, 0, 1, 0],
                    [0, 0, 0, -1],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                ]
            ),
        }

    site_basis.append(basis)
    site_ops.append(ops)


driver.ghamil = driver.get_custom_hamiltonian(
    site_basis,
    site_ops,
)


# ============================================================
# Hamiltonian
# ============================================================

b = driver.expr_builder()


# ------------------------------------------------------------
# electronic one-body
#
# sum_ij h_ij (a+i a_j + b+i b_j)
# ------------------------------------------------------------

for i in range(N_SITES_ELEC):
    for j in range(N_SITES_ELEC):
        if abs(h1e[i, j]) > 1e-15:
            si = esite(i)
            sj = esite(j)

            b.add_term(
                "cd",
                [si, sj],
                h1e[i, j],
            )

            b.add_term(
                "CD",
                [si, sj],
                h1e[i, j],
            )


# ------------------------------------------------------------
# electronic two-body
# ------------------------------------------------------------

for i in range(N_SITES_ELEC):
    for j in range(N_SITES_ELEC):
        for k in range(N_SITES_ELEC):
            for l in range(N_SITES_ELEC):
                if abs(g2e[i, j, k, l]) > 1e-15:
                    coef = 0.5 * g2e[i, j, k, l]

                    si = esite(i)
                    sj = esite(j)
                    sk = esite(k)
                    sl = esite(l)

                    # alpha-alpha
                    b.add_term(
                        "ccdd",
                        [si, sk, sl, sj],
                        coef,
                    )

                    # beta-beta
                    b.add_term(
                        "CCDD",
                        [si, sk, sl, sj],
                        coef,
                    )

                    # alpha-beta
                    b.add_term(
                        "cCDd",
                        [si, sk, sl, sj],
                        coef,
                    )

                    # beta-alpha
                    b.add_term(
                        "CcdD",
                        [si, sk, sl, sj],
                        coef,
                    )


# ------------------------------------------------------------
# electron-photon coupling
#
# -sqrt(omega/2) * dpq_ij
#      (a+ + a) * E_ij
#
# photon is now site 0
# ------------------------------------------------------------

for i in range(N_SITES_ELEC):
    for j in range(N_SITES_ELEC):
        if abs(dpq[i, j]) > 1e-15:
            coef = -np.sqrt(OMEGA / 2.0) * dpq[i, j]

            si = esite(i)
            sj = esite(j)

            # alpha
            b.add_term(
                "cdE",
                [si, sj, PH_SITE],
                coef,
            )

            b.add_term(
                "cdF",
                [si, sj, PH_SITE],
                coef,
            )

            # beta
            b.add_term(
                "CDE",
                [si, sj, PH_SITE],
                coef,
            )

            b.add_term(
                "CDF",
                [si, sj, PH_SITE],
                coef,
            )


# ------------------------------------------------------------
# photon Hamiltonian
# ------------------------------------------------------------

# omega * a+ a
b.add_term(
    "EF",
    [PH_SITE, PH_SITE],
    OMEGA,
)

# dipole self / nuclear-electronic displacement terms
b.add_term(
    "E",
    [PH_SITE],
    np.sqrt(OMEGA / 2.0) * de,
)

b.add_term(
    "F",
    [PH_SITE],
    np.sqrt(OMEGA / 2.0) * de,
)

# constant contribution
b.add_const(0.5 * de**2 + ecore)


# ============================================================
# Build MPO
# ============================================================

mpo = driver.get_mpo(
    b.finalize(
        adjust_order=True,
        fermionic_ops="cdCD",
    ),
    algo_type=MPOAlgorithmTypes.FastBipartite,
)


# ============================================================
# DMRG
# ============================================================

mps = driver.get_random_mps(
    tag="KET",
    bond_dim=250,
    nroots=5,
)

energies = driver.dmrg(
    mpo,
    mps,
    n_sweeps=20,
    bond_dims=bond_dims,
    noises=noises,
    thrds=thrds,
    iprint=1,
)


# ============================================================
# Split state-averaged / multi-root MPS
# ============================================================

skets = []

for i in range(len(energies)):
    sket = driver.split_mps(
        mps,
        i,
        "SKET%d" % i,
    )
    skets.append(sket)


# ============================================================
# <S^2>
#
# IMPORTANT:
# all electronic site indices are shifted by +1
# ============================================================

b2 = driver.expr_builder()

# electronic DMRG-site indices:
#
# 1, 2, ..., N_SITES_ELEC
#
elec_ix1 = np.arange(
    1,
    N_SITES_ELEC + 1,
)

elec_ix2 = np.mgrid[
    1 : N_SITES_ELEC + 1,
    1 : N_SITES_ELEC + 1,
].reshape((2, -1))


b2.add_terms(
    "cd",
    0.75 * np.ones(elec_ix1.shape[0]),
    np.array([elec_ix1, elec_ix1]).T,
)

b2.add_terms(
    "CD",
    0.75 * np.ones(elec_ix1.shape[0]),
    np.array([elec_ix1, elec_ix1]).T,
)


b2.add_terms(
    "ccdd",
    0.25 * np.ones(elec_ix2.shape[1]),
    np.array(
        [
            elec_ix2[0],
            elec_ix2[1],
            elec_ix2[1],
            elec_ix2[0],
        ]
    ).T,
)

b2.add_terms(
    "cCDd",
    -0.25 * np.ones(elec_ix2.shape[1]),
    np.array(
        [
            elec_ix2[0],
            elec_ix2[1],
            elec_ix2[1],
            elec_ix2[0],
        ]
    ).T,
)

b2.add_terms(
    "CcdD",
    -0.25 * np.ones(elec_ix2.shape[1]),
    np.array(
        [
            elec_ix2[0],
            elec_ix2[1],
            elec_ix2[1],
            elec_ix2[0],
        ]
    ).T,
)

b2.add_terms(
    "CCDD",
    0.25 * np.ones(elec_ix2.shape[1]),
    np.array(
        [
            elec_ix2[0],
            elec_ix2[1],
            elec_ix2[1],
            elec_ix2[0],
        ]
    ).T,
)

b2.add_terms(
    "cCDd",
    -0.5 * np.ones(elec_ix2.shape[1]),
    np.array(
        [
            elec_ix2[0],
            elec_ix2[1],
            elec_ix2[0],
            elec_ix2[1],
        ]
    ).T,
)

b2.add_terms(
    "CcdD",
    -0.5 * np.ones(elec_ix2.shape[1]),
    np.array(
        [
            elec_ix2[1],
            elec_ix2[0],
            elec_ix2[1],
            elec_ix2[0],
        ]
    ).T,
)


ssq_mpo = driver.get_mpo(
    b2.finalize(
        adjust_order=True,
        fermionic_ops="cdCD",
    ),
    algo_type=MPOAlgorithmTypes.FastBipartite,
)


# ============================================================
# photon number <a+ a>
# ============================================================

b3 = driver.expr_builder()

b3.add_term(
    "EF",
    [PH_SITE, PH_SITE],
    1.0,
)

nph_mpo = driver.get_mpo(
    b3.finalize(
        adjust_order=True,
        fermionic_ops="cdCD",
    ),
    algo_type=MPOAlgorithmTypes.FastBipartite,
)


# ============================================================
# Results
# ============================================================

for i in range(len(energies)):
    ssq = driver.expectation(
        skets[i],
        ssq_mpo,
        skets[i],
    )

    nph = driver.expectation(
        skets[i],
        nph_mpo,
        skets[i],
    )

    print(
        f"DMRG energy = {energies[i]:.16f}, "
        f"Spin square = {ssq:.6f}, "
        f"Phonon number = {nph:.6f}"
    )
