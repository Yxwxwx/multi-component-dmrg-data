import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes, MPOAlgorithmTypes
from pyblock2._pyscf import mcscf as b2mcscf
from cqed_rhf import CQED_RHF
from pyscf import gto, mcscf
from pyscf.tools import molden

# const
model = "Pentacene"
lam = np.array([0.0, 0.03, 0.00])
# act_idx
act_idx = [
    ix - 1
    for ix in [
        57,
        59,
        62,
        66,
        67,
        68,
        69,
        70,
        71,
        72,
        73,
        74,
        75,
        76,
        77,
        78,
        79,
        82,
        91,
        96,
        98,
        100,
    ]
]
# DMRG
bond_dims = [250] * 4 + [500] * 4 + [1000]
noises = [1e-4] * 4 + [1e-5] * 4 + [0]
thrds = [1e-7] * 4 + [1e-8] * 4 + [1e-9]


# molecular
mol = gto.M(
    atom="""
 C                  2.46726801   -1.40805903    0.00000000
 C                  1.22631101   -0.72868001    0.00000000
 C                 -0.00000000    1.40862500    0.00000000
 C                  1.22631101    0.72868001   -0.00000000
 H                 -0.00000000   -2.49612200    0.00000000
 H                  2.46751705    2.49566697    0.00000000
 C                  2.46726801    1.40805903   -0.00000000
 H                  4.93934999   -2.49720405    0.00000000
 C                  3.67806301   -0.72769204    0.00000000
 C                 -3.67806301    0.72769204    0.00000000
 H                  2.46751705   -2.49566697    0.00000000
 C                  3.67806301    0.72769204   -0.00000000
 H                  7.06424903    1.24729393    0.00000000
 C                  0.00000000   -1.40862500    0.00000000
 C                 -1.22631101   -0.72868001    0.00000000
 C                 -1.22631101    0.72868001    0.00000000
 C                 -6.11690997    0.71642306    0.00000000
 H                 -0.00000000    2.49612200    0.00000000
 C                 -2.46726801   -1.40805903    0.00000000
 H                 -2.46751705   -2.49566697    0.00000000
 C                 -2.46726801    1.40805903    0.00000000
 C                 -3.67806301   -0.72769204    0.00000000
 H                 -2.46751705    2.49566697    0.00000000
 C                 -4.94108699   -1.41033795    0.00000000
 H                 -7.06424903   -1.24729393    0.00000000
 C                 -6.11690997   -0.71642306    0.00000000
 H                 -4.93934999   -2.49720405    0.00000000
 C                 -4.94108699    1.41033795   -0.00000000
 H                 -7.06424903    1.24729393    0.00000000
 H                 -4.93934999    2.49720405    0.00000000
 C                  4.94108699   -1.41033795   -0.00000000
 C                  4.94108699    1.41033795    0.00000000
 H                  4.93934999    2.49720405   -0.00000000
 C                  6.11690997   -0.71642306    0.00000000
 C                  6.11690997    0.71642306   -0.00000000
 H                  7.06424903   -1.24729393    0.00000000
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

assert nactorb == nactelec == 22
mf.mo_coeff = lo_coeff
mf.mo_occ = lo_occ
mf.mo_energy = lo_energy

with open(model + "_cas.molden", "w") as f:
    molden.header(mol, f)
    molden.orbital_coeff(mol, f, mf.mo_coeff, ene=mf.mo_energy, occ=mf.mo_occ)

mc = mcscf.CASSCF(mf, nactorb, nactelec)
ncore = mc.ncore
ncas = nactorb
n_elec = nactelec

# Get mo integral
ncas, n_elec, spin, ecore, h1e, g2e, dpq, de, orb_sym = cqed_rhf.get_mo_integrals(
    mf.mo_coeff, ncore=ncore, ncas=ncas
)
print("ncas:", ncas, "n_elec:", n_elec, "spin:", spin, "ecore:", ecore)


# The constant terms in CQED Hamiltonian
N_SITES_ELEC, N_SITES_PH = ncas, 1  # only one phonon mode
L = N_SITES_ELEC + N_SITES_PH
N_ELEC, N_PH = n_elec, 7  # 6 phonons
OMEGA = 0.11840

driver = DMRGDriver(
    scratch="/nvme/Yxwxwx/Pentacene_0.03",
    symm_type=SymmetryTypes.SZ,
    n_threads=8,
    stack_mem=200 << 30,
)
driver.initialize_system(n_sites=L, n_elec=N_ELEC, spin=spin, orb_sym=None)

# fielder reorder
idx = driver.orbital_reordering(np.abs(h1e), np.abs(g2e))
print("reordering = ", idx)
h1e = h1e[np.ix_(idx, idx)]
g2e = g2e[np.ix_(idx, idx, idx, idx)]
dpq = dpq[np.ix_(idx, idx)]


site_basis, site_ops = [], []
Q = driver.bw.SX  # quantum number wrapper (n_elec, 2 * spin, point group irrep)

for k in range(L):
    if k < N_SITES_ELEC:  # electron part
        basis = [
            (Q(0, 0, 0), 1),
            (Q(1, 1, 0), 1),
            (Q(1, -1, 0), 1),
            (Q(2, 0, 0), 1),
        ]  # [0ab2]
        ops = {
            "": np.array(
                [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
            ),  # identity
            "c": np.array(
                [[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]]
            ),  # alpha+
            "d": np.array(
                [[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
            ),  # alpha
            "C": np.array(
                [[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, -1, 0, 0]]
            ),  # beta+
            "D": np.array(
                [[0, 0, 1, 0], [0, 0, 0, -1], [0, 0, 0, 0], [0, 0, 0, 0]]
            ),  # beta
        }
    else:  # phonon part
        basis = [(Q(0, 0, 0), N_PH)]
        ops = {
            "": np.identity(N_PH),  # identity
            "E": np.diag(np.sqrt(np.arange(1, N_PH)), k=-1),  # ph+
            "F": np.diag(np.sqrt(np.arange(1, N_PH)), k=1),  # ph
            # "N": np.diag(np.arange(N_PH)),  # ph number
        }
    site_basis.append(basis)
    site_ops.append(ops)

driver.ghamil = driver.get_custom_hamiltonian(site_basis, site_ops)
b = driver.expr_builder()

# elec one-body terms
for i in range(N_SITES_ELEC):
    for j in range(N_SITES_ELEC):
        if abs(h1e[i, j]) > 1e-15:
            b.add_term("cd", [i, j], h1e[i, j])
            b.add_term("CD", [i, j], h1e[i, j])

# elec two-body terms
for i in range(N_SITES_ELEC):
    for j in range(N_SITES_ELEC):
        for k in range(N_SITES_ELEC):
            for l in range(N_SITES_ELEC):
                if abs(g2e[i, j, k, l]) > 1e-15:
                    coef = 0.5 * g2e[i, j, k, l]
                    # alpha-alpha
                    b.add_term("ccdd", [i, k, l, j], coef)
                    # beta-beta
                    b.add_term("CCDD", [i, k, l, j], coef)
                    # alpha-beta
                    b.add_term("cCDd", [i, k, l, j], coef)
                    # beta-alpha
                    b.add_term("CcdD", [i, k, l, j], coef)

# elec-phonon terms
for i in range(N_SITES_ELEC):
    for j in range(N_SITES_ELEC):
        if abs(dpq[i, j]) > 1e-15:
            coef = -1.0 * np.sqrt(OMEGA / 2.0) * dpq[i, j]
            b.add_term("cdE", [i, j, N_SITES_ELEC], coef)
            b.add_term("CDE", [i, j, N_SITES_ELEC], coef)
            b.add_term("cdF", [i, j, N_SITES_ELEC], coef)
            b.add_term("CDF", [i, j, N_SITES_ELEC], coef)

# phonon terms
b.add_term("EF", [N_SITES_ELEC, N_SITES_ELEC], OMEGA)
b.add_term("E", [N_SITES_ELEC], 1.0 * np.sqrt(OMEGA / 2.0) * de)
b.add_term("F", [N_SITES_ELEC], 1.0 * np.sqrt(OMEGA / 2.0) * de)

b.add_const(0.5 * de**2 + ecore)

mpo = driver.get_mpo(
    b.finalize(adjust_order=True, fermionic_ops="cdCD"),
    algo_type=MPOAlgorithmTypes.FastBipartite,
)
mps = driver.get_random_mps(tag="KET", bond_dim=250, nroots=5)
energies = driver.dmrg(
    mpo,
    mps,
    n_sweeps=30,
    bond_dims=bond_dims,
    noises=noises,
    thrds=thrds,
    iprint=1,
)

# energies = [e + 0.5 * de**2 + ecore for e in energies]

# expectation value of <S^2>
skets = []
for i in range(len(energies)):
    sket = driver.split_mps(mps, i, "SKET%d" % i)
    # print("split mps = ", i)
    skets.append(sket)

# <S^2> MPO
b2 = driver.expr_builder()
ix1 = np.mgrid[:N_SITES_ELEC].ravel()
ix2 = np.mgrid[:N_SITES_ELEC, :N_SITES_ELEC].reshape((2, -1))
b2.add_terms("cd", 0.75 * np.ones(ix1.shape[0]), np.array([ix1, ix1]).T)
b2.add_terms("CD", 0.75 * np.ones(ix1.shape[0]), np.array([ix1, ix1]).T)
b2.add_terms(
    "ccdd",
    0.25 * np.ones(ix2.shape[1]),
    np.array([ix2[0], ix2[1], ix2[1], ix2[0]]).T,
)
b2.add_terms(
    "cCDd",
    -0.25 * np.ones(ix2.shape[1]),
    np.array([ix2[0], ix2[1], ix2[1], ix2[0]]).T,
)
b2.add_terms(
    "CcdD",
    -0.25 * np.ones(ix2.shape[1]),
    np.array([ix2[0], ix2[1], ix2[1], ix2[0]]).T,
)
b2.add_terms(
    "CCDD",
    0.25 * np.ones(ix2.shape[1]),
    np.array([ix2[0], ix2[1], ix2[1], ix2[0]]).T,
)
b2.add_terms(
    "cCDd",
    -0.5 * np.ones(ix2.shape[1]),
    np.array([ix2[0], ix2[1], ix2[0], ix2[1]]).T,
)
b2.add_terms(
    "CcdD",
    -0.5 * np.ones(ix2.shape[1]),
    np.array([ix2[1], ix2[0], ix2[1], ix2[0]]).T,
)

# ssq_mpo = driver.get_spin_square_mpo(iprint=0)
ssq_mpo = driver.get_mpo(
    b2.finalize(adjust_order=True, fermionic_ops="cdCD"),
    algo_type=MPOAlgorithmTypes.FastBipartite,
)

# phonon number MPO
b3 = driver.expr_builder()
b3.add_term("EF", [N_SITES_ELEC, N_SITES_ELEC], 1.0)
nph_mpo = driver.get_mpo(
    b3.finalize(adjust_order=True, fermionic_ops="cdCD"),
    algo_type=MPOAlgorithmTypes.FastBipartite,
)

# print results
for i in range(len(energies)):
    ssq = driver.expectation(skets[i], ssq_mpo, skets[i])
    nph = driver.expectation(skets[i], nph_mpo, skets[i])
    print(
        f"DMRG energy = {energies[i]:.16f}, Spin square = {ssq:.6f}, Phonon number = {nph:.6f}"
    )
