from pyscf import gto, scf
from cqed_rhf import CQED_RHF
from pyblock2.driver.core import DMRGDriver, SymmetryTypes, MPOAlgorithmTypes
import numpy as np
import os
import json

bond_lengths = [
    1.4,
    1.4163265306122448,
    1.4326530612244897,
    1.4489795918367345,
    1.4653061224489796,
    1.4816326530612245,
    1.4979591836734694,
    1.5142857142857142,
    1.530612244897959,
    1.546938775510204,
    1.5632653061224488,
    1.5795918367346937,
    1.5959183673469388,
    1.6122448979591837,
    1.6285714285714286,
    1.6448979591836734,
    1.6612244897959183,
    1.6775510204081634,
    1.693877551020408,
    1.7102040816326531,
    1.726530612244898,
    1.7428571428571429,
    1.7591836734693878,
    1.7755102040816326,
    1.7918367346938777,
    1.8081632653061224,
    1.8244897959183675,
    1.8408163265306123,
    1.8571428571428572,
    1.873469387755102,
    1.889795918367347,
    1.906122448979592,
    1.9224489795918367,
    1.9387755102040818,
    1.9551020408163267,
    1.9714285714285715,
    1.9877551020408164,
    2.0040816326530613,
    2.0204081632653064,
    2.036734693877551,
    2.053061224489796,
    2.069387755102041,
    2.085714285714286,
    2.1020408163265305,
    2.1183673469387756,
    2.1346938775510207,
    2.1510204081632653,
    2.1673469387755104,
    2.183673469387755,
    2.2,
]
dmrg_energies = []
cqed_rhf_energies = []

LAM = np.array([0.0, 0.0, 0.05])
OMEGA = 0.12086
# DMRG
bond_dims = [250] * 4 + [500] * 4 + [1000]
noises = [1e-4] * 4 + [1e-5] * 4 + [0]
thrds = [1e-7] * 4 + [1e-8] * 4 + [1e-9]


for bond in bond_lengths:
    mol = gto.Mole()
    mol.atom = f"""
    Li 0 0 0
    H  0 0 {bond}
    """
    mol.symmetry = "c1"
    mol.basis = "6-311g"
    mol.build()

    cqed_rhf = CQED_RHF(mol, LAM)
    cqed_e, C = cqed_rhf.kernel()
    print(f"Final SCF energy (PySCF): {cqed_rhf.pyscf_rhf_energy_:.10f}")
    print(f"Final CQED_RHF energy: {cqed_e:.10f}")
    cqed_rhf_energies.append(cqed_e)

    mf = cqed_rhf.mf
    mf.mo_occ = cqed_rhf.mo_occ_
    mf.mo_energy = cqed_rhf.mo_energies_
    mf.mo_coeff = C

    # Get mo integral
    ncas, n_elec, spin, ecore, h1e, g2e, dpq, de, orb_sym = cqed_rhf.get_mo_integrals(
        mf.mo_coeff, ncore=0, ncas=None
    )
    print("ncas:", ncas, "n_elec:", n_elec, "spin:", spin, "ecore:", ecore)

    # The constant terms in CQED Hamiltonian
    N_SITES_ELEC, N_SITES_PH = ncas, 1  # only one phonon mode
    L = N_SITES_ELEC + N_SITES_PH
    N_ELEC, N_PH = n_elec, 11  # 10 photon
    OMEGA = 0.12086

    os.makedirs(f"/nvme/Yxwxwx/dmrg_scratch/{bond}", exist_ok=True)
    driver = DMRGDriver(
        scratch=f"/nvme/Yxwxwx/dmrg_scratch/{bond}",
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
            if abs(h1e[i, j]) > 1e-10:
                b.add_term("cd", [i, j], h1e[i, j])
                b.add_term("CD", [i, j], h1e[i, j])

    # elec two-body terms
    for i in range(N_SITES_ELEC):
        for j in range(N_SITES_ELEC):
            for k in range(N_SITES_ELEC):
                for l in range(N_SITES_ELEC):
                    if abs(g2e[i, j, k, l]) > 1e-10:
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
            if abs(dpq[i, j]) > 1e-10:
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
    mps = driver.get_random_mps(tag="KET", bond_dim=250, nroots=8)
    energies = driver.dmrg(
        mpo,
        mps,
        n_sweeps=20,
        bond_dims=bond_dims,
        noises=noises,
        thrds=thrds,
        iprint=0,
    )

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

    dmrg_energies.append(energies)

data_to_save = {
    "bond_lengths": bond_lengths,
    "cqed_rhf_energies": cqed_rhf_energies,
    "dmrg_energies": dmrg_energies,
}

output_filename = "lih_dmrg_data.json"
with open(output_filename, "w") as f:
    json.dump(data_to_save, f, indent=4)

print(f"\ndata saved to {output_filename}")
for i in range(len(dmrg_energies)):
    print(f"bond length = {bond_lengths[i]}")
    print("DMRG energies = \n", dmrg_energies[i])
