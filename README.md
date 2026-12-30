# How long is exp(-iHt) the shortest path?

Paper, code and data by Yitzchak Shmalo.

In Nielsen's complexity geometry, directions that are not easy carry a penalty. The paper asks for how long
the curve exp(-iHt) stays locally shortest, that is, when its first conjugate point appears. For a Gaussian
unitary ensemble Hamiltonian on n qubits the first conjugate time is, up to powers of n, the smaller of the
penalty and 4^n. The statements and their proofs are in `paper/main.pdf`.

## Layout

- `paper/` the source, the figures and the PDF.
- `code/` the scripts and the data they produce (`*.jsonl`, one record per line).

## Running the code

Python 3 with the packages in `requirements.txt`. All computations are for small systems.

    cd code
    python test_small.py        # checks of the statements on 3 qubits
    python figures.py 1 2 3     # any of the figure numbers 1 to 25; output goes to paper/figs

`test_small.py` takes a few seconds. Some NumPy builds on macOS print divide and overflow warnings from
matrix products while it runs; the values printed there agree with a run without warnings.

| script | what it does |
|---|---|
| `geom.py` | conjugate points of exp(-iHt) in the penalty metric |
| `corr.py` | conjugate-free times from local autocorrelations (large-penalty limit) |
| `figures.py`, `fig_phase.py` | the figures of the paper |
| `certified.py`, `certify_crossings.py` | conjugate-free times for random matrices and spin chains, and a check of the crossing values |
| `chains_exact.py`, `field_chain.py` | exact first conjugate times for chains, and the chain in a field |
| `scan_first_zero.py`, `scan_n4.py` | fine scans for earlier zeros |
| `check_reduction.py`, `check_sff_bound.py`, `galerkin_check.py` | numerical checks of steps used in the proofs |
| `scale.py`, `finite_size.py`, `large_penalty.py` | dependence on size and penalty |
| `limit.py`, `limit_fourier.py`, `limit_scan.py`, `limit_weight.py`, `check_sub*.py` | the limit of large penalty |
| `poisson_limit.py`, `poisson_small_mu.py` | independent eigenvalues against GUE |
| `sharp.py` | penalty linear in the time |
| `test_small.py`, `test_corr.py` | tests |

Scripts that take arguments (`n` qubits, `seed` of the random matrix, `mu` penalty):

    certified.py gue n [n ...]              certified.py chain n
    chains_exact.py n mu,mu,... chaotic,integrable,gue1
    field_chain.py n                        finite_size.py n [n ...]
    large_penalty.py n seed [mu] [h]        scale.py n [n ...]
    limit_fourier.py n seed [OMEGA]         limit_scan.py n seed OMEGA lo hi [seconds]
    limit_weight.py n seed weight OMEGA lo hi [seconds]
    poisson_limit.py n seed0 nseeds OMEGA   poisson_small_mu.py nseeds
    test_corr.py n k                        figures.py number [number ...]
