# most of this is chat code
from __future__ import annotations
import numpy as np
from typing import Tuple, List, Optional

# --------------- Core utilities ---------------
def cut_value_np(W: np.ndarray, s: np.ndarray) -> float:
    """
    W: (n,n) symmetric, zero diagonal; s: (n,) with entries in {-1, +1}
    Cut(W, s) = 1/4 * (sum_ij W_ij - s^T W s), where sum includes both (i,j) and (j,i).
    """
    s = np.asarray(s, dtype=float)
    # if s.ndim != 1 or s.shape[0] != W.shape[0]:
    #     raise ValueError("s must be shape (n,).")
    if not np.all(np.isin(s, [-1.0, 1.0])):
        raise ValueError("s must contain only ±1.")
    sumW = float(W.sum())                     # counts (i,j) and (j,i)
    sWs  = float(s @ (W @ s))
    return 0.25 * (sumW - sWs)

def _partition_from_s(s: np.ndarray) -> Tuple[List[int], List[int]]:
    A = np.where(s > 0)[0].tolist()
    B = np.where(s < 0)[0].tolist()
    return A, B

# --------------- Heuristic: multi-restart 1-flip local search ---------------

def maxcut_local_search_np(
    W: np.ndarray,
    restarts: int = 64,
    seed: Optional[int] = None,
    tol: float = 1e-12,
) -> Tuple[float, List[int], List[int], np.ndarray]:
    """
    Fast NumPy local search for Max-Cut.
    - Start from random ±1 assignment s.
    - Gain of flipping i: Δ_i = s_i * (W @ s)_i
    - Greedily flip the best positive gain until no single flip helps.
    - Repeat for 'restarts' random starts; return the best.

    Returns: (best_value, A, B, s) where s is the ±1 assignment.
    """
    rng = np.random.default_rng(seed)
    n = W.shape[0]

    best_val = -np.inf
    best_s = None

    for _ in range(max(1, int(restarts))):
        # Random ±1 start
        s = rng.choice([-1.0, 1.0], size=n)
        h = W @ s  # h_i = (W s)_i

        improved = True
        while improved:
            # Gain vector: Δ = s * h
            gains = s * h
            i = int(np.argmax(gains))
            best_gain = gains[i]

            if best_gain > tol:
                # Flip vertex i
                si_old = s[i]
                s[i] = -si_old
                # Efficiently update h = W @ s after flipping one bit:
                # new_h = old_h - 2 * s_old * W[:, i]
                h = h - 2.0 * si_old * W[:, i]
                improved = True
            else:
                improved = False

        val = cut_value_np(W, s)
        if val > best_val:
            best_val = val
            best_s = s.copy()

    A, B = _partition_from_s(best_s)
    return float(best_val), A, B, best_s

# --------------- Exact (small n): brute force over assignments ---------------

def maxcut_bruteforce_np(
    W: np.ndarray,
    max_n: int = 22,
) -> Tuple[float, List[int], List[int], np.ndarray]:
    """
    Exact solver by enumerating all ±1 assignments.
    WARNING: O(2^n). Only feasible for small graphs (n <= ~22).

    Returns: (opt_value, A, B, s_opt)
    """
    n = W.shape[0]
    # if n > max_n:
    #     raise ValueError(f"n={n} too large for brute force (max_n={max_n}).")

    sumW = float(W.sum())
    best_val = -np.inf
    best_s = None

    # Enumerate 0..2^n - 1; map bits to ±1
    for mask in range(1 << n):
        # Build s as ±1 from bits of mask
        bits = ((mask >> np.arange(n)) & 1).astype(float)
        s = np.where(bits > 0.5, 1.0, -1.0)
        sWs = float(s @ (W @ s))
        val = 0.25 * (sumW - sWs)
        if val > best_val:
            best_val = val
            best_s = s

    A, B = _partition_from_s(best_s)
    return float(best_val), A, B, best_s



def solve_with_MaxCutBM(graph_nx:nx.graph):
    
    bm_solution = MaxCutBM(graph_nx)
    bm_solution.solve(verbose=False)

    # interpret the results:
    groupA = []
    groupB = []
    for i,val in enumerate(bm_solution._results['cut']):
        if val== 1:
          groupB.append(i)
        else:
            groupA.append(i)
    value = bm_solution._results['value']
    return value, groupA, groupB
    

def solve_with_MaxCutSDP(graph_nx:nx.graph):
    
    sdp_solution = MaxCutSDP(graph_nx)
    sdp_solution.solve(verbose=False)

    # interpret the results:
    groupA = []
    groupB = []
    for i,val in enumerate(sdp_solution._results['cut']):
        if val== 1:
          groupB.append(i)
        else:
            groupA.append(i)
    value = sdp_solution._results['value']
    return value, groupA, groupB


# --------------- Demo ---------------
if __name__ == "__main__":
    
    # dataset=  [[0, 0.72, 0.57, 0, 0.66],
    # [0.72, 0, 0.35, 0.29, 0],
    # [0.57, 0.35, 0, 0.88, 0.93],
    # [0, 0.29, 0.88, 0, 0.41],
    # [0.66, 0, 0.93, 0.41, 0]]


    dataset =  \
    [[0, 68.4931506849315, 4.438526409232135, 0, 11.025358324145534, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 7.374631268436579, 0, 4.878048780487805, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 7.867820613690008, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11.904761904761903], [0, 0, 0, 0, 0, 0, 0, 0, 9.00900900900901, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 10.638297872340425, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 15.576323987538942, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 15.337423312883438, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 5.675368898978434, 5.675368898978434, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11.904761904761903, 11.904761904761903, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11.904761904761903, 11.904761904761903, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20.491803278688522, 23.474178403755868, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20.491803278688522, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10.152284263959391, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11.312217194570135, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16.835016835016834, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 58.13953488372093, 0, 0, 0, 0, 40.16064257028113, 0, 0, 18.90359168241966], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38.02281368821293, 0, 42.73504273504273, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 69.93006993006993, 0, 0, 0, 9.354536950420954, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 75.75757575757576, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 49.26108374384237, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 89.28571428571429, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 14.450867052023122, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
    # n = 32
    # dataset = np.block([
    #     [np.zeros((16,16), dtype=int), np.ones((16,16), dtype=int)],
    #     [np.ones((16,16), dtype=int),  np.zeros((16,16), dtype=int)]
    # ])

    dataset = np.array(dataset)

    n = len(dataset)
    print("Heuristic local search (NumPy):")
    val_h, A_h, B_h, s_h = maxcut_local_search_np(dataset, restarts=64, seed=0)
    print(f"  value={val_h:.3f}, A={A_h}, B={B_h}")

    # # if n <= 22:
    print("Exact brute force (NumPy):")
    val_e, A_e, B_e, s_e = maxcut_bruteforce_np(dataset)
    print(f"  value={val_e:.3f}, A={A_e}, B={B_e}")



    from maxcut._solvers._bm import MaxCutBM
    from maxcut._solvers._sdp import MaxCutSDP

    import networkx as nx
    dataset_nx = nx.from_numpy_array(dataset)

    print("Solved With MaxCutBM:")
    bm_results = solve_with_MaxCutBM(dataset_nx)
    print(f"  value={bm_results[0]:.3f}, A={bm_results[1]}, B={bm_results[2]}")


    print("Solved With MaxCutSDP:")
    sdp_results = solve_with_MaxCutSDP(dataset_nx)
    print(f"  value={sdp_results[0]:.3f}, A={sdp_results[1]}, B={sdp_results[2]}")

