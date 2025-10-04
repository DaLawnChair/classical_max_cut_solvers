# maxcut.py
from __future__ import annotations
import math
import random
from typing import Iterable, Tuple, List, Dict, Optional

try:
    import pulp  # for the exact MILP
    _HAVE_PULP = True
except Exception:
    _HAVE_PULP = False


# ---------- Utilities ----------
def _normalize_inputs(
    n: int,
    edges: Iterable[Tuple[int, int]],
    weights: Optional[Iterable[float]] = None,
) -> Dict[Tuple[int, int], float]:
    """
    Returns a dict of undirected edges -> weight with nodes in [0, n-1].
    """
    w = {}
    if weights is None:
        for (u, v) in edges:
            if u == v:
                continue
            if u > v:
                u, v = v, u
            w[(u, v)] = w.get((u, v), 0.0) + 1.0
    else:
        for (u, v), wt in zip(edges, weights):
            if u == v:
                continue
            if u > v:
                u, v = v, u
            w[(u, v)] = w.get((u, v), 0.0) + float(wt)
    return w


def cut_value(n: int, edge_w: Dict[Tuple[int, int], float], s: List[int]) -> float:
    """
    s[i] in {-1, +1}. Cut weight = sum_{(i,j)} w_ij * [s_i != s_j].
    Using (1 - s_i s_j)/2 indicator.
    """
    total = 0.0
    for (u, v), w in edge_w.items():
        total += w * (1 - s[u]*s[v]) * 0.5
    return total


# ---------- Heuristic: multi-restart + 1-flip local search ----------
def maxcut_local_search(
    n: int,
    edges: Iterable[Tuple[int, int]],
    weights: Optional[Iterable[float]] = None,
    restarts: int = 64,
    seed: Optional[int] = 0,
) -> Tuple[float, List[int], List[int]]:
    """
    Fast heuristic for Max-Cut.
    - n: number of nodes (0..n-1)
    - edges: iterable of (u, v)
    - weights: optional iterable of edge weights (matches edges)
    - restarts: number of random restarts (more -> better)
    Returns: (best_cut_value, part_A, part_B) where A={i | s[i]=+1}, B={i | s[i]=-1}.
    """
    if seed is not None:
        random.seed(seed)

    edge_w = _normalize_inputs(n, edges, weights)

    # Build adjacency with weights for quick gain updates
    N = [[] for _ in range(n)]
    W = [[] for _ in range(n)]
    for (u, v), w in edge_w.items():
        N[u].append(v); W[u].append(w)
        N[v].append(u); W[v].append(w)

    def local_search_once() -> Tuple[float, List[int]]:
        # s in {-1, +1}
        s = [1 if random.random() < 0.5 else -1 for _ in range(n)]
        # Precompute h_i = sum_j w_ij s_j
        h = [0.0]*n
        for i in range(n):
            acc = 0.0
            for nb, wt in zip(N[i], W[i]):
                acc += wt * s[nb]
            h[i] = acc

        # Flipping i changes cut by Δ_i = s_i * h_i
        improved = True
        while improved:
            improved = False
            # Try greedy best-improving flip each pass
            best_gain = 0.0
            best_i = -1
            for i in range(n):
                gain = s[i] * h[i]
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_i = i
            if best_i >= 0:
                i = best_i
                # flip s_i
                s[i] = -s[i]
                # update neighbors' h
                # When s_i flips, for each j: h_j changes by Δh_j = w_ij * (new s_i - old s_i) = w_ij * (-2 s_old_i)
                delta = -2.0 * (-s[i])  # careful: s[i] is new; old was -s[i] -> (-2 * old) = (-2 * (-s[i])) = 2*s[i]
                # Simpler: compute using old before flip:
                # Let old_si = -s[i] now; but we already flipped. We'll compute properly:
                # Easier approach: recompute h from scratch (O(m)) – fine for simplicity.
                # For performance, revert to incremental update if needed.
                # To keep code correct and simple, recompute h:
                for k in range(n):
                    h[k] = 0.0
                for u in range(n):
                    acc = 0.0
                    for nb, wt in zip(N[u], W[u]):
                        acc += wt * s[nb]
                    h[u] = acc
                improved = True

        return cut_value(n, edge_w, s), s

    best_val = -math.inf
    best_s = None
    for _ in range(max(1, restarts)):
        val, s = local_search_once()
        if val > best_val:
            best_val = val
            best_s = s

    A = [i for i in range(n) if best_s[i] == 1]
    B = [i for i in range(n) if best_s[i] == -1]
    return float(best_val), A, B


# ---------- Exact MILP via PuLP (CBC) ----------
def maxcut_exact_mip(
    n: int,
    edges: Iterable[Tuple[int, int]],
    weights: Optional[Iterable[float]] = None,
    time_limit: Optional[int] = None,
    msg: bool = False,
) -> Tuple[float, List[int], List[int]]:
    """
    Solve Max-Cut exactly as a MILP:
      max sum_{(i,j)} w_ij * y_ij
      s.t. y_ij indicates whether edge (i,j) is cut by partition x in {0,1}^n.
           y_ij >= x_i - x_j
           y_ij >= x_j - x_i
           y_ij <= x_i + x_j
           y_ij <= 2 - x_i - x_j
    Requires: PuLP (with CBC).
    """
    if not _HAVE_PULP:
        raise ImportError("pulp not installed. `pip install pulp` to use the exact solver.")

    edge_w = _normalize_inputs(n, edges, weights)
    prob = pulp.LpProblem("MaxCut", pulp.LpMaximize)

    x = [pulp.LpVariable(f"x_{i}", lowBound=0, upBound=1, cat="Binary") for i in range(n)]
    y = {e: pulp.LpVariable(f"y_{e[0]}_{e[1]}", lowBound=0, upBound=1, cat="Binary") for e in edge_w}

    # Objective
    prob += pulp.lpSum(edge_w[e] * y[e] for e in edge_w)

    # Linking constraints for XOR
    for (u, v) in edge_w:
        prob += y[(u, v)] >= x[u] - x[v]
        prob += y[(u, v)] >= x[v] - x[u]
        prob += y[(u, v)] <= x[u] + x[v]
        prob += y[(u, v)] <= 2 - x[u] - x[v]

    # Solve
    solver = pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit)
    prob.solve(solver)

    if pulp.LpStatus[prob.status] not in ("Optimal", "Not Solved", "Undefined", "Infeasible"):
        # CBC often returns "Optimal" or "Not Solved" if time-limited — still has a feasible soln in variables.
        pass

    # Extract solution
    xv = [int(round(var.value())) for var in x]
    A = [i for i in range(n) if xv[i] == 1]
    B = [i for i in range(n) if xv[i] == 0]

    # Compute value from assignment for robustness
    # (This also works if the MILP stopped early but left a feasible soln.)
    s = [1 if xv[i] == 1 else -1 for i in range(n)]
    val = cut_value(n, edge_w, s)
    return float(val), A, B





def convert_adj_to_edge_weights(matrix):
    n = len(matrix)
    edges = []
    weights = []
    for i in range(n):
        for j in range(i+1, n):
            if matrix[i][j] != 0:
                edges.append((i, j))
                weights.append(matrix[i][j])
    return edges, weights




# dataset=  [[0, 0.72, 0.57, 0, 0.66],
#         [0.72, 0, 0.35, 0.29, 0],
#         [0.57, 0.35, 0, 0.88, 0.93],
#         [0, 0.29, 0.88, 0, 0.41],
#         [0.66, 0, 0.93, 0.41, 0]]
 

# edges, weights = convert_adj_to_edge_weights(dataset) 
# print(convert_adj_to_edge_weights(dataset))



# ---------- Tiny demo ----------
if __name__ == "__main__":
    
    
    dataset=  [[0, 0.72, 0.57, 0, 0.66],
        [0.72, 0, 0.35, 0.29, 0],
        [0.57, 0.35, 0, 0.88, 0.93],
        [0, 0.29, 0.88, 0, 0.41],
        [0.66, 0, 0.93, 0.41, 0]]
    n = len(dataset)

    edges, weights = convert_adj_to_edge_weights(dataset)
    ## Example: 6-node graph, weighted
    # n = 6
    # edges = [(0,1),(0,2),(1,2),(1,3),(2,4),(3,4),(3,5),(4,5)]
    # weights = [1, 2, 2, 1, 3, 1, 2, 1]

    print("Heuristic:")
    val_h, A_h, B_h = maxcut_local_search(n, edges, weights, restarts=64, seed=0)
    print(f"  value={val_h:.3f}, A={A_h}, B={B_h}")

    if _HAVE_PULP:
        print("Exact MILP (CBC):")
        val_e, A_e, B_e = maxcut_exact_mip(n, edges, weights, time_limit=None, msg=False)
        print(f"  value={val_e:.3f}, A={A_e}, B={B_e}")
    else:
        print("Install PuLP for exact solving: `pip install pulp`")
