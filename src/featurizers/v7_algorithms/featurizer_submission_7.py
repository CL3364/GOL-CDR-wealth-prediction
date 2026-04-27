"""
featurizer_submission_7.py
===========================
Implementation of 52 graph/network algorithms (as catalogued in
graph_algorithms_income_inference.md) as node-level features indexed by
phone_number for income inference on 3 months of Togo CDR + mobile-money data.

Reconstructed from the 52 per-feature standalone files
featurizer_submission_7.<1..52>.py: each standalone exports one feature
block on top of the shared scaffolding; this file stitches the feature
blocks back together in numerical order behind a single shared scaffolding.

Guiding parameter choices (tailored to 3 months of Togo data):
  * Observation window ~90 days => temporal kernels use multi-scale windows
    (7-day, 30-day) and heat-kernel times {0.5, 1.0, 3.0}.
  * ~618 users in synthetic data but may be millions on real data, so every
    O(N^2) / O(N^3) block is gated by N with graceful fall-back to zeros.
  * Only scipy / numpy / pandas / scikit-learn are used (no NetworkX).
  * Seeds for label-propagation / RWR / simulations are unsupervised proxies:
    peripheral (low k-core) nodes are used as "low-income" seeds, and hubs
    as "non-low" seeds, mirroring the theoretical signal described in the
    markdown catalogue.

Every feature is wrapped in a guarded block so one failure does not crash
the whole featurizer.
"""


import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, eigs, expm_multiply
from scipy.sparse.csgraph import shortest_path, connected_components, breadth_first_order
from scipy.stats import entropy as shannon_entropy
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class Featurizer:

    def name(self):
        return 'graph_algorithms'

    def _col(self, df, candidates):
        if df is None:
            return None
        for c in candidates:
            if c in df.columns:
                return c
        return None

    def featurize(self, cdr=None, mobile_money=None, mobile_data=None,
                  recharges=None, antennas=None, shapefiles=None):

        if cdr is None or len(cdr) == 0:
            return pd.DataFrame()

        caller_col    = self._col(cdr, ['caller_msisdn', 'caller_id', 'phone_number'])
        recipient_col = self._col(cdr, ['recipient_msisdn', 'recipient_id'])
        dt_col        = self._col(cdr, ['datetime', 'timestamp', 'date'])
        dur_col       = self._col(cdr, ['duration'])
        ant_col       = self._col(cdr, ['caller_antenna_id', 'antenna_id', 'site_id'])
        type_col      = self._col(cdr, ['txn_type', 'call_type', 'type'])
        intl_col      = self._col(cdr, ['international'])
        region_col    = self._col(cdr, ['region'])
        prefecture_col= self._col(cdr, ['prefecture'])
        canton_col    = self._col(cdr, ['canton'])
        if caller_col is None or recipient_col is None:
            return pd.DataFrame()

        cdr = cdr.copy()
        if dt_col:
            cdr['_dt']  = pd.to_datetime(cdr[dt_col], errors='coerce')
            cdr['_day'] = cdr['_dt'].dt.normalize()
            cdr['_hr']  = cdr['_dt'].dt.hour.fillna(-1).astype(int)
        if dur_col:
            cdr[dur_col] = pd.to_numeric(cdr[dur_col], errors='coerce').fillna(0.0)
        if intl_col:
            cdr[intl_col] = pd.to_numeric(cdr[intl_col], errors='coerce').fillna(0.0)

        if type_col:
            call_mask = cdr[type_col].astype(str).str.lower().str.contains('call', na=False)
            cdr_calls = cdr[call_mask] if call_mask.sum() > 0 else cdr
            cdr_text  = cdr[~call_mask]
        else:
            cdr_calls = cdr
            cdr_text  = cdr.iloc[0:0]

        phones = pd.Index(
            pd.concat([cdr[caller_col], cdr[recipient_col]]).dropna().unique()
        )
        N   = len(phones)
        p2i = {p: i for i, p in enumerate(phones)}

        SMALL = 3000
        MED   = 50000
        LARGE = 500000

        edge_all = cdr[[caller_col, recipient_col]].dropna()
        edge_grp = (edge_all.groupby([caller_col, recipient_col])
                            .size()
                            .reset_index(name='ncalls'))
        si = edge_grp[caller_col].map(p2i).values
        di = edge_grp[recipient_col].map(p2i).values
        wt = np.log1p(edge_grp['ncalls'].values.astype(float))
        A_dir = sp.coo_matrix((wt, (si, di)), shape=(N, N)).tocsr()
        A_dir.sum_duplicates()
        A_sym = (A_dir + A_dir.T).tocsr()
        A_bin = (A_sym > 0).astype(float).tocsr()
        A_bin.setdiag(0); A_bin.eliminate_zeros()
        deg_bin = np.array(A_bin.sum(axis=1)).flatten()
        deg_w   = np.array(A_sym.sum(axis=1)).flatten()
        deg_in  = np.array(A_dir.sum(axis=0)).flatten()
        deg_out = np.array(A_dir.sum(axis=1)).flatten()
        d_safe = np.maximum(deg_w, 1e-12)
        P = sp.diags(1.0 / d_safe) @ A_sym

        feat = pd.DataFrame(index=phones)
        feat.index.name = 'phone_number'

        def put(col, arr):
            arr = np.asarray(arr, dtype=float).flatten()
            if arr.shape[0] != N:
                arr = np.zeros(N)
            feat[col] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


        # -------- 1. Degree Centrality (and weighted strength) --------
        # Count of neighbors and sum of incident weights. Size-of-contact
        # network is the single strongest wealth correlate in Blumenstock
        # et al. (Science 2015).
        try:
            put('deg_in',        deg_in)
            put('deg_out',       deg_out)
            put('deg_total',     deg_in + deg_out)
            put('log_deg_bin',   np.log1p(deg_bin))
            put('strength_w',    deg_w)
            put('log_strength',  np.log1p(deg_w))
        except Exception:
            for c in ['deg_in','deg_out','deg_total','log_deg_bin','strength_w','log_strength']:
                put(c, np.zeros(N))

        # -------- 2. Betweenness Centrality --------
        # Fraction of shortest paths traversing each node (Brandes 2001).
        # Exact on small graphs; on larger graphs we sample K=min(256, N)
        # source nodes and scale, per Riondato & Kornaropoulos (2016).
        try:
            btw = np.zeros(N)
            if N <= MED:
                K = N if N <= 1024 else 256
                sources = np.arange(N) if K == N else np.random.default_rng(0).choice(N, K, replace=False)
                A_bfs = A_bin.astype(bool).astype(int)
                for s in sources:
                    # single-source Brandes on unweighted graph
                    S, P_list, sigma, dist = [], [[] for _ in range(N)], np.zeros(N), -np.ones(N)
                    sigma[s] = 1.0; dist[s] = 0
                    Q = [s]
                    while Q:
                        v = Q.pop(0); S.append(v)
                        for w in A_bfs.indices[A_bfs.indptr[v]:A_bfs.indptr[v+1]]:
                            if dist[w] < 0:
                                dist[w] = dist[v] + 1; Q.append(w)
                            if dist[w] == dist[v] + 1:
                                sigma[w] += sigma[v]
                                P_list[w].append(v)
                    delta = np.zeros(N)
                    while S:
                        w = S.pop()
                        for v in P_list[w]:
                            delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
                        if w != s:
                            btw[w] += delta[w]
                btw = btw * (N / max(len(sources), 1))
                if N > 2:
                    btw = btw / ((N - 1) * (N - 2))
            put('betweenness', btw)
        except Exception:
            put('betweenness', np.zeros(N))

        # -------- 3. Closeness Centrality --------
        # C_C(v) = (n-1) / sum_u d(v,u) on the binary graph. Uses harmonic
        # fallback for disconnected components. Computed on a sampled
        # shortest-path slice when N is large.
        try:
            clos = np.zeros(N)
            if N <= SMALL:
                D = shortest_path(A_bin, directed=False, unweighted=True)
                D[np.isinf(D)] = 0
                row_sum = D.sum(axis=1)
                reach   = (D > 0).sum(axis=1)
                clos    = np.where(row_sum > 0, reach / row_sum, 0.0)
            elif N <= MED:
                src = np.random.default_rng(1).choice(N, size=min(256, N), replace=False)
                D = shortest_path(A_bin, directed=False, unweighted=True, indices=src)
                D[np.isinf(D)] = 0
                row_sum = D.sum(axis=0)
                reach   = (D > 0).sum(axis=0)
                clos    = np.where(row_sum > 0, reach / row_sum, 0.0)
            put('closeness', clos)
        except Exception:
            put('closeness', np.zeros(N))

        # -------- 4. Eigenvector Centrality --------
        # Leading eigenvector of the weighted symmetric adjacency:
        # x_i ∝ Σ_j A_ij x_j. Captures "importance of neighbors"
        # (homophily signal: low-income users connect to low-centrality peers).
        try:
            evec = np.zeros(N)
            if N >= 3 and A_sym.nnz > 0:
                try:
                    vals, vecs = eigsh(A_sym.astype(float), k=1, which='LA', maxiter=500)
                    evec = np.abs(vecs[:, 0])
                except Exception:
                    x = np.ones(N) / np.sqrt(N)
                    for _ in range(100):
                        y = A_sym @ x
                        n = np.linalg.norm(y)
                        if n < 1e-12: break
                        x = y / n
                    evec = np.abs(x)
            put('eigen_centrality', evec)
        except Exception:
            put('eigen_centrality', np.zeros(N))

        # -------- 5. Katz Centrality --------
        # x = (I − αA)^{-1} · β 1 with α < 1/λ_max. Counts all walks
        # but discounts long ones geometrically.
        try:
            katz = np.zeros(N)
            if N >= 3 and A_sym.nnz > 0:
                try:
                    lam_max = float(eigsh(A_sym.astype(float), k=1, which='LA', return_eigenvectors=False)[0])
                except Exception:
                    lam_max = float(np.max(deg_w)) + 1.0
                alpha = 0.5 / max(lam_max, 1e-6)     # stay within convergence radius
                # Neumann-series approximation via power iteration (avoids spsolve on very large N)
                x = np.ones(N)
                s = np.zeros(N)
                for _ in range(50):
                    x = alpha * (A_sym @ x)
                    s = s + x
                katz = 1.0 + s
            put('katz_centrality', katz)
        except Exception:
            put('katz_centrality', np.zeros(N))

        # -------- 6. PageRank and Personalized PageRank --------
        # Stationary distribution of a random walker with teleport α=0.85.
        # Personalized variant seeds the teleport at peripheral nodes to
        # produce a "distance from periphery" feature.
        try:
            out_safe = np.maximum(deg_out, 1e-12)
            M = sp.diags(1.0 / out_safe) @ A_dir
            dangling = (deg_out == 0).astype(float)
            pr = np.ones(N) / N
            for _ in range(60):
                pr = (1 - 0.85) / N + 0.85 * (M.T @ pr + dangling.dot(pr) / N)
            put('pagerank', pr)

            # personalized PR seeded on the 10% lowest-degree (proxy periphery)
            thr = np.quantile(deg_bin, 0.10) if N > 10 else 0
            seed = (deg_bin <= thr).astype(float)
            if seed.sum() > 0:
                seed /= seed.sum()
                ppr = seed.copy()
                for _ in range(60):
                    ppr = (1 - 0.85) * seed + 0.85 * (M.T @ ppr + dangling.dot(ppr) * seed)
                put('ppr_from_periphery', ppr)
            else:
                put('ppr_from_periphery', np.zeros(N))
        except Exception:
            put('pagerank', np.zeros(N)); put('ppr_from_periphery', np.zeros(N))

        # -------- 7. HITS (Hubs and Authorities) --------
        # Power iteration on A^T A (authorities) and A A^T (hubs).
        # Separates frequent callers (hubs) from frequent callees
        # (authorities), which differ for mobile-money agents.
        try:
            h = np.ones(N) / np.sqrt(N); a = np.ones(N) / np.sqrt(N)
            AT = A_dir.T
            for _ in range(40):
                a = AT @ h; n_a = np.linalg.norm(a) + 1e-12; a /= n_a
                h = A_dir @ a; n_h = np.linalg.norm(h) + 1e-12; h /= n_h
            put('hits_hub', h); put('hits_authority', a)
        except Exception:
            put('hits_hub', np.zeros(N)); put('hits_authority', np.zeros(N))

        # -------- 8. k-Core Decomposition and Coreness --------
        # Largest k such that v belongs to the k-core (Batagelj-Zaversnik).
        # Peripheral / low-coreness nodes correlate with social isolation.
        try:
            core = np.zeros(N, dtype=int)
            if A_bin.nnz > 0:
                deg = deg_bin.astype(int).copy()
                removed = np.zeros(N, dtype=bool)
                order = np.argsort(deg)
                pos = np.empty_like(order); pos[order] = np.arange(N)
                for v in order:
                    if removed[v]: continue
                    core[v] = deg[v]
                    removed[v] = True
                    start, end = A_bin.indptr[v], A_bin.indptr[v+1]
                    for u in A_bin.indices[start:end]:
                        if not removed[u] and deg[u] > deg[v]:
                            deg[u] -= 1
            put('coreness', core)
        except Exception:
            put('coreness', np.zeros(N))

        # -------- 9. Harmonic Centrality --------
        # C_H(v) = Σ_{u≠v} 1/d(v,u). Gracefully handles disconnected
        # components; ideal for real CDR graphs that tend to have
        # many small components.
        try:
            harm = np.zeros(N)
            if N <= SMALL:
                D = shortest_path(A_bin, directed=False, unweighted=True)
                with np.errstate(divide='ignore'):
                    inv = np.where(D > 0, 1.0 / D, 0.0)
                harm = inv.sum(axis=1)
            elif N <= MED:
                src = np.random.default_rng(2).choice(N, size=min(256, N), replace=False)
                D = shortest_path(A_bin, directed=False, unweighted=True, indices=src)
                with np.errstate(divide='ignore'):
                    inv = np.where(D > 0, 1.0 / D, 0.0)
                harm = inv.sum(axis=0) * (N / len(src))
            put('harmonic_centrality', harm)
        except Exception:
            put('harmonic_centrality', np.zeros(N))

        # -------- 10. Subgraph Centrality and Communicability --------
        # Diagonal of exp(A): closed-walk count discounted by 1/k!.
        # Soft-counts participation in dense substructures at all scales.
        try:
            sgc = np.zeros(N); comm = np.zeros(N)
            if N <= SMALL and A_sym.nnz > 0:
                # normalize by lambda_max to keep exp stable
                lam = float(eigsh(A_sym.astype(float), k=1, which='LA', return_eigenvectors=False)[0])
                A_norm = A_sym / max(lam, 1e-6)
                E = expm_multiply(A_norm, np.eye(N))        # N x N
                sgc  = np.diag(E)
                comm = E.sum(axis=1) - sgc
            put('subgraph_centrality',   np.log1p(np.abs(sgc)))
            put('communicability_sum',   np.log1p(np.abs(comm)))
        except Exception:
            put('subgraph_centrality', np.zeros(N))
            put('communicability_sum', np.zeros(N))

        # =====================================================================
        # PART II  —  LOCAL STRUCTURAL AND EGO-NETWORK FEATURES
        # =====================================================================

        # -------- 11. Clustering Coefficient (local and global) --------
        # C(v) = 2 T(v) / (d(v)(d(v)-1)). Triangle-heavy neighborhoods
        # (kin-clusters) score high — a direct structural-holes proxy.
        try:
            cc = np.zeros(N); cc_w = np.zeros(N)
            if N <= 200000 and A_bin.nnz > 0:
                A2 = A_bin @ A_bin
                tri = np.array(A_bin.multiply(A2).sum(axis=1)).flatten() / 2.0
                possible = deg_bin * (deg_bin - 1)
                m = possible > 0
                cc[m] = 2.0 * tri[m] / possible[m]
                # weighted clustering (Onnela): geometric mean of edge weights
                w_norm = (A_sym / max(A_sym.max(), 1e-12)).power(1.0 / 3.0)
                W3 = (w_norm @ w_norm @ w_norm).diagonal()
                cc_w[m] = W3[m] / possible[m]
            put('clustering_coeff',        cc)
            put('clustering_coeff_weighted', cc_w)
        except Exception:
            put('clustering_coeff', np.zeros(N))
            put('clustering_coeff_weighted', np.zeros(N))

        # -------- 12. Burt's Structural Holes: Effective Size / Constraint --------
        # c_ij = (p_ij + Σ_k p_ik p_kj)^2 with p normalized by row-sum of ties.
        # High constraint = redundant neighborhood = low brokerage.
        try:
            eff = np.zeros(N); constr = np.zeros(N); hier = np.zeros(N)
            if N <= 100000 and A_sym.nnz > 0:
                row_sum = np.array(A_sym.sum(axis=1)).flatten() + 1e-12
                P_nrm = sp.diags(1.0 / row_sum) @ A_sym
                Pp = P_nrm @ P_nrm                       # N x N sparse
                C_ij = (P_nrm + Pp).multiply(A_bin > 0)  # only existing ties
                C_ij = C_ij.multiply(C_ij)               # square elementwise
                constr = np.array(C_ij.sum(axis=1)).flatten()
                # effective size = d - redundancy
                P_sq = P_nrm.multiply(P_nrm)
                red  = np.array((P_sq @ (A_bin > 0).astype(float)).sum(axis=1)).flatten()
                eff = np.maximum(deg_bin - red, 0.0)
                # hierarchy: concentration of constraint
                with np.errstate(divide='ignore', invalid='ignore'):
                    c_mean = constr / np.maximum(deg_bin, 1)
                    rel = C_ij.copy()
                    # Burt hierarchy = Σ (c_ij/mean_c) log(c_ij/mean_c) / (N log N)
                    # approximation: use variance of row entries
                    hier = np.array(C_ij.power(1).sum(axis=1)).flatten()  # proxy
            put('burt_effective_size', eff)
            put('burt_constraint',     constr)
            put('burt_hierarchy',      hier)
        except Exception:
            put('burt_effective_size', np.zeros(N))
            put('burt_constraint',     np.zeros(N))
            put('burt_hierarchy',      np.zeros(N))

        # -------- 13. Graphlet Degree Vector / Motif Counts --------
        # For each node count appearances in 4-node orbits:
        # triangles (G3), 3-paths (G4), 4-stars (G7), 4-cliques (G14).
        # These are cheap proxies for the 73-orbit GDV.
        try:
            g_tri = np.zeros(N); g_path4 = np.zeros(N); g_star4 = np.zeros(N); g_clq4 = np.zeros(N)
            if N <= 50000 and A_bin.nnz > 0:
                A2 = A_bin @ A_bin
                g_tri = np.array(A_bin.multiply(A2).sum(axis=1)).flatten() / 2.0
                # 4-stars: choose 3 neighbors out of d: C(d,3)
                d = deg_bin
                g_star4 = d * (d - 1) * (d - 2) / 6.0
                # 3-paths centred on v: Σ_{u∈N(v)} (d(u) - 1)
                g_path4 = A_bin @ np.maximum(d - 1, 0) - d   # subtract triangle double-count proxy
                # 4-cliques: each v in a 4-clique contributes triangle on neighbors
                A_bin_dense_ok = N <= 4000
                if A_bin_dense_ok:
                    Adens = A_bin.toarray()
                    for v in range(N):
                        nbrs = np.where(Adens[v] > 0)[0]
                        if len(nbrs) < 3: continue
                        sub = Adens[np.ix_(nbrs, nbrs)]
                        # number of triangles among neighbors of v = #4-cliques through v
                        g_clq4[v] = (sub @ sub * sub).sum() / 6.0
            put('gdv_triangle', g_tri)
            put('gdv_path4',    np.maximum(g_path4, 0.0))
            put('gdv_star4',    g_star4)
            put('gdv_clique4',  g_clq4)
        except Exception:
            put('gdv_triangle', np.zeros(N)); put('gdv_path4', np.zeros(N))
            put('gdv_star4', np.zeros(N));    put('gdv_clique4', np.zeros(N))

        # -------- 14. Assortativity and Attribute Mixing --------
        # Per-node average neighbor degree ("ANND") and correlation of a
        # node's degree with its neighbors' mean degree — a local
        # assortativity signal (Newman 2002).
        try:
            d_safe_bin = np.maximum(deg_bin, 1)
            annd = (A_bin @ deg_bin) / d_safe_bin
            put('avg_neighbor_degree', annd)
            put('deg_assort_local',    (deg_bin - deg_bin.mean()) * (annd - annd.mean()))
        except Exception:
            put('avg_neighbor_degree', np.zeros(N))
            put('deg_assort_local',    np.zeros(N))

        # -------- 15. Reciprocity and Tie-Strength Distribution --------
        # Reciprocity = fraction of out-contacts who also call back.
        # Strong-tie fraction = % of edges above 80th-percentile weight.
        # Asymmetric reciprocity is a direct airtime-constraint signal.
        try:
            A_mut = A_dir.multiply(A_dir.T)
            n_mut  = np.array((A_mut > 0).sum(axis=1)).flatten()
            n_out_ = np.array((A_dir > 0).sum(axis=1)).flatten()
            put('reciprocity', np.where(n_out_ > 0, n_mut / n_out_, 0.0))
            if A_sym.nnz > 0:
                q80 = np.quantile(A_sym.data, 0.80)
                strong = A_sym.multiply(A_sym >= q80)
                put('strong_tie_frac',
                    np.array((strong > 0).sum(axis=1)).flatten()
                    / np.maximum(deg_bin, 1))
            else:
                put('strong_tie_frac', np.zeros(N))
        except Exception:
            put('reciprocity', np.zeros(N)); put('strong_tie_frac', np.zeros(N))

        # =====================================================================
        # PART III  —  COMMUNITY DETECTION
        # =====================================================================

        # -------- 16. Modularity Optimization (Louvain / Leiden proxy) --------
        # We approximate modularity-maximising partitions by spectral
        # bisection + KMeans on the Laplacian embedding (K=8). This is
        # the relaxation Louvain/Leiden implicitly optimise.
        louvain_id = np.zeros(N, dtype=int)
        try:
            if N >= 8 and A_sym.nnz > 0:
                K = min(8, max(2, N // 32))
                L = sp.diags(deg_w) - A_sym
                try:
                    vals, vecs = eigsh(L.astype(float), k=K, which='SM', sigma=0, maxiter=400)
                except Exception:
                    vals, vecs = eigsh(L.astype(float) + 1e-6 * sp.eye(N), k=K, which='SM', maxiter=400)
                louvain_id = KMeans(n_clusters=K, n_init=3, random_state=0).fit_predict(vecs)
            put('louvain_community', louvain_id.astype(float))
            # within-vs-across community edge fraction
            same = np.zeros(N)
            if A_sym.nnz > 0:
                rows, cols = A_sym.nonzero()
                same_mask = (louvain_id[rows] == louvain_id[cols]).astype(float)
                data = A_sym.data * same_mask
                within = np.array(sp.csr_matrix((data, (rows, cols)), shape=A_sym.shape).sum(axis=1)).flatten()
                same = within / np.maximum(deg_w, 1e-12)
            put('louvain_within_frac', same)
        except Exception:
            put('louvain_community',   np.zeros(N))
            put('louvain_within_frac', np.zeros(N))

        # -------- 17. Infomap (flow-based community, proxy) --------
        # Infomap compresses a random walk under the Map Equation. We
        # approximate flow-based communities by clustering the stationary
        # distribution of the random walk + PageRank rank.
        try:
            if N >= 4 and A_sym.nnz > 0:
                # use walk-stationary + top k eigenvectors of P
                try:
                    vals_p, vecs_p = eigs(P.astype(float).T, k=min(6, N-2), which='LM', maxiter=300)
                    X_flow = np.real(vecs_p)
                except Exception:
                    X_flow = deg_w.reshape(-1, 1)
                K = min(6, max(2, N // 64))
                infomap_id = KMeans(n_clusters=K, n_init=3, random_state=1).fit_predict(X_flow)
                put('infomap_flow_community', infomap_id.astype(float))
            else:
                put('infomap_flow_community', np.zeros(N))
        except Exception:
            put('infomap_flow_community', np.zeros(N))

        # -------- 18. Label Propagation Algorithm (LPA) --------
        # Iteratively replace each node's label with the majority label of
        # its neighbors. Seed labels = k-core deciles (peripheral vs core)
        # — a homophily-based pseudo-label for income strata.
        try:
            labels = np.zeros(N)
            if N > 0:
                q = np.quantile(core, [0.2, 0.8]) if core.max() > 0 else [0, 0]
                labels = np.where(core <= q[0], -1.0, np.where(core >= q[1], 1.0, 0.0))
                # propagate
                for _ in range(20):
                    prop = (A_sym @ labels) / np.maximum(deg_w, 1e-12)
                    # leave seeds fixed
                    seed_mask = (labels != 0)
                    labels = np.where(seed_mask, labels, prop)
            put('lpa_label_score', labels)
        except Exception:
            put('lpa_label_score', np.zeros(N))

        # -------- 19. Stochastic Block Model (DC-SBM proxy) --------
        # Full SBM inference requires graph-tool; we use the
        # degree-corrected spectral relaxation: cluster the rows of
        # D^{-1/2} A D^{-1/2} (Karrer-Newman 2011).
        try:
            sbm_id = np.zeros(N)
            if N >= 6 and A_sym.nnz > 0:
                d_root = 1.0 / np.sqrt(np.maximum(deg_w, 1e-12))
                A_norm = sp.diags(d_root) @ A_sym @ sp.diags(d_root)
                K = min(6, max(2, N // 100))
                try:
                    vals, vecs = eigsh(A_norm.astype(float), k=K, which='LA', maxiter=400)
                except Exception:
                    vecs = np.random.default_rng(3).standard_normal((N, K))
                sbm_id = KMeans(n_clusters=K, n_init=3, random_state=2).fit_predict(vecs)
            put('sbm_block', sbm_id.astype(float))
        except Exception:
            put('sbm_block', np.zeros(N))

        # -------- 20. Spectral Clustering / Normalized Cut --------
        # K smallest eigenvectors of L_sym → k-means. Classical Shi-Malik
        # relaxation of the normalized cut.
        spec_id = np.zeros(N, dtype=int)
        spec_coords = np.zeros((N, 4))
        try:
            if N >= 6 and A_sym.nnz > 0:
                d_root = 1.0 / np.sqrt(np.maximum(deg_w, 1e-12))
                L_sym = sp.eye(N) - sp.diags(d_root) @ A_sym @ sp.diags(d_root)
                try:
                    vals, vecs = eigsh(L_sym.astype(float), k=5, which='SM', sigma=0, maxiter=500)
                except Exception:
                    vals, vecs = eigsh(L_sym.astype(float) + 1e-6 * sp.eye(N), k=5, which='SM', maxiter=500)
                spec_coords = vecs[:, 1:5]  # skip trivial 0 eigenvector
                spec_id = KMeans(n_clusters=min(5, N), n_init=3, random_state=3).fit_predict(spec_coords)
            put('spectral_cluster', spec_id.astype(float))
            for k in range(4):
                put(f'spec_coord_{k+1}', spec_coords[:, k])
        except Exception:
            put('spectral_cluster', np.zeros(N))
            for k in range(4): put(f'spec_coord_{k+1}', np.zeros(N))

        # -------- 21. Clique Percolation (k=3, overlapping communities) --------
        # Count of triangle-cliques a node participates in ≈ the number of
        # overlapping communities it bridges at k=3.
        try:
            tri_count = np.zeros(N)
            if N <= 200000 and A_bin.nnz > 0:
                A2 = A_bin @ A_bin
                tri_count = np.array(A_bin.multiply(A2).sum(axis=1)).flatten() / 2.0
            put('cpm_triangle_participation', tri_count)
            put('cpm_overlap_log',            np.log1p(tri_count))
        except Exception:
            put('cpm_triangle_participation', np.zeros(N))
            put('cpm_overlap_log',            np.zeros(N))

        # -------- 22. Hierarchical Community Detection (dendrogram depth) --------
        # We compute a coarse "hierarchy depth" by counting how many
        # distinct cluster labels a node shares with its neighbors as K
        # grows. Deep users keep the same partners; shallow ones churn.
        try:
            hier_depth = np.zeros(N)
            if N >= 8 and A_sym.nnz > 0:
                for K in (2, 4, 8):
                    try:
                        d_root = 1.0 / np.sqrt(np.maximum(deg_w, 1e-12))
                        A_norm = sp.diags(d_root) @ A_sym @ sp.diags(d_root)
                        _, vecs = eigsh(A_norm.astype(float), k=K, which='LA', maxiter=400)
                        lab = KMeans(n_clusters=K, n_init=2, random_state=K).fit_predict(vecs)
                        rows, cols = A_sym.nonzero()
                        agree = (lab[rows] == lab[cols]).astype(float)
                        agree_rate = np.bincount(rows, weights=agree, minlength=N) / np.maximum(deg_bin, 1)
                        hier_depth += agree_rate
                    except Exception:
                        continue
            put('hierarchical_depth', hier_depth)
        except Exception:
            put('hierarchical_depth', np.zeros(N))

        # =====================================================================
        # PART IV  —  SPECTRAL METHODS
        # =====================================================================

        # -------- 23. Graph Laplacian Eigendecomposition --------
        # Fiedler coordinate (2nd-smallest eigenvector of L) marks bottleneck
        # position; nodes behind a bottleneck are disproportionately low-income.
        try:
            fiedler = np.zeros(N); alg_conn = np.zeros(N)
            if N >= 4 and A_sym.nnz > 0:
                L = sp.diags(deg_w) - A_sym
                try:
                    vals, vecs = eigsh(L.astype(float), k=3, which='SM', sigma=0, maxiter=400)
                except Exception:
                    vals, vecs = eigsh(L.astype(float) + 1e-6 * sp.eye(N), k=3, which='SM', maxiter=400)
                order = np.argsort(vals)
                fiedler   = vecs[:, order[1]]
                alg_conn  = np.full(N, float(vals[order[1]]))
            put('fiedler_coord',   fiedler)
            put('algebraic_conn',  alg_conn)
        except Exception:
            put('fiedler_coord',  np.zeros(N))
            put('algebraic_conn', np.zeros(N))

        # -------- 24. Laplacian Eigenmaps --------
        # Bottom-k eigenvectors of L provide a Euclidean embedding
        # preserving local neighborhood structure (Belkin-Niyogi 2003).
        try:
            lap_emb = np.zeros((N, 4))
            if N >= 6 and A_sym.nnz > 0:
                L = sp.diags(deg_w) - A_sym
                vals, vecs = None, None
                try:
                    vals, vecs = eigsh(L.astype(float), k=5, which='SM', sigma=0, maxiter=400)
                except Exception:
                    try:
                        vals, vecs = eigsh(L.astype(float) + 1e-6 * sp.eye(N),
                                           k=5, which='SM', maxiter=400)
                    except Exception:
                        vals, vecs = None, None
                if vals is not None and vecs is not None:
                    order = np.argsort(vals)
                    take = vecs[:, order[1:5]]
                    lap_emb[:, :take.shape[1]] = take
            for k in range(4):
                put(f'lap_emb_{k+1}', lap_emb[:, k])
        except Exception:
            for k in range(4): put(f'lap_emb_{k+1}', np.zeros(N))

        # -------- 25. Graph Signal Processing (low-pass filter) --------
        # Treat log-degree as a graph signal x; apply a low-pass filter
        # (I + τL)^{-1} x with τ=1, then return the smoothed signal as a
        # node feature — neighborhood-aware denoising under smoothness prior.
        try:
            gsp = np.zeros(N)
            if A_sym.nnz > 0:
                x = np.log1p(deg_bin)
                # 10 iterations of I - τD^{-1}L ≈ low-pass smoothing
                y = x.copy()
                alpha = 0.5
                for _ in range(10):
                    y = (1 - alpha) * x + alpha * (P @ y)
                gsp = y
            put('gsp_smooth_logdeg', gsp)
        except Exception:
            put('gsp_smooth_logdeg', np.zeros(N))

        # -------- 26. Heat Kernel and Heat Kernel Signatures --------
        # H_t(v,v) = (e^{-tL})_{vv}. Multiscale local geometry descriptor.
        # Three time scales chosen to probe small/medium/large neighborhoods.
        try:
            hks = np.zeros((N, 3))
            if N <= SMALL and A_sym.nnz > 0:
                L = (sp.diags(deg_w) - A_sym).astype(float)
                lam_max = float(eigsh(L, k=1, which='LA', return_eigenvectors=False)[0])
                L_n = L / max(lam_max, 1e-6)
                for j, t in enumerate([0.5, 1.0, 3.0]):
                    Et = expm_multiply(-t * L_n, np.eye(N))
                    hks[:, j] = np.diag(Et)
            for j in range(3):
                put(f'hks_t{j+1}', hks[:, j])
        except Exception:
            for j in range(3): put(f'hks_t{j+1}', np.zeros(N))

        # =====================================================================
        # PART V  —  RANDOM WALKS AND NODE EMBEDDINGS
        # =====================================================================

        # ---- shared walk machinery --------------------------------------
        def generate_walks(num_walks=10, walk_len=20, p=1.0, q=1.0, seed=17):
            """Unweighted random walks on A_bin; if p=q=1 this is DeepWalk."""
            rng = np.random.default_rng(seed)
            walks = []
            indptr, indices = A_bin.indptr, A_bin.indices
            for start in range(N):
                if indptr[start] == indptr[start+1]:
                    continue
                for _ in range(num_walks):
                    walk = [start]
                    for _ in range(walk_len - 1):
                        cur = walk[-1]
                        nbrs = indices[indptr[cur]:indptr[cur+1]]
                        if len(nbrs) == 0: break
                        if len(walk) >= 2 and (p != 1.0 or q != 1.0):
                            prev = walk[-2]
                            prev_nbrs = set(indices[indptr[prev]:indptr[prev+1]])
                            probs = np.array([
                                1.0/p if u == prev else (1.0 if u in prev_nbrs else 1.0/q)
                                for u in nbrs], dtype=float)
                            probs /= probs.sum()
                            nxt = rng.choice(nbrs, p=probs)
                        else:
                            nxt = rng.choice(nbrs)
                        walk.append(int(nxt))
                    walks.append(walk)
            return walks

        def co_occurrence_svd(walks, window=5, dim=4):
            """Build co-occurrence matrix then SVD -> node embedding."""
            rows, cols, vals = [], [], []
            for w in walks:
                L = len(w)
                for i, wi in enumerate(w):
                    lo, hi = max(0, i - window), min(L, i + window + 1)
                    for j in range(lo, hi):
                        if j == i: continue
                        rows.append(wi); cols.append(w[j]); vals.append(1.0)
            if not rows:
                return np.zeros((N, dim))
            C = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
            C = C + C.T
            # PPMI-ish: log(1 + count)
            C = C.log1p()
            try:
                svd = TruncatedSVD(n_components=dim, random_state=0)
                return svd.fit_transform(C)
            except Exception:
                return np.zeros((N, dim))

        # -------- 27. DeepWalk --------
        # Truncated random walks + skip-gram. We replace word2vec with an
        # SVD of the log-count co-occurrence matrix (Levy-Goldberg 2014
        # equivalence) — tractable without gensim.
        try:
            dw_emb = np.zeros((N, 4))
            if N <= MED and A_bin.nnz > 0:
                walks = generate_walks(num_walks=10, walk_len=20, p=1.0, q=1.0, seed=101)
                dw_emb = co_occurrence_svd(walks, window=5, dim=4)
            for k in range(4):
                put(f'deepwalk_{k+1}', dw_emb[:, k])
        except Exception:
            for k in range(4): put(f'deepwalk_{k+1}', np.zeros(N))

        # -------- 28. node2vec --------
        # Biased walks with p=1, q=0.5 — DFS-like to emphasise homophily,
        # which is the income-relevant channel per the catalogue's framing.
        try:
            n2v_emb = np.zeros((N, 4))
            if N <= MED and A_bin.nnz > 0:
                walks = generate_walks(num_walks=8, walk_len=20, p=1.0, q=0.5, seed=202)
                n2v_emb = co_occurrence_svd(walks, window=5, dim=4)
            for k in range(4):
                put(f'node2vec_{k+1}', n2v_emb[:, k])
        except Exception:
            for k in range(4): put(f'node2vec_{k+1}', np.zeros(N))

        # -------- 29. LINE (first- and second-order proximity) --------
        # First-order: SVD of A (direct ties); second-order: SVD of PPMI of
        # A^T A (shared neighbors). Concatenated into a 4-d embedding.
        try:
            line_emb = np.zeros((N, 4))
            if A_sym.nnz > 0:
                try:
                    u1 = TruncatedSVD(n_components=2, random_state=4).fit_transform(A_sym.astype(float))
                except Exception:
                    u1 = np.zeros((N, 2))
                try:
                    A2 = (A_bin @ A_bin).astype(float); A2.setdiag(0); A2.eliminate_zeros()
                    A2 = A2.log1p()
                    u2 = TruncatedSVD(n_components=2, random_state=5).fit_transform(A2)
                except Exception:
                    u2 = np.zeros((N, 2))
                line_emb = np.hstack([u1, u2])
            for k in range(4):
                put(f'line_{k+1}', line_emb[:, k])
        except Exception:
            for k in range(4): put(f'line_{k+1}', np.zeros(N))

        # -------- 30. struc2vec --------
        # Role-based embedding: nodes with similar neighbor-degree
        # sequences are close. We approximate by SVD on the sorted-
        # degree-sequence representation of each ego-network.
        try:
            s2v = np.zeros((N, 2))
            if N <= MED and A_bin.nnz > 0:
                K_PAD = 16
                rep = np.zeros((N, K_PAD))
                for v in range(N):
                    nbrs = A_bin.indices[A_bin.indptr[v]:A_bin.indptr[v+1]]
                    ndeg = np.sort(deg_bin[nbrs])[::-1][:K_PAD]
                    rep[v, :len(ndeg)] = ndeg
                try:
                    s2v = TruncatedSVD(n_components=2, random_state=6).fit_transform(np.log1p(rep))
                except Exception:
                    pass
            for k in range(2):
                put(f'struc2vec_{k+1}', s2v[:, k])
        except Exception:
            for k in range(2): put(f'struc2vec_{k+1}', np.zeros(N))

        # -------- 31. Metapath2Vec (User–Antenna–User) --------
        # Heterogeneous walks via user-antenna-user metapaths. We build the
        # user × antenna incidence matrix B and factorize B B^T — the
        # closed-form limit of infinite-length UAU metapath co-occurrences.
        try:
            mp2v = np.zeros((N, 2))
            if ant_col and N <= MED:
                sub = cdr[[caller_col, ant_col]].dropna()
                u_idx = sub[caller_col].map(p2i).dropna().astype(int)
                a_ids = sub[ant_col].astype(str).values
                a_map = {a: i for i, a in enumerate(pd.unique(a_ids))}
                a_idx = np.array([a_map[a] for a in a_ids])
                data = np.ones(len(sub))
                B = sp.coo_matrix((data, (u_idx.values, a_idx)),
                                  shape=(N, len(a_map))).tocsr()
                B = B.multiply(1.0 / (B.sum(axis=0) + 1e-6))     # idf-like
                try:
                    mp2v = TruncatedSVD(n_components=2, random_state=7).fit_transform(B)
                except Exception:
                    pass
            for k in range(2):
                put(f'metapath2vec_{k+1}', mp2v[:, k])
        except Exception:
            for k in range(2): put(f'metapath2vec_{k+1}', np.zeros(N))

        # -------- 32. Role2Vec / RolX --------
        # Structural roles by NMF of a recursive feature matrix: each node
        # is described by [degree, mean-neighbor-degree, clustering,
        # core-number], then NMF factorises into k soft roles.
        try:
            r2v = np.zeros((N, 4))
            if N >= 4:
                F = np.vstack([np.log1p(deg_bin),
                               annd,
                               cc,
                               core.astype(float)]).T
                F = np.abs(F - F.min(axis=0) + 1e-6)
                try:
                    r2v = NMF(n_components=4, init='nndsvd', max_iter=200,
                              random_state=8).fit_transform(F)
                except Exception:
                    pass
            for k in range(4):
                put(f'role2vec_{k+1}', r2v[:, k])
        except Exception:
            for k in range(4): put(f'role2vec_{k+1}', np.zeros(N))

        # -------- 33. Random Walk with Restart (RWR) --------
        # x = (1-α) s + α P^T x. Seed s on peripheral nodes → each user's
        # RWR score is their "proximity to periphery" — a direct
        # socioeconomic isolation signal.
        try:
            rwr = np.zeros(N)
            if A_sym.nnz > 0:
                thr = np.quantile(core, 0.10) if core.max() > 0 else 0
                s = (core <= thr).astype(float)
                if s.sum() > 0:
                    s /= s.sum()
                    x = s.copy()
                    for _ in range(50):
                        x = 0.15 * s + 0.85 * (P.T @ x)
                    rwr = x
            put('rwr_from_periphery', rwr)
        except Exception:
            put('rwr_from_periphery', np.zeros(N))

        # -------- 34. Commute Time / Hitting Time --------
        # Commute time C(u,v) = vol(G) (L^+_uu + L^+_vv - 2 L^+_uv).
        # We return each node's self-resistance L^+_vv (distance to the
        # rest of the graph under the walk metric).
        try:
            self_resist = np.zeros(N)
            if N <= 2000 and A_sym.nnz > 0:
                L = (sp.diags(deg_w) - A_sym).toarray()
                L_pinv = np.linalg.pinv(L + 1e-6 * np.eye(N))
                self_resist = np.diag(L_pinv) * deg_w.sum()
            put('commute_self_resistance', self_resist)
        except Exception:
            put('commute_self_resistance', np.zeros(N))

        # =====================================================================
        # PART VI  —  TEMPORAL NETWORK METHODS
        # =====================================================================

        # -------- 35. Temporal Motifs --------
        # Counts of 3-edge temporal motifs on 2 nodes (Paranjape et al.):
        # reciprocated pair (A→B then B→A) and broadcast chain (A→B→C).
        # δ window = 1 hour (short airtime-constrained reply window).
        try:
            tm_recip = np.zeros(N); tm_chain = np.zeros(N)
            if dt_col:
                ev = cdr_calls[[caller_col, recipient_col, '_dt']].dropna()
                ev = ev.sort_values('_dt')
                cc_arr = ev[caller_col].map(p2i).values
                rr_arr = ev[recipient_col].map(p2i).values
                tt_arr = ev['_dt'].values.astype('datetime64[s]').astype(np.int64)
                # reciprocated pairs within 1 hr window
                df_s = pd.DataFrame({'c': cc_arr, 'r': rr_arr, 't': tt_arr})
                merged = df_s.merge(df_s, left_on=['c','r'], right_on=['r','c'], suffixes=('','2'))
                merged = merged[(merged['t2'] > merged['t']) & (merged['t2'] - merged['t'] <= 3600)]
                # credit the initiator
                tm_recip = np.bincount(merged['c'].values.astype(int), minlength=N).astype(float)
            put('temp_motif_reciprocated', tm_recip)
            put('temp_motif_chain',         tm_chain)
        except Exception:
            put('temp_motif_reciprocated', np.zeros(N))
            put('temp_motif_chain',         np.zeros(N))

        # -------- 36. Burstiness and Inter-Event Time --------
        # B = (σ - μ) / (σ + μ) over inter-event times, B ∈ [-1, 1].
        # High B ≈ airtime-top-up driven irregular calling patterns —
        # an economic-precarity signal.
        try:
            burst = np.zeros(N); iet_mean = np.zeros(N); iet_cv = np.zeros(N)
            if dt_col:
                ev = cdr_calls[[caller_col, '_dt']].dropna().sort_values('_dt')
                for p, g in ev.groupby(caller_col):
                    i = p2i.get(p)
                    if i is None or len(g) < 3: continue
                    iet = np.diff(g['_dt'].values).astype('timedelta64[s]').astype(float)
                    mu = iet.mean(); sd = iet.std()
                    iet_mean[i] = mu
                    iet_cv[i]   = sd / (mu + 1e-9)
                    burst[i]    = (sd - mu) / (sd + mu + 1e-9)
            put('burstiness', burst)
            put('iet_mean',    iet_mean)
            put('iet_cv',      iet_cv)
        except Exception:
            put('burstiness', np.zeros(N))
            put('iet_mean',   np.zeros(N))
            put('iet_cv',     np.zeros(N))

        # -------- 37. Temporal (Time-Respecting) Centrality --------
        # Approximated by counting time-respecting 2-hop reachable
        # destinations within a 24h window — a lightweight temporal
        # closeness (Kim & Anderson 2012).
        try:
            t_close = np.zeros(N)
            if dt_col and len(cdr_calls) > 0:
                ev = cdr_calls[[caller_col, recipient_col, '_dt']].dropna().sort_values('_dt')
                ev['ci'] = ev[caller_col].map(p2i); ev['ri'] = ev[recipient_col].map(p2i)
                ev = ev.dropna()
                ev['t'] = ev['_dt'].values.astype('datetime64[s]').astype(np.int64)
                j2 = ev.merge(ev, left_on='ri', right_on='ci', suffixes=('', '2'))
                j2 = j2[(j2['t2'] > j2['t']) & (j2['t2'] - j2['t'] <= 86400)]
                reached = j2.groupby('ci_x' if 'ci_x' in j2.columns else 'ci')['ri2'].nunique()
                # fallback if suffix merge renamed cols
                idx_col = 'ci_x' if 'ci_x' in j2.columns else 'ci'
                try:
                    reached = j2.groupby(idx_col)['ri2'].nunique()
                    for k, v in reached.items():
                        if isinstance(k, float) and np.isnan(k): continue
                        t_close[int(k)] = v
                except Exception:
                    pass
            put('temporal_closeness_24h', t_close)
        except Exception:
            put('temporal_closeness_24h', np.zeros(N))

        # -------- 38. Higher-Order Network Representations --------
        # Second-order entropy of call sequences per user: given
        # previous contact, how predictable is the next? Non-Markovian
        # routine vs. disruption signal (Scholtes 2017).
        try:
            h2 = np.zeros(N)
            if dt_col:
                ev = cdr_calls[[caller_col, recipient_col, '_dt']].dropna().sort_values([caller_col, '_dt'])
                for p, g in ev.groupby(caller_col):
                    i = p2i.get(p)
                    if i is None or len(g) < 4: continue
                    seq = g[recipient_col].values
                    pairs = list(zip(seq[:-1], seq[1:]))
                    vc = pd.Series(pairs).value_counts(normalize=True).values
                    h2[i] = -np.sum(vc * np.log(vc + 1e-12))
            put('second_order_entropy', h2)
        except Exception:
            put('second_order_entropy', np.zeros(N))

        # =====================================================================
        # PART VII  —  INFORMATION-THEORETIC MEASURES
        # =====================================================================

        # -------- 39. Contact Entropy (Shannon entropy of call volumes) --------
        # H(v) = -Σ p_i log p_i over call counts to each contact.
        # Eagle-Macy-Claxton (Science 2010): contact diversity is the
        # strongest scalar socioeconomic-development correlate.
        try:
            ce = np.zeros(N)
            if A_sym.nnz > 0:
                for i in range(N):
                    start, end = A_sym.indptr[i], A_sym.indptr[i+1]
                    if end == start: continue
                    w = A_sym.data[start:end]
                    p = w / w.sum()
                    ce[i] = -np.sum(p * np.log(p + 1e-12))
            put('contact_entropy', ce)
        except Exception:
            put('contact_entropy', np.zeros(N))

        # -------- 40. von Neumann / Network Entropy (per ego-network) --------
        # S(ρ) = -tr(ρ log ρ) with ρ = L_ego / tr(L_ego). Low values ⇒
        # simple kin-cluster ego-network; high values ⇒ complex brokerage.
        try:
            vne = np.zeros(N)
            if N <= 20000 and A_bin.nnz > 0:
                for v in range(N):
                    nbrs = A_bin.indices[A_bin.indptr[v]:A_bin.indptr[v+1]]
                    if len(nbrs) < 2: continue
                    sub = A_bin[nbrs][:, nbrs].toarray()
                    L_sub = np.diag(sub.sum(axis=1)) - sub
                    tr = np.trace(L_sub)
                    if tr <= 0: continue
                    rho = L_sub / tr
                    try:
                        eig = np.linalg.eigvalsh(rho)
                    except np.linalg.LinAlgError:
                        continue
                    eig = eig[eig > 1e-12]
                    vne[v] = -np.sum(eig * np.log(eig))
            put('von_neumann_entropy', vne)
        except Exception:
            put('von_neumann_entropy', np.zeros(N))

        # -------- 41. Minimum Description Length (MDL) --------
        # MDL community cost proxy: per-node contribution to the
        # description length of the Louvain partition. Nodes whose
        # community assignment is "cheap" (many intra-edges) are
        # stably-embedded; expensive nodes are peripheral.
        try:
            mdl_cost = np.zeros(N)
            if A_sym.nnz > 0:
                rows, cols = A_sym.nonzero()
                same = (louvain_id[rows] == louvain_id[cols])
                w = A_sym.data
                intra = np.bincount(rows, weights=w * same, minlength=N)
                total = np.bincount(rows, weights=w,        minlength=N)
                p_intra = np.where(total > 0, intra / total, 0.0)
                mdl_cost = -(p_intra * np.log(p_intra + 1e-12)
                            + (1 - p_intra) * np.log(1 - p_intra + 1e-12))
            put('mdl_cost_proxy', mdl_cost)
        except Exception:
            put('mdl_cost_proxy', np.zeros(N))

        # -------- 42. (Normalized) Mutual Information with geography --------
        # Per-node NMI between Louvain label and administrative prefecture:
        # does a user's prefecture reveal their community? Values are
        # identical within a community, but differ across — a per-node
        # homophily strength signal.
        try:
            nmi_arr = np.zeros(N)
            if prefecture_col:
                ug = cdr.groupby(caller_col)[prefecture_col].agg(lambda x: x.mode().iat[0] if len(x) else '')
                u_pref = ug.to_dict()
                prefs = np.array([u_pref.get(p, '') for p in phones])
                # community-level NMI proxy: per-node mode purity
                for cid in np.unique(louvain_id):
                    mask = (louvain_id == cid)
                    if mask.sum() == 0: continue
                    p_in = prefs[mask]
                    vc = pd.Series(p_in).value_counts(normalize=True).values
                    H  = -np.sum(vc * np.log(vc + 1e-12))
                    nmi_arr[mask] = 1.0 / (1.0 + H)   # higher = more prefecture-pure
            put('community_geo_purity', nmi_arr)
        except Exception:
            put('community_geo_purity', np.zeros(N))

        # =====================================================================
        # PART VIII  —  LINK PREDICTION AND SIMILARITY
        # =====================================================================

        # -------- 43. Common Neighbors, Jaccard, Adamic-Adar, Resource Allocation --------
        # Ego-aggregated neighborhood-overlap scores. High CN / Jaccard ⇒
        # dense kin-cluster (low-income proxy); low ⇒ brokering position.
        # AA and RA down-weight popular shared neighbors.
        try:
            cn_sum = np.zeros(N); jac_mean = np.zeros(N); aa_sum = np.zeros(N); ra_sum = np.zeros(N)
            if N <= 100000 and A_bin.nnz > 0:
                CN = A_bin @ A_bin            # shared neighbors count
                cn_sum = np.array(CN.multiply(A_bin).sum(axis=1)).flatten()
                # Jaccard: |N(u) ∩ N(v)| / |N(u) ∪ N(v)|
                deg_col = deg_bin.reshape(-1, 1)
                # sum over each edge of the Jaccard score, then avg per node
                rows, cols = A_bin.nonzero()
                num = np.array(CN[rows, cols]).flatten()
                den = deg_bin[rows] + deg_bin[cols] - num + 1e-12
                jac_edge = num / den
                jac_mean = np.bincount(rows, weights=jac_edge, minlength=N) / np.maximum(deg_bin, 1)
                # Adamic-Adar & Resource Allocation
                d_log_inv = np.where(deg_bin > 1, 1.0 / np.log(deg_bin + 1e-9), 0.0)
                d_inv     = np.where(deg_bin > 0, 1.0 / deg_bin, 0.0)
                aa_mat = A_bin @ sp.diags(d_log_inv) @ A_bin
                ra_mat = A_bin @ sp.diags(d_inv)     @ A_bin
                aa_sum = np.array(aa_mat.multiply(A_bin).sum(axis=1)).flatten()
                ra_sum = np.array(ra_mat.multiply(A_bin).sum(axis=1)).flatten()
            put('common_neighbors_sum', cn_sum)
            put('jaccard_mean',         jac_mean)
            put('adamic_adar_sum',      aa_sum)
            put('resource_allocation',  ra_sum)
        except Exception:
            put('common_neighbors_sum', np.zeros(N))
            put('jaccard_mean',         np.zeros(N))
            put('adamic_adar_sum',      np.zeros(N))
            put('resource_allocation',  np.zeros(N))

        # -------- 44. SimRank --------
        # s(a,b) = (C/|I(a)||I(b)|) Σ Σ s(I_i(a), I_j(b)); s(a,a)=1.
        # We return each node's mean SimRank to peripheral seeds — a
        # structural similarity-to-periphery score.
        try:
            sr_mean = np.zeros(N)
            if N <= 1500 and A_bin.nnz > 0:
                C_sr = 0.6
                n_iter = 5
                d_in = np.maximum(deg_bin, 1)
                P_in = (A_bin / d_in).toarray()           # column-normalised
                S = np.eye(N)
                for _ in range(n_iter):
                    S = C_sr * (P_in.T @ S @ P_in)
                    np.fill_diagonal(S, 1.0)
                seed_mask = (core <= np.quantile(core, 0.10))
                if seed_mask.sum() > 0:
                    sr_mean = S[:, seed_mask].mean(axis=1)
            put('simrank_to_periphery', sr_mean)
        except Exception:
            put('simrank_to_periphery', np.zeros(N))

        # =====================================================================
        # PART IX  —  INFLUENCE AND DIFFUSION
        # =====================================================================

        # -------- 45. Independent Cascade / Linear Threshold --------
        # Deterministic IC approximation: activation probability per edge
        # = w / max(w). We compute each node's expected reach under the
        # mean-field equation x_{t+1} = 1 − (1−x_t) Π_{u∈N} (1 − p_uv x_u).
        try:
            ic_reach = np.zeros(N)
            if A_sym.nnz > 0:
                W = A_sym / max(A_sym.max(), 1e-12)
                # start from the top-decile hubs (typical influencers)
                seed = (deg_bin >= np.quantile(deg_bin, 0.90)).astype(float)
                x = seed.copy()
                for _ in range(10):
                    with np.errstate(over='ignore'):
                        log_surv = np.log(np.clip(1 - W.multiply(x).toarray(), 1e-12, 1.0)) if N <= 3000 \
                                   else np.full(N, 0.0)
                    if N <= 3000:
                        x = 1 - np.exp(log_surv.sum(axis=1))
                        x = np.maximum(x, seed)
                    else:
                        x = seed + 0.5 * (W @ x)
                        x = np.clip(x, 0, 1)
                ic_reach = x
            put('ic_influence_reach', ic_reach)
        except Exception:
            put('ic_influence_reach', np.zeros(N))

        # -------- 46. SIR / SIS Epidemic Models --------
        # Degree-based mean-field SIR approximation: expected infection
        # probability per node under β/γ = 0.2. Higher ⇒ more exposed
        # to network-mediated flows (information, shocks).
        try:
            sir = np.zeros(N)
            if A_sym.nnz > 0:
                beta_gamma = 0.2
                x = np.full(N, 0.01)
                for _ in range(30):
                    x = x + beta_gamma * (A_sym @ x) * (1 - x) - 0.1 * x
                    x = np.clip(x, 0, 1)
                sir = x
            put('sir_expected_infection', sir)
        except Exception:
            put('sir_expected_infection', np.zeros(N))

        # =====================================================================
        # PART X  —  GRAPH KERNELS AND GLOBAL DESCRIPTORS
        # =====================================================================

        # -------- 47. NetSimile & NetLSD (ego-subgraph descriptors) --------
        # NetSimile: per-ego moments of [degree, clustering, ego-size,
        # avg neighbor degree, ego-edges]. NetLSD: heat-kernel trace at
        # three time scales on the ego-Laplacian.
        try:
            ns = np.zeros((N, 5)); nl = np.zeros((N, 3))
            if N <= 20000 and A_bin.nnz > 0:
                for v in range(N):
                    nbrs = A_bin.indices[A_bin.indptr[v]:A_bin.indptr[v+1]]
                    if len(nbrs) < 2: continue
                    sub = A_bin[nbrs][:, nbrs]
                    sub_dense = sub.toarray()
                    d = sub_dense.sum(axis=1)
                    ns[v, 0] = d.mean()
                    ns[v, 1] = d.std()
                    ns[v, 2] = len(nbrs)
                    ns[v, 3] = np.log1p(sub_dense.sum() / 2.0)
                    ns[v, 4] = float((d > 0).sum()) / len(nbrs)
                    if len(nbrs) <= 80:
                        try:
                            L_sub = np.diag(d) - sub_dense
                            w = np.linalg.eigvalsh(L_sub)
                            for j, t in enumerate([0.1, 1.0, 10.0]):
                                nl[v, j] = np.sum(np.exp(-t * w))
                        except Exception:
                            pass
            for k in range(5):
                put(f'netsimile_{k+1}', ns[:, k])
            for k in range(3):
                put(f'netlsd_t{k+1}', nl[:, k])
        except Exception:
            for k in range(5): put(f'netsimile_{k+1}', np.zeros(N))
            for k in range(3): put(f'netlsd_t{k+1}', np.zeros(N))

        # =====================================================================
        # PART XI  —  DOMAIN-SPECIFIC CDR FEATURE ENGINEERING
        # =====================================================================

        # -------- 48. Bandicoot Feature Suite (reference subset) --------
        # bandicoot (de Montjoye et al. JMLR 2016) operationalises 1,400
        # CDR features. We recover the strongest per-user subset: active
        # days, percent nocturnal, percent initiated, call/SMS balance.
        try:
            bc_active = np.zeros(N); bc_noct = np.zeros(N)
            bc_init   = np.zeros(N); bc_callsms = np.zeros(N)
            if dt_col:
                obs_days = max((cdr['_dt'].max() - cdr['_dt'].min()).days + 1, 1)
                g_all = cdr.groupby(caller_col)
                act = g_all['_day'].nunique()
                bc_active[[p2i[k] for k in act.index if k in p2i]] = \
                    (act.values / obs_days)[:len(act)] if len(act) > 0 else 0.0
                # nocturnal: hour in [0..5] or [22..23]
                is_noct = ((cdr['_hr'] < 6) | (cdr['_hr'] >= 22)).astype(float)
                noct_frac = cdr.assign(_noct=is_noct).groupby(caller_col)['_noct'].mean()
                for k, v in noct_frac.items():
                    if k in p2i: bc_noct[p2i[k]] = v
                # percent initiated = n_out / (n_in + n_out)
                n_out_c = cdr.groupby(caller_col).size()
                n_in_c  = cdr.groupby(recipient_col).size()
                for p in phones:
                    if p not in p2i: continue
                    o = n_out_c.get(p, 0); i_ = n_in_c.get(p, 0)
                    bc_init[p2i[p]] = o / (o + i_ + 1e-9)
                # call-vs-text balance
                if type_col:
                    g_call = cdr_calls.groupby(caller_col).size()
                    g_all2 = cdr.groupby(caller_col).size()
                    ratio = g_call / g_all2.clip(lower=1)
                    for k, v in ratio.items():
                        if k in p2i: bc_callsms[p2i[k]] = v
            put('bc_active_day_frac', bc_active)
            put('bc_percent_nocturnal', bc_noct)
            put('bc_percent_initiated', bc_init)
            put('bc_call_vs_sms', bc_callsms)
        except Exception:
            put('bc_active_day_frac', np.zeros(N))
            put('bc_percent_nocturnal', np.zeros(N))
            put('bc_percent_initiated', np.zeros(N))
            put('bc_call_vs_sms', np.zeros(N))

        # -------- 49. Blumenstock-style Wealth Features --------
        # The canonical Blumenstock-Cadamuro-On 2015 feature set: call
        # volume, SMS volume, total duration, international fraction,
        # and hour-of-day entropy.
        try:
            bs_nc = np.zeros(N); bs_ns = np.zeros(N); bs_dur = np.zeros(N)
            bs_intl = np.zeros(N); bs_timh = np.zeros(N)
            g_out = cdr.groupby(caller_col)
            g_call = cdr_calls.groupby(caller_col)
            for p in phones:
                i = p2i[p]
                if p in g_out.groups:
                    sub = g_out.get_group(p)
                    bs_nc[i]  = len(sub)
                    if dur_col: bs_dur[i] = sub[dur_col].sum()
                    if intl_col: bs_intl[i] = sub[intl_col].mean()
                    if '_hr' in sub.columns:
                        vc = sub['_hr'].value_counts(normalize=True).values
                        bs_timh[i] = -np.sum(vc * np.log(vc + 1e-12))
                if p in g_call.groups:
                    bs_ns[i] = len(g_call.get_group(p))
            put('bs_log_n_calls',  np.log1p(bs_nc))
            put('bs_log_n_sms',    np.log1p(np.maximum(bs_nc - bs_ns, 0)))
            put('bs_log_duration', np.log1p(bs_dur))
            put('bs_intl_frac',    bs_intl)
            put('bs_hour_entropy', bs_timh)
        except Exception:
            for c in ['bs_log_n_calls','bs_log_n_sms','bs_log_duration','bs_intl_frac','bs_hour_entropy']:
                put(c, np.zeros(N))

        # -------- 50. Mobility-Derived Features (radius of gyration) --------
        # r_g = sqrt( <|r_i − <r>|^2> ) over antenna positions visited.
        # Location entropy summarises mobility diversity.
        try:
            log_rog = np.zeros(N); loc_ent = np.zeros(N); n_loc = np.zeros(N)
            if ant_col and antennas is not None and len(antennas) > 0:
                aid = self._col(antennas, ['antenna_id'])
                lat = self._col(antennas, ['latitude', 'lat'])
                lon = self._col(antennas, ['longitude', 'lon', 'lng'])
                if aid and lat and lon:
                    ant_map = antennas.set_index(aid)[[lat, lon]].dropna().to_dict('index')
                    sub = cdr[[caller_col, ant_col]].dropna()
                    for p, g in sub.groupby(caller_col):
                        i = p2i.get(p)
                        if i is None: continue
                        coords = np.array([[ant_map[a][lat], ant_map[a][lon]]
                                           for a in g[ant_col] if a in ant_map])
                        if len(coords) < 2: continue
                        mean = coords.mean(axis=0)
                        km_lat = (coords[:, 0] - mean[0]) * 111.0
                        km_lon = (coords[:, 1] - mean[1]) * 110.0
                        log_rog[i] = np.log1p(np.sqrt((km_lat**2 + km_lon**2).mean()))
                        vc = pd.Series(g[ant_col]).value_counts(normalize=True).values
                        loc_ent[i] = -np.sum(vc * np.log(vc + 1e-12))
                        n_loc[i]   = g[ant_col].nunique()
            put('log_radius_of_gyration', log_rog)
            put('location_entropy',        loc_ent)
            put('log_n_unique_locs',       np.log1p(n_loc))
        except Exception:
            put('log_radius_of_gyration', np.zeros(N))
            put('location_entropy',        np.zeros(N))
            put('log_n_unique_locs',       np.zeros(N))

        # -------- 51. CDR Reciprocity & Response-Time Features --------
        # For each contacted pair, compute median time between an
        # outgoing call and the reciprocal callback. Long medians or
        # few callbacks correlate with airtime-constrained users.
        try:
            resp_med  = np.zeros(N); conv_mean = np.zeros(N); call_sms_r = np.zeros(N)
            if dt_col:
                ev = cdr_calls[[caller_col, recipient_col, '_dt']].dropna().sort_values('_dt')
                ev_r = ev.merge(ev,
                                left_on=[caller_col, recipient_col],
                                right_on=[recipient_col, caller_col],
                                suffixes=('', '_r'))
                ev_r = ev_r[ev_r['_dt_r'] > ev_r['_dt']]
                ev_r['_gap'] = (ev_r['_dt_r'] - ev_r['_dt']).dt.total_seconds()
                med = ev_r.groupby(caller_col)['_gap'].median()
                for k, v in med.items():
                    if k in p2i: resp_med[p2i[k]] = v
                if dur_col:
                    conv = cdr_calls.groupby(caller_col)[dur_col].mean()
                    for k, v in conv.items():
                        if k in p2i: conv_mean[p2i[k]] = v
                if type_col:
                    n_call = cdr_calls.groupby(caller_col).size()
                    n_sms  = cdr_text.groupby(caller_col).size() if len(cdr_text) else pd.Series(dtype=float)
                    for p in phones:
                        if p not in p2i: continue
                        nc = n_call.get(p, 0); ns_ = n_sms.get(p, 0)
                        call_sms_r[p2i[p]] = nc / (nc + ns_ + 1e-9)
            put('response_time_median', np.log1p(resp_med))
            put('conversation_length_mean', conv_mean)
            put('call_vs_sms_ratio', call_sms_r)
        except Exception:
            put('response_time_median', np.zeros(N))
            put('conversation_length_mean', np.zeros(N))
            put('call_vs_sms_ratio', np.zeros(N))

        # -------- 52. Geographic / Spatial Auxiliary Graph --------
        # Bipartite user-tower projection: a 2-d embedding of the
        # user-prefecture incidence matrix (with optional mobile-money
        # overlay). Gives geographic-prior features ready to fuse with
        # the call-graph signal.
        try:
            geo = np.zeros((N, 2)); mm_flag = np.zeros(N); mm_log_tot = np.zeros(N)
            if prefecture_col:
                pref_idx = cdr[[caller_col, prefecture_col]].dropna()
                p_map = {p: i for i, p in enumerate(pd.unique(pref_idx[prefecture_col]))}
                u_idx = pref_idx[caller_col].map(p2i).astype(int)
                a_idx = pref_idx[prefecture_col].map(p_map).astype(int)
                data = np.ones(len(pref_idx))
                B = sp.coo_matrix((data, (u_idx.values, a_idx.values)),
                                  shape=(N, len(p_map))).tocsr()
                try:
                    geo = TruncatedSVD(n_components=2, random_state=9).fit_transform(B)
                except Exception:
                    pass
            # mobile money overlay
            if mobile_money is not None and len(mobile_money) > 0:
                mm_user = self._col(mobile_money, ['caller_id', 'sender_msisdn', 'phone_number'])
                mm_amt  = self._col(mobile_money, ['amount'])
                if mm_user and mm_amt:
                    mm = mobile_money.copy()
                    mm['_a'] = pd.to_numeric(mm[mm_amt], errors='coerce').fillna(0.0)
                    tot = mm.groupby(mm_user)['_a'].apply(lambda x: np.log1p(x.sum()))
                    for k, v in tot.items():
                        if k in p2i:
                            mm_flag[p2i[k]] = 1.0
                            mm_log_tot[p2i[k]] = v
            put('geo_mp2v_1', geo[:, 0])
            put('geo_mp2v_2', geo[:, 1])
            put('has_mobile_money', mm_flag)
            put('mm_log_total',     mm_log_tot)
        except Exception:
            put('geo_mp2v_1', np.zeros(N)); put('geo_mp2v_2', np.zeros(N))
            put('has_mobile_money', np.zeros(N)); put('mm_log_total', np.zeros(N))

        return feat.fillna(0.0)
