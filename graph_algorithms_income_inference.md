# Graph & Network Algorithms for Income Inference on Phone-Call Graphs

**A technical reference for ML researchers building pipelines on caller-callee networks, with a focus on detecting very low-income users.**

---

## Scope and Framing

This document catalogues algorithms — classical, spectral, stochastic, and embedding-based — whose outputs can serve as node-level, edge-level, or graph-level signals for socioeconomic inference on a phone contact network. Each entry is framed around three questions: *what it computes*, *what it means structurally*, and *why that structure is plausibly correlated with income position*.

Socioeconomic signal in phone networks typically manifests through four structural regularities, which we reference repeatedly below:

1. **Homophily** — people of similar income tend to contact each other more (assortative mixing by socioeconomic status, documented in CDR and online social data).
2. **Network size and diversity** — higher-income individuals tend to have larger, more geographically and topologically diverse ego-networks; low-income users often show smaller, denser, locally clustered neighborhoods.
3. **Brokerage and bridging capital** — access to structural holes correlates with information advantage and economic returns (Burt); low-income users typically sit inside dense clusters rather than between them.
4. **Temporal regularity** — call timing, burstiness, and regularity of contact patterns differ across socioeconomic strata (irregular, sparse, or highly bursty patterns often correlate with economic precarity).

Everything below is evaluated against these four channels of signal.

---

## Table of Contents

- **Part I** — Centrality and Ranking
- **Part II** — Local Structural and Ego-Network Features
- **Part III** — Community Detection
- **Part IV** — Spectral Methods
- **Part V** — Random Walks and Node Embeddings
- **Part VI** — Temporal Network Methods
- **Part VII** — Information-Theoretic Measures
- **Part VIII** — Link Prediction and Similarity
- **Part IX** — Influence and Diffusion
- **Part X** — Graph Kernels and Global Descriptors
- **Part XI** — Domain-Specific CDR Feature Engineering
- **Synthesis**

---

# Part I — Centrality and Ranking

## 1. Degree Centrality (and weighted strength)

**Summary.** Degree is the count of neighbors; strength generalizes to weighted networks as the sum of incident edge weights (e.g., total call volume or duration). In a phone graph, the in/out-degree and in/out-strength distinguish broadcasters from receivers. Degree is the coarsest structural measure but is remarkably predictive because it correlates with social capital, labor-market access, and contact diversity.

**Income signal relevance.** Empirical CDR studies (notably Blumenstock et al., 2015) find that the size of a user's contact network is one of the single most predictive features of household wealth; very low-income users tend to have low degree and low strength, often concentrated within small kin networks.

**Resources.**
- NetworkX degree centrality documentation: https://networkx.org/documentation/stable/reference/algorithms/centrality.html
- Blumenstock, Cadamuro, On, "Predicting poverty and wealth from mobile phone metadata," *Science* 350(6264), 2015: https://www.science.org/doi/10.1126/science.aac4420
- YouTube — "Network Analysis. Lecture 2. Node centrality measures," Leonid Zhukov channel (degree, closeness, betweenness walk-through).

---

## 2. Betweenness Centrality

**Summary.** Betweenness measures the fraction of shortest paths through a node; formally, $C_B(v) = \sum_{s \neq v \neq t} \sigma_{st}(v)/\sigma_{st}$. Nodes with high betweenness are structural bridges whose removal would fragment communication flow. Exact computation is $O(nm)$ via Brandes' algorithm; for large CDR graphs, sampling-based approximations (Geisberger et al., Riondato-Kornaropoulos) are standard.

**Income signal relevance.** Brokerage across communities is a classical correlate of economic returns; users embedded as bridges between distinct clusters plausibly have labor-market information advantages, whereas low-income users tend to have low betweenness — they are embedded inside rather than between communities.

**Resources.**
- Brandes, "A Faster Algorithm for Betweenness Centrality," 2001: https://www.tandfonline.com/doi/abs/10.1080/0022250X.2001.9990249
- Riondato & Kornaropoulos, "Fast approximation of betweenness centrality through sampling," 2016: https://arxiv.org/abs/1409.6173
- YouTube — "Betweenness Centrality" by William Fiset (algorithmic intuition, pseudocode).

---

## 3. Closeness Centrality

**Summary.** Closeness is the reciprocal of the mean shortest-path distance from a node to all others: $C_C(v) = (n-1)/\sum_u d(v,u)$. It captures how "central" a node is in terms of reachability. Harmonic closeness replaces the mean with a harmonic mean and gracefully handles disconnected components.

**Income signal relevance.** Proximity to the network core tends to correlate with access to information flows, services, and opportunities; peripheral, high-distance nodes are disproportionately represented among low-income, geographically isolated, or socially marginal users.

**Resources.**
- Boldi & Vigna, "Axioms for Centrality," 2014 (harmonic centrality rationale): https://arxiv.org/abs/1308.2140
- NetworkX closeness documentation: https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.centrality.closeness_centrality.html

---

## 4. Eigenvector Centrality

**Summary.** Eigenvector centrality assigns each node a score proportional to the sum of its neighbors' scores: $Ax = \lambda x$, with $x$ the leading eigenvector of the adjacency matrix. Unlike degree, it weights connections by the importance of the neighbors themselves, producing a recursive "you are who you know" measure. It is sensitive to disconnected components and can collapse onto hubs in scale-free graphs.

**Income signal relevance.** If income is homophilous, high eigenvector centrality concentrates in well-connected socioeconomic strata; low-income users systematically have neighbors who are themselves low-centrality, producing low eigenvector scores as a recursive homophily signal.

**Resources.**
- Newman, *Networks: An Introduction*, Chapter 7: https://global.oup.com/academic/product/networks-9780198805090
- YouTube — "Eigenvector Centrality explained" on Data Science Conversations / related network science channels.

---

## 5. Katz Centrality

**Summary.** Katz extends eigenvector centrality by adding an attenuation factor $\alpha$ on longer walks: $x = (I - \alpha A)^{-1} \mathbf{1} \cdot \beta$. It counts all walks but discounts longer ones geometrically, and unlike eigenvector centrality handles directed acyclic structure and zero-degree nodes gracefully. Choice of $\alpha < 1/\lambda_{\max}(A)$ is required for convergence.

**Income signal relevance.** Katz captures diffuse reachability — the number of ways a node can be reached through the network — which is a smoother proxy for social embeddedness than raw degree; low-income users tend to have low Katz scores even when they have modest degree, because their reachable shells are small and locally clustered.

**Resources.**
- Katz, "A new status index derived from sociometric analysis," *Psychometrika* 1953: https://link.springer.com/article/10.1007/BF02289026
- NetworkX Katz centrality: https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.centrality.katz_centrality.html

---

## 6. PageRank and Personalized PageRank (PPR)

**Summary.** PageRank is the stationary distribution of a random walker who teleports uniformly with probability $1-\alpha$. Personalized PageRank replaces the uniform teleport with a seed distribution, yielding a node-specific importance ranking relative to a query node. On weighted CDR graphs, PPR scores respect call-volume edge weights, producing a local-global importance measure.

**Income signal relevance.** Global PageRank separates hubs from peripheries (peripheral nodes are overrepresented among low-income users); PPR rooted at known low-income seeds can propagate labels across the graph for semi-supervised income classification via homophily.

**Resources.**
- Page, Brin, Motwani, Winograd, "The PageRank Citation Ranking," 1999: http://ilpubs.stanford.edu:8090/422/
- Haveliwala, "Topic-Sensitive PageRank," 2002: https://nlp.stanford.edu/pubs/pagerank-www02.pdf
- YouTube — "Stanford CS224W: PageRank" (Jure Leskovec, 2021 lecture series): https://www.youtube.com/playlist?list=PLoROMvodv4rPLKxIpqhjhPgdQy7imNkDn

---

## 7. HITS (Hubs and Authorities)

**Summary.** Kleinberg's HITS algorithm assigns each node two scores: an authority score (sum of hub scores of in-neighbors) and a hub score (sum of authority scores of out-neighbors). They are jointly computed as singular vectors of $A$. In a directed call graph, this separates frequent callers (hubs) from frequent callees (authorities), which do not need to coincide.

**Income signal relevance.** The hub/authority asymmetry is informative in economies with role-specialized phones — e.g., mobile-money agents, micro-enterprise contact points, or informal labor coordinators — which are authority-heavy; low-income individuals typically score low on both dimensions.

**Resources.**
- Kleinberg, "Authoritative Sources in a Hyperlinked Environment," JACM 1999: https://www.cs.cornell.edu/home/kleinber/auth.pdf
- NetworkX HITS documentation: https://networkx.org/documentation/stable/reference/algorithms/link_analysis.html

---

## 8. k-Core Decomposition and Coreness

**Summary.** A $k$-core is the maximal subgraph in which every vertex has at least $k$ neighbors within the subgraph; coreness $c(v)$ is the largest $k$ for which $v$ is in the $k$-core. It is computed in linear time via iterative pruning. Coreness captures hierarchical embeddedness — deeper cores correspond to denser, more cohesive network interiors.

**Income signal relevance.** Low-coreness users are peripheral — attached to the network through few redundant connections — which correlates with social isolation and economic vulnerability; core/periphery position is a stable, coarse socioeconomic sorting signal.

**Resources.**
- Batagelj & Zaversnik, "An O(m) algorithm for cores decomposition of networks," 2003: https://arxiv.org/abs/cs/0310049
- Malliaros et al., "The Core Decomposition of Networks: Theory, Algorithms and Applications," VLDB Journal 2020: https://arxiv.org/abs/1910.03158

---

## 9. Harmonic Centrality

**Summary.** Harmonic centrality is $C_H(v) = \sum_{u \neq v} 1/d(v,u)$, a variant that sums reciprocal distances so unreachable nodes contribute zero rather than infinity. It handles disconnected CDR graphs more robustly than closeness centrality and is monotone under graph densification.

**Income signal relevance.** Like closeness, it tracks proximity to the network mass and is therefore anticorrelated with peripheral/low-income position, while gracefully handling real CDR networks which typically have many small components.

**Resources.**
- Boldi & Vigna, "Axioms for Centrality," 2014: https://arxiv.org/abs/1308.2140
- Marchiori & Latora, "Harmony in the small-world," 2000: https://arxiv.org/abs/cond-mat/0008357

---

## 10. Subgraph Centrality and Communicability

**Summary.** Subgraph centrality is $C_S(v) = (e^A)_{vv} = \sum_k \mu_k^2 e^{\lambda_k}$, counting closed walks from $v$ weighted by inverse factorial of length; communicability extends this to pairs as $(e^A)_{uv}$. These measures use the matrix exponential as a soft path counter and capture participation in dense substructures at all scales.

**Income signal relevance.** Low-income users tend to be embedded in tightly clustered, small ego-networks that produce distinctive communicability patterns (high self-communicability but low diversity); these measures can act as nonlinear substitutes for raw clustering coefficient.

**Resources.**
- Estrada & Rodríguez-Velázquez, "Subgraph centrality in complex networks," 2005: https://arxiv.org/abs/cond-mat/0504730
- Estrada, *The Structure of Complex Networks*, Oxford, Chapter on communicability.

---

# Part II — Local Structural and Ego-Network Features

## 11. Clustering Coefficient (local and global)

**Summary.** The local clustering coefficient $C(v)$ is the fraction of $v$'s neighbor pairs that are themselves connected: $C(v) = 2 T(v) / (d(v)(d(v)-1))$. The global version is the ratio of closed triangles to connected triples. High clustering indicates tight-knit neighborhoods and is a defining feature of social networks.

**Income signal relevance.** Low-income users typically show *higher* local clustering (kin-dominated, geographically co-located contacts) than high-income users with more open, brokerage-rich ego-networks — this is a direct operationalization of the structural-holes income gradient.

**Resources.**
- Watts & Strogatz, "Collective dynamics of small-world networks," *Nature* 1998: https://www.nature.com/articles/30918
- Onnela et al., "Structure and tie strengths in mobile communication networks," PNAS 2007: https://www.pnas.org/doi/10.1073/pnas.0610245104

---

## 12. Burt's Structural Holes: Effective Size, Constraint, Hierarchy

**Summary.** Burt's framework quantifies brokerage. Effective size is $d(v) - $ redundancy; network constraint $C(v)$ measures how much a node's contacts are redundant or mutually connected; hierarchy measures constraint concentration. These were designed explicitly to measure social capital and its economic returns.

**Income signal relevance.** This is arguably the most theoretically motivated single feature family for income inference: Burt's own work established that constraint is negatively correlated with earnings and career mobility; low-income users show high constraint and low effective size.

**Resources.**
- Burt, *Structural Holes: The Social Structure of Competition*, Harvard 1992.
- Burt, "Structural Holes and Good Ideas," AJS 2004: https://www.journals.uchicago.edu/doi/10.1086/421787
- NetworkX structural holes documentation: https://networkx.org/documentation/stable/reference/algorithms/structuralholes.html

---

## 13. Graphlet Degree Vector (GDV) / Motif Counts

**Summary.** For each node, the GDV counts how often it participates in each of the 73 automorphism orbits of graphlets up to size 5. Subgraph/motif counts generalize to edge-level and network-level signatures. These capture fine-grained local topology beyond degree and clustering.

**Income signal relevance.** Ego-network motif mixtures differ systematically between dense kin-clusters (triangle-heavy) and brokerage positions (star- and path-heavy); motif vectors provide a rich structural fingerprint that downstream classifiers can map to income classes.

**Resources.**
- Pržulj, "Biological network comparison using graphlet degree distribution," Bioinformatics 2007: https://academic.oup.com/bioinformatics/article/23/2/e177/202080
- Milo et al., "Network Motifs: Simple Building Blocks of Complex Networks," Science 2002: https://www.science.org/doi/10.1126/science.298.5594.824
- ORCA graphlet counter: https://github.com/thocevar/orca

---

## 14. Assortativity and Attribute Mixing

**Summary.** Degree assortativity is the Pearson correlation of degrees across edges; attribute assortativity generalizes to categorical or continuous node features. Newman's assortativity coefficient $r$ ranges in $[-1, 1]$. Social networks are typically degree-assortative; infrastructure networks are disassortative.

**Income signal relevance.** Computing assortativity of a user's neighborhood over proxy income features (degree, recharge amount, handset model, geographic cell) produces a homophily score that is directly usable as an income-band signal.

**Resources.**
- Newman, "Assortative mixing in networks," PRL 2002: https://arxiv.org/abs/cond-mat/0205405
- NetworkX assortativity: https://networkx.org/documentation/stable/reference/algorithms/assortativity.html

---

## 15. Reciprocity and Tie-Strength Distribution

**Summary.** Reciprocity is the fraction of directed edges whose reverse is also present; in CDR it is often measured as the symmetry of call counts or durations between a pair. Onnela-style tie-strength analysis further distinguishes weak from strong ties via edge weight distributions.

**Income signal relevance.** Low reciprocity patterns (e.g., many incoming calls with no outgoing, or vice versa) are common among users with constrained airtime — a direct financial signal; the mix of strong vs. weak ties also shifts across income strata.

**Resources.**
- Garlaschelli & Loffredo, "Patterns of link reciprocity in directed networks," PRL 2004: https://arxiv.org/abs/cond-mat/0404521
- Onnela et al., PNAS 2007 (linked above).

---

# Part III — Community Detection

## 16. Modularity Optimization: Louvain and Leiden

**Summary.** Modularity $Q = (1/2m)\sum_{ij}[A_{ij} - k_ik_j/2m]\delta(c_i, c_j)$ compares observed within-community edge density to a degree-preserving null model. Louvain greedily merges nodes to maximize $Q$; Leiden adds a refinement step that guarantees well-connected communities and fixes Louvain's disconnected-community bug. Both scale to tens of millions of nodes.

**Income signal relevance.** Communities in CDR networks tend to align with geographic, linguistic, and socioeconomic strata; community membership (as a categorical feature) and within-community vs. across-community edge ratios are strong income predictors via neighborhood homophily.

**Resources.**
- Blondel et al., "Fast unfolding of communities in large networks," 2008: https://arxiv.org/abs/0803.0476
- Traag, Waltman, van Eck, "From Louvain to Leiden," 2019: https://arxiv.org/abs/1810.08473
- YouTube — "Stanford CS224W: Community Detection in Networks" (Jure Leskovec): https://www.youtube.com/playlist?list=PLoROMvodv4rPLKxIpqhjhPgdQy7imNkDn

---

## 17. Infomap

**Summary.** Infomap frames community detection as an information-theoretic compression problem: it partitions the network so that the expected description length of a random walk (using a two-level Huffman code) is minimized, per the Map Equation. It naturally captures flow-based communities and handles directed, weighted, hierarchical, and multilayer networks.

**Income signal relevance.** Because it is built on random-walk flow rather than edge density, Infomap recovers communities that align with *communication flow* — especially useful in CDR graphs where call frequency matters more than binary connection; flow-communities tend to correspond to real socioeconomic clusters.

**Resources.**
- Rosvall & Bergstrom, "Maps of random walks on complex networks reveal community structure," PNAS 2008: https://www.pnas.org/doi/10.1073/pnas.0706851105
- Infomap documentation: https://www.mapequation.org/infomap/

---

## 18. Label Propagation Algorithm (LPA)

**Summary.** LPA assigns each node the majority label of its neighbors, iterated until convergence; it has near-linear time complexity and requires no parameter. In semi-supervised variants, seed labels are fixed and propagated. It is the simplest community-detection-as-smoothing algorithm.

**Income signal relevance.** LPA is the natural baseline for semi-supervised income classification: seed a small labeled set of known low-income and non-low-income users and let labels diffuse through the graph under a homophily assumption.

**Resources.**
- Raghavan, Albert, Kumara, "Near linear time algorithm to detect community structures in large-scale networks," 2007: https://arxiv.org/abs/0709.2938
- NetworkX label propagation: https://networkx.org/documentation/stable/reference/algorithms/community.html

---

## 19. Stochastic Block Model (SBM) and Degree-Corrected SBM

**Summary.** SBM is a generative model in which nodes belong to latent blocks and edges are drawn with block-pair-specific probabilities; degree-corrected SBM (Karrer-Newman) adds per-node degree parameters to avoid lumping hubs into single blocks. Inference via EM, variational methods, or MCMC yields both block assignments and a learned mixing matrix.

**Income signal relevance.** SBM/DC-SBM provide principled soft community memberships and explicit mixing probabilities between blocks — the mixing matrix itself can reveal assortative or disassortative patterns across income-correlated groups; block posteriors are probabilistic features that compose cleanly with downstream classifiers.

**Resources.**
- Karrer & Newman, "Stochastic blockmodels and community structure in networks," 2011: https://arxiv.org/abs/1008.3926
- Peixoto, "Bayesian stochastic blockmodeling," 2019: https://arxiv.org/abs/1705.10225
- graph-tool library (Peixoto): https://graph-tool.skewed.de/

---

## 20. Spectral Clustering / Normalized Cut

**Summary.** Spectral clustering embeds nodes via the $k$ smallest eigenvectors of the normalized Laplacian $L_{\text{sym}} = I - D^{-1/2} A D^{-1/2}$ and applies k-means in the embedding. It approximately minimizes the normalized cut objective and is a canonical relaxation of NP-hard graph partitioning. Extensions include signless Laplacian spectra and shifted Laplacians for directed graphs.

**Income signal relevance.** Spectral coordinates provide a compact geometric representation where distances reflect multi-hop connectivity; these coordinates can be used directly as node features, and spectral clusters often align with geographic/socioeconomic strata in CDR.

**Resources.**
- von Luxburg, "A Tutorial on Spectral Clustering," 2007: https://arxiv.org/abs/0711.0189
- Shi & Malik, "Normalized Cuts and Image Segmentation," TPAMI 2000: https://people.eecs.berkeley.edu/~malik/papers/SM-ncut.pdf

---

## 21. Clique Percolation (CPM) for Overlapping Communities

**Summary.** CPM defines communities as unions of adjacent $k$-cliques (cliques sharing $k-1$ nodes). It yields overlapping community assignments — a node can belong to multiple communities — which is realistic for social networks where individuals bridge family, work, and neighborhood clusters.

**Income signal relevance.** Overlap count (the number of communities a node belongs to) is itself a brokerage feature; low-income users typically belong to a single dense community, while higher-income brokers span several.

**Resources.**
- Palla et al., "Uncovering the overlapping community structure of complex networks in nature and society," Nature 2005: https://www.nature.com/articles/nature03607
- CFinder tool: http://www.cfinder.org/

---

## 22. Hierarchical Community Detection (Girvan-Newman and dendrogram methods)

**Summary.** Girvan-Newman iteratively removes highest-betweenness edges to produce a dendrogram of nested communities. Modern alternatives (hierarchical SBM, multilevel modularity) produce similar hierarchies more efficiently. The hierarchy itself — at what scale a node's community becomes stable — is informative.

**Income signal relevance.** The granularity at which a user "belongs" to a stable community (their dendrogram depth) is a proxy for embedding depth in the social fabric; users whose community membership is fragile (shallow dendrogram) tend to be peripheral.

**Resources.**
- Girvan & Newman, "Community structure in social and biological networks," PNAS 2002: https://www.pnas.org/doi/10.1073/pnas.122653799
- Peixoto, "Hierarchical block structures and high-resolution model selection," 2014: https://arxiv.org/abs/1310.4377

---

# Part IV — Spectral Methods

## 23. Graph Laplacian Eigendecomposition

**Summary.** The combinatorial Laplacian $L = D - A$ and its normalizations ($L_{\text{sym}}$, $L_{\text{rw}}$) have spectra that encode global graph structure: the multiplicity of eigenvalue 0 counts connected components; the second eigenvalue (algebraic connectivity, Fiedler value) measures bottleneck severity. Eigenvectors provide coordinates for embedding and clustering.

**Income signal relevance.** Fiedler coordinates and spectral gaps characterize whether a user sits in a well-connected core or behind a bottleneck — bottleneck-isolated users are disproportionately low-income; per-node Laplacian coordinates feed directly into downstream classifiers.

**Resources.**
- Chung, *Spectral Graph Theory*, AMS 1997: https://mathweb.ucsd.edu/~fan/research/revised.html
- Spielman, "Spectral Graph Theory" lecture notes, Yale: http://cs-www.cs.yale.edu/homes/spielman/sgta/

---

## 24. Laplacian Eigenmaps

**Summary.** Laplacian Eigenmaps (Belkin-Niyogi) compute the bottom eigenvectors of $L$ to produce a low-dimensional embedding that preserves local neighborhood structure — nodes connected by high-weight edges are placed close. It is the spectral relaxation underlying many manifold-learning and graph-embedding methods.

**Income signal relevance.** The embedding yields a continuous manifold in which neighborhood structure is preserved; distances between a target user and labeled low-income seeds in this space are directly usable as soft classification features.

**Resources.**
- Belkin & Niyogi, "Laplacian Eigenmaps for Dimensionality Reduction and Data Representation," 2003: https://www2.imm.dtu.dk/projects/manifold/Papers/Laplacian.pdf

---

## 25. Graph Signal Processing (GSP) and Graph Fourier Transform

**Summary.** GSP lifts classical signal processing to graphs by treating node-valued signals as vectors and using the Laplacian eigenbasis as a graph Fourier basis. Filters (low-pass, band-pass) are defined as polynomials of $L$; the framework provides a principled way to smooth, denoise, and decompose signals defined on a CDR graph with a formal spectral-domain interpretation.

**Income signal relevance.** Treating income, mobile-money balance, or handset class as a graph signal and applying low-pass filtering propagates labels across the network under a smoothness prior — a formally elegant semi-supervised approach to income inference.

**Resources.**
- Shuman et al., "The Emerging Field of Signal Processing on Graphs," IEEE SPM 2013: https://arxiv.org/abs/1211.0053
- Ortega et al., "Graph Signal Processing: Overview, Challenges, and Applications," Proc. IEEE 2018: https://arxiv.org/abs/1712.00468

---

## 26. Heat Kernel and Heat Kernel Signatures

**Summary.** The heat kernel $H_t = e^{-tL}$ gives the probability that a random diffusion starting at one node is at another at time $t$; the diagonal $(H_t)_{vv}$ varies across $t$ to give a node's Heat Kernel Signature (HKS), a multiscale local descriptor. HKS is invariant under isomorphism and robust to noise.

**Income signal relevance.** HKS compactly encodes the multiscale local geometry around each user; differences in HKS between peripheral kin-cluster users and core brokers are often pronounced, yielding a useful descriptor for socioeconomic classification.

**Resources.**
- Sun, Ovsjanikov, Guibas, "A Concise and Provably Informative Multi-Scale Signature Based on Heat Diffusion," 2009: https://doi.org/10.1111/j.1467-8659.2009.01515.x

---

# Part V — Random Walks and Node Embeddings

## 27. DeepWalk

**Summary.** DeepWalk samples truncated random walks from each node and treats each walk as a "sentence," training skip-gram (Word2Vec) on the walks to produce $d$-dimensional node embeddings. The embedding captures co-occurrence statistics in walks — nodes frequently visited together end up close in Euclidean space. It was the first neural graph embedding to achieve scalable unsupervised learning on large networks.

**Income signal relevance.** Walk-based embeddings encode neighborhood context at the scale of the walk length, so users in the same socioeconomic cluster end up nearby in embedding space — directly exploitable by a downstream income classifier.

**Resources.**
- Perozzi, Al-Rfou, Skiena, "DeepWalk: Online Learning of Social Representations," KDD 2014: https://arxiv.org/abs/1403.6652
- YouTube — "Graph Representation Learning" (Stanford CS224W lecture on random-walk embeddings).

---

## 28. node2vec

**Summary.** node2vec generalizes DeepWalk with a biased second-order random walk controlled by parameters $p$ (return) and $q$ (in-out), interpolating between BFS-like (structural equivalence) and DFS-like (homophily) exploration. This lets the practitioner tune whether embeddings reflect community membership or role equivalence.

**Income signal relevance.** Tuning $q$ toward DFS-like walks produces embeddings that emphasize community/homophily structure — ideal for income homophily signals — while low-$q$ settings surface structurally equivalent peripheral-user roles.

**Resources.**
- Grover & Leskovec, "node2vec: Scalable Feature Learning for Networks," KDD 2016: https://arxiv.org/abs/1607.00653
- SNAP node2vec implementation: https://snap.stanford.edu/node2vec/

---

## 29. LINE (Large-scale Information Network Embedding)

**Summary.** LINE learns node embeddings by separately preserving first-order proximity (direct edges) and second-order proximity (shared neighbors), then concatenating the two. It scales to very large networks and supports both directed and weighted graphs via edge-sampling optimization.

**Income signal relevance.** The explicit separation of direct-tie vs. shared-neighbor signals is useful in phone graphs where shared contacts (family/neighborhood overlap) carry different income signal than direct contact; both proximities compose well with supervised income classifiers.

**Resources.**
- Tang et al., "LINE: Large-scale Information Network Embedding," WWW 2015: https://arxiv.org/abs/1503.03578

---

## 30. struc2vec

**Summary.** struc2vec embeds nodes by structural role rather than neighborhood — two nodes with similar degree sequences in their $k$-hop neighborhoods get similar embeddings even if they are far apart in the graph. It builds a multilayer context graph encoding structural distance and applies skip-gram.

**Income signal relevance.** Role-based embeddings capture "the peripheral kin-cluster node" as a structural type independent of location; useful when income correlates with structural role (bridges, peripherals, hubs) rather than with specific community membership.

**Resources.**
- Ribeiro, Saverese, Figueiredo, "struc2vec: Learning Node Representations from Structural Identity," KDD 2017: https://arxiv.org/abs/1704.03165

---

## 31. Metapath2Vec (for heterogeneous networks)

**Summary.** For heterogeneous networks (multiple node/edge types), metapath2vec performs random walks guided by user-specified metapaths (e.g., User–Cell–User) and trains skip-gram on the resulting sequences. Metapaths inject domain knowledge about which semantic patterns are meaningful.

**Income signal relevance.** CDR networks augmented with cell-tower, transaction, or geographic nodes are heterogeneous; metapaths such as User–Tower–User or User–Agent–User surface income-relevant structural relationships that homogeneous walks would wash out.

**Resources.**
- Dong, Chawla, Swami, "metapath2vec: Scalable Representation Learning for Heterogeneous Networks," KDD 2017: https://dl.acm.org/doi/10.1145/3097983.3098036

---

## 32. Role2Vec and RolX

**Summary.** Role2Vec and RolX (Henderson et al.) discover structural roles by non-negative matrix factorization of recursive feature matrices (degree, egonet features, and their aggregations). They produce soft role assignments per node, which compactly summarize structural position.

**Income signal relevance.** Role assignments cluster users into structurally similar types (e.g., "peripheral kin node," "mobile-money hub") whose prior income distributions can be learned and propagated to unlabeled users with similar role signatures.

**Resources.**
- Henderson et al., "RolX: Structural Role Extraction & Mining in Large Graphs," KDD 2012: https://www.cs.cmu.edu/~christos/PUBLICATIONS/kdd12-recursive-rolx.pdf
- Ahmed et al., "Role-Based Graph Embeddings," TKDE 2020: https://arxiv.org/abs/1802.02896

---

## 33. Random Walk with Restart (RWR) and Personalized PageRank distance

**Summary.** RWR is the stationary distribution of a walker who with probability $\alpha$ restarts at a seed node; it produces a seed-centric similarity score to every other node. Equivalent to PPR, it forms the basis of a broad class of proximity measures and is used for local community detection (e.g., Nibble, Andersen-Chung-Lang).

**Income signal relevance.** RWR scores from low-income seed users identify their most proximate unlabeled neighbors — a direct, interpretable, seed-based pseudo-labeling mechanism for income classification.

**Resources.**
- Tong, Faloutsos, Pan, "Fast Random Walk with Restart and Its Applications," ICDM 2006: https://www.cs.cmu.edu/~htong/pdf/ICDM06_tong.pdf
- Andersen, Chung, Lang, "Local graph partitioning using PageRank vectors," FOCS 2006: https://www.math.ucsd.edu/~fan/wp/localpartition.pdf

---

## 34. Commute Time / Hitting Time Distances

**Summary.** Hitting time $h(u,v)$ is the expected number of steps for a random walker starting at $u$ to reach $v$; commute time $C(u,v) = h(u,v) + h(v,u)$ is a symmetric metric related to the pseudoinverse of the Laplacian. These are principled walk-based distances but degrade on very large graphs (resistance distance collapses).

**Income signal relevance.** Commute-time distance to labeled low-income seeds provides a spectral-walk-based similarity feature complementary to raw shortest-path distance, particularly sensitive to multiple redundant paths (a strong-community signal).

**Resources.**
- Lovász, "Random Walks on Graphs: A Survey," 1993: https://www.cs.yale.edu/homes/spielman/462/lovasz-walks.pdf
- Fouss et al., "Random-Walk Computation of Similarities between Nodes of a Graph," IEEE TKDE 2007.

---

# Part VI — Temporal Network Methods

## 35. Temporal Motifs

**Summary.** A temporal motif is a small subgraph of edges ordered in time and occurring within a window $\delta$. Paranjape, Benson, Leskovec enumerate the 36 connected 3-edge temporal motifs on 2–3 nodes and count their frequencies; these counts summarize short-timescale interaction dynamics that static motifs cannot capture.

**Income signal relevance.** Rapid reciprocation patterns, short call-back chains, and broadcast-like temporal stars often correlate with specific economic roles (mobile-money transactions, labor coordination); low-income users show distinctive temporal motif distributions (often more broadcast, less reciprocated).

**Resources.**
- Paranjape, Benson, Leskovec, "Motifs in Temporal Networks," WSDM 2017: https://arxiv.org/abs/1612.09259

---

## 36. Burstiness and Inter-Event Time Distributions

**Summary.** Human communication is bursty: inter-event times follow heavy-tailed, non-Poisson distributions. The burstiness parameter $B = (\sigma - \mu)/(\sigma + \mu)$ of inter-event times lies in $[-1, 1]$ and distinguishes regular from bursty users. Karsai et al. showed burstiness slows diffusion; it also varies systematically with individual socioeconomic state.

**Income signal relevance.** Irregular, highly bursty calling patterns often indicate economic precarity (calls timed to airtime top-ups, episodic employment); burstiness per ego is a simple, powerful temporal feature.

**Resources.**
- Goh & Barabási, "Burstiness and memory in complex systems," EPL 2008: https://arxiv.org/abs/physics/0610233
- Karsai et al., "Small but slow world: How network topology and burstiness slow down spreading," PRE 2011: https://arxiv.org/abs/1006.2125

---

## 37. Temporal (Time-Respecting) Centrality

**Summary.** Classical centralities ignore edge timestamps; temporal versions (Kim-Anderson, Tang et al.) restrict paths to time-respecting sequences $t_1 \leq t_2 \leq \cdots$. Temporal betweenness, closeness, and reachability are defined analogously. They are often drastically different from their static counterparts.

**Income signal relevance.** A user's centrality under actual communication dynamics (rather than the collapsed static graph) more accurately reflects their real-time information access — a more faithful proxy for current socioeconomic position than static centralities alone.

**Resources.**
- Holme & Saramäki, "Temporal Networks," Physics Reports 2012: https://arxiv.org/abs/1108.1780
- Kim & Anderson, "Temporal node centrality in complex networks," PRE 2012: https://arxiv.org/abs/1108.1816

---

## 38. Higher-Order Network Representations

**Summary.** Higher-order networks (Scholtes, Rosvall) encode sequential dependencies in walks by representing nodes as length-$k$ histories rather than single entities, capturing non-Markovian flow patterns that standard graphs miss. They improve community detection and prediction when the order-1 Markov assumption is violated.

**Income signal relevance.** Call sequences often show strong non-Markovian structure (stable routines vs. disrupted patterns); higher-order models surface routine-vs-disruption distinctions that correlate with economic stability.

**Resources.**
- Scholtes, "When is a Network a Network? Multi-Order Graphical Model Selection in Pathways and Temporal Networks," KDD 2017: https://arxiv.org/abs/1702.05499
- Rosvall et al., "Memory in network flows and its effects on spreading dynamics and community detection," Nature Comms 2014: https://arxiv.org/abs/1305.4807

---

# Part VII — Information-Theoretic Measures

## 39. Contact Entropy (Shannon entropy of contact distribution)

**Summary.** For each user, compute the Shannon entropy $H(v) = -\sum_i p_i \log p_i$ of the distribution of calls/SMS across their contacts (probabilities normalized by call counts or durations). High entropy indicates even distribution across many contacts; low entropy indicates concentration on a few.

**Income signal relevance.** Eagle, Macy, Claxton (Science 2010) showed a strong positive correlation between contact diversity (entropy) and economic development at area level; at individual level, low contact entropy is a robust, interpretable marker of economic isolation and low income.

**Resources.**
- Eagle, Macy, Claxton, "Network Diversity and Economic Development," Science 2010: https://www.science.org/doi/10.1126/science.1186605
- bandicoot entropy features: https://bandicoot.mit.edu/docs/reference/generated/bandicoot.individual.entropy_of_contacts.html

---

## 40. Network Entropy and von Neumann Entropy

**Summary.** Von Neumann entropy of a graph treats the normalized Laplacian as a density matrix and computes $S(G) = -\text{tr}(\rho \log \rho)$. Other graph entropies include structural entropy (Li-Pan) and degree-distribution entropy. These summarize global complexity in a single scalar.

**Income signal relevance.** Ego-network von Neumann entropy captures multiscale neighborhood complexity beyond raw size; can be used as a compact feature distinguishing simple (kin-cluster) from complex (brokerage-rich) ego-networks.

**Resources.**
- Passerini & Severini, "The von Neumann entropy of networks," 2008: https://arxiv.org/abs/0812.2597
- Li & Pan, "Structural Information and Dynamical Complexity of Networks," IEEE IT 2016.

---

## 41. Minimum Description Length (MDL) Community Detection

**Summary.** MDL approaches (Peixoto's Bayesian SBM, Infomap's Map Equation) select community structure by minimizing total description length (data given model + model complexity). This provides a principled, overfitting-resistant answer to "how many communities?"

**Income signal relevance.** Robust community recovery is a prerequisite for homophily-based income features; MDL methods yield defensible community counts in CDR graphs where naive modularity over-partitions.

**Resources.**
- Peixoto, "Parsimonious module inference in large networks," PRL 2013: https://arxiv.org/abs/1212.4794
- Peixoto, "Nonparametric Bayesian inference of the microcanonical stochastic block model," PRE 2017: https://arxiv.org/abs/1610.02703

---

## 42. Mutual Information and Normalized Mutual Information (NMI)

**Summary.** NMI measures agreement between two partitions by comparing their joint entropy to their marginal entropies. Used extensively to evaluate community detection against ground truth, and also as a feature: how much does a user's community membership reduce uncertainty about auxiliary labels (geography, language, income proxies)?

**Income signal relevance.** If community labels carry high NMI with known income proxies in a labeled subsample, the community structure is a strong socioeconomic signal; NMI also supplies a formal selection criterion between candidate community-detection algorithms.

**Resources.**
- Danon et al., "Comparing community structure identification," J. Stat. Mech. 2005: https://arxiv.org/abs/cond-mat/0505245

---

# Part VIII — Link Prediction and Similarity

## 43. Common Neighbors, Jaccard, Adamic-Adar, Resource Allocation

**Summary.** These are the classical neighborhood-overlap heuristics for link prediction. Common neighbors $|\Gamma(u) \cap \Gamma(v)|$; Jaccard normalizes by union; Adamic-Adar weights rare shared neighbors more: $\sum_{w \in \Gamma(u) \cap \Gamma(v)} 1/\log|\Gamma(w)|$; Resource Allocation uses $1/|\Gamma(w)|$. They are cheap, interpretable, and strong baselines.

**Income signal relevance.** Aggregating these scores across a user's edges yields ego-level descriptors of neighborhood redundancy — high values indicate tightly clustered kin-style neighborhoods common among low-income users; low values suggest bridging.

**Resources.**
- Liben-Nowell & Kleinberg, "The Link Prediction Problem for Social Networks," 2003: https://www.cs.cornell.edu/home/kleinber/link-pred.pdf
- Lü & Zhou, "Link prediction in complex networks: A survey," 2011: https://arxiv.org/abs/1010.0725

---

## 44. SimRank

**Summary.** SimRank recursively defines similarity: two nodes are similar to the extent that their in-neighbors are similar. It converges to a fixed point analogous to PageRank but for pairs. Computationally expensive but produces globally-coherent similarity scores.

**Income signal relevance.** SimRank similarity to labeled low-income users surfaces structurally-analogous unlabeled users — a complement to walk-based embeddings with different inductive bias (recursive structural similarity rather than proximity).

**Resources.**
- Jeh & Widom, "SimRank: A Measure of Structural-Context Similarity," KDD 2002: https://dl.acm.org/doi/10.1145/775047.775126

---

# Part IX — Influence and Diffusion

## 45. Independent Cascade and Linear Threshold Models

**Summary.** IC and LT are canonical stochastic diffusion processes: IC activates neighbors independently with edge probabilities; LT activates when cumulative neighbor weight exceeds a per-node threshold. Kempe-Kleinberg-Tardos proved influence maximization is NP-hard but submodular, enabling $(1-1/e)$-approximation via greedy selection.

**Income signal relevance.** Simulated diffusion starting from labeled low-income seeds identifies most-susceptible unlabeled users; equivalently, diffusion susceptibility is a well-defined structural feature correlated with peripherality and homophily.

**Resources.**
- Kempe, Kleinberg, Tardos, "Maximizing the Spread of Influence through a Social Network," KDD 2003: https://www.cs.cornell.edu/home/kleinber/kdd03-inf.pdf

---

## 46. SIR / SIS Epidemic Models on Networks

**Summary.** Compartmental epidemic models (Susceptible-Infected-Recovered, Susceptible-Infected-Susceptible) on contact graphs characterize spreading thresholds, outbreak sizes, and per-node expected infection times. Mean-field, pair-approximation, and full stochastic simulations are available.

**Income signal relevance.** Expected infection time (or reach) under a calibrated SIR on the CDR graph measures a user's exposure to network-mediated information and shocks — a complementary centrality with well-understood statistical properties.

**Resources.**
- Pastor-Satorras et al., "Epidemic Processes in Complex Networks," RMP 2015: https://arxiv.org/abs/1408.2701

---

# Part X — Graph Descriptors

## 47. Graph-Level Descriptors: Spectral Density, NetSimile, NetLSD

**Summary.** NetSimile extracts aggregate moments of ego-network features across all nodes to produce fixed-size graph signatures; NetLSD computes the heat-kernel trace across time scales. Both yield vector representations of whole graphs (or ego-subgraphs) useful for comparison.

**Income signal relevance.** Applied to ego-subgraphs, these descriptors create fixed-dimensional vectors encoding multiscale structural signature of each user's neighborhood — ready to plug into standard classifiers for income prediction.

**Resources.**
- Berlingerio et al., "NetSimile: A Scalable Approach to Size-Independent Network Similarity," 2012: https://arxiv.org/abs/1209.2684
- Tsitsulin et al., "NetLSD: Hearing the Shape of a Graph," KDD 2018: https://arxiv.org/abs/1805.10712

---

# Part XI — Domain-Specific CDR Feature Engineering

## 48. Bandicoot Feature Suite

**Summary.** bandicoot (MIT Media Lab) is an open-source Python library that computes ~1,400 features from mobile phone metadata: contact entropy, percent nocturnal, balance of contacts, active days, response rate, radius of gyration, number of unique locations, and more. It operationalizes a decade of CDR-feature engineering in one library.

**Income signal relevance.** Bandicoot is effectively the reference implementation of CDR features shown to predict wealth in Blumenstock et al. 2015 and subsequent targeting-aid papers; its outputs are the standard feature floor on which graph-structural features must demonstrate incremental value.

**Resources.**
- bandicoot documentation: https://bandicoot.mit.edu/docs/
- de Montjoye et al., "bandicoot: a Python Toolbox for Mobile Phone Metadata," JMLR 2016: https://www.jmlr.org/papers/v17/15-593.html

---

## 49. Blumenstock-Style Wealth Prediction Features

**Summary.** Blumenstock, Cadamuro, and On (Science 2015) defined a feature set spanning individual behavior (call/SMS volume, timing, mobility from tower metadata) and network structure (degree, strength, contact entropy) to predict household wealth from CDR matched against a survey subset. Subsequent work (Aiken et al. 2022, Nature) extended this to explicitly target humanitarian aid.

**Income signal relevance.** This is the published baseline: any graph-structural additions to your CIDER pipeline should be benchmarked against these features; they also constitute a reasonable prior for which engineered features to start with.

**Resources.**
- Blumenstock, Cadamuro, On, *Science* 2015: https://www.science.org/doi/10.1126/science.aac4420
- Aiken, Bellue, Karlan, Udry, Blumenstock, "Machine learning and phone data can improve targeting of humanitarian aid," *Nature* 2022: https://www.nature.com/articles/s41586-022-04484-9
- Joshua Blumenstock research page: https://www.jblumenstock.com/research

---

## 50. Mobility-Derived Graph Features (Radius of Gyration, Entropy of Locations)

**Summary.** Tower-level call records implicitly define a mobility trace; the radius of gyration, entropy of visited cells, and number of unique locations summarize mobility. These compose with the call graph when users are projected into a bipartite user–tower network, or when tower co-location defines auxiliary edges.

**Income signal relevance.** Constrained mobility (small radius, low location entropy) is a robust economic-precarity signal; integrating mobility with the call graph via a bipartite user–tower projection produces a richer heterogeneous structure whose metapath-based embeddings surface income-relevant spatial clustering.

**Resources.**
- González, Hidalgo, Barabási, "Understanding individual human mobility patterns," Nature 2008: https://www.nature.com/articles/nature06958
- Song et al., "Limits of Predictability in Human Mobility," Science 2010: https://www.science.org/doi/10.1126/science.1177170

---

## 51. Call-Detail-Record Reciprocity and Response-Time Features

**Summary.** Beyond simple reciprocity, one can compute response time distributions (time to return call/SMS), conversation-length distributions, and call-vs-SMS ratios. These fine-grained behavioral features capture tie intensity and communication economy.

**Income signal relevance.** Airtime-constrained users often show shifted response-time distributions (longer delays, more SMS than voice) and asymmetric reciprocity; these are direct economic-constraint signals not captured by pure topology.

**Resources.**
- Onnela et al., PNAS 2007 (linked above).
- bandicoot reference features: https://bandicoot.mit.edu/docs/reference/

---

## 52. Geographic / Spatial Auxiliary Graph Construction

**Summary.** CDR can be enriched by linking users to spatial embeddings derived from satellite imagery or administrative boundaries — producing a multimodal graph where user–tower, tower–region, and region–region edges coexist. Metapath-based walk methods or heterogeneous node embeddings over this structure fuse communication behavior with geospatial context.

**Income signal relevance.** Geographic features from satellite imagery (already part of the CIDER pipeline) provide strong priors on area-level income; integrating them via the graph as typed neighbors lets the model combine individual call-graph signal with geographic prior — the canonical Blumenstock-lab multimodal setup.

**Resources.**
- Jean et al., "Combining satellite imagery and machine learning to predict poverty," Science 2016: https://www.science.org/doi/10.1126/science.aaf7894
- Chi et al., "Micro-estimates of wealth for all low- and middle-income countries," PNAS 2022: https://www.pnas.org/doi/10.1073/pnas.2113658119

---

# Synthesis

A coherent low-income-detection feature engineering pipeline on a CDR graph should layer signals at three structural scales before any downstream classifier is fit. At the **node level**, the Blumenstock-style behavioral feature vector (via bandicoot or a custom equivalent) provides the proven baseline: contact entropy, call volume, response rate, nocturnality, and reciprocity. Layered on top of this, classical graph-theoretic features — degree and weighted strength, PageRank, Katz centrality, k-core coreness, local clustering coefficient, and Burt's network constraint — operationalize the theoretical mechanisms (social capital, brokerage, peripherality) that most directly tie network position to economic outcomes. Structural-hole measures in particular are not interchangeable with raw degree: constraint targets the exact social-capital gradient that drives the income effect, and it is worth computing even if it is later found to add little beyond degree, because the null result itself is interpretable. Temporal node-level signals — burstiness, temporal centrality, and higher-order regularity metrics — extend this set to capture the economic-precarity dimension embedded in call timing patterns.

At the **community level**, run Leiden (or a degree-corrected SBM for probabilistic block memberships) and Infomap in parallel; the two will agree on coarse geographic-socioeconomic clusters and diverge on flow-based vs. density-based partitions, which is itself informative. Per-user, produce: community ID (categorical), ego-network homophily scores over proxy income features (assortativity over degree, recharge amount, handset model), cross-community edge fraction (brokerage), and community-level aggregates (mean/variance of centralities within the community). Label propagation from a small labeled low-income subset through the community structure provides soft pseudo-labels for downstream use under homophily assumptions. Infomap's information-theoretic framing pairs naturally with Shannon contact entropy as a per-node scalar — when both independently produce aligned rankings, confidence in the income signal is higher.

At the **representation level**, walk-based and spectral embeddings — node2vec (tuned toward DFS for homophily capture), Laplacian eigenmaps, and metapath2vec over the heterogeneous user–tower–region graph — produce continuous node representations that encode multi-hop neighborhood context without requiring any labeled data. These embeddings are valuable both as features directly and as a diagnostic tool: clusters visible in the embedding space that align with auxiliary proxies (handset tier, cell-tower area poverty index, recharge amounts) validate that the graph carries genuine socioeconomic signal. NetSimile or NetLSD descriptors of ego-subgraphs provide fixed-size structural fingerprints complementing the walk-based representations. Together these layers — behavioral scalars, topological features, community assignments, and unsupervised structural embeddings — constitute a complete, training-free feature representation of each user's network position; the choice of downstream classifier (random forest, gradient boosting, linear model with LASSO) is then a separate decision that operates on this feature matrix, and the fairness analysis across geography, gender, and user-age cohorts belongs to that evaluation stage rather than to the feature construction described here.
