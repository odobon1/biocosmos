# Hierarchical Targets

Let $\mathcal{C}$ denote the set of all classes, with each class $c\in\mathcal{C}$ corresponding to a leaf node of a rooted tree $T$. Let $d_T(v)$ denote the depth of node $v$, computed as the sum of branch lengths from the root to $v$, and $\operatorname{MRCA}(c_a,c_b)$ denote the most recent common ancestor of classes $c_a,c_b$.

We define the leaf depth, shared ancestral depth, and patristic distance, respectively, as:

- $h_a = d_T(c_a)$
- $h_{ab} = d_T(\operatorname{MRCA}(c_a,c_b))$
- $D_{ab} = h_a + h_b - 2h_{ab}$

For phylogenetic and taxonomic hierarchies, these quantities are obtained as follows:

## Phylogenetic Hierarchy

Node depths are obtained from the phylogeny's Brownian-motion variance-covariance matrix $C$, where $C_{aa}$ denotes the root-to-tip distance of class $c_a$ and $C_{ab}$ the root-to-MRCA distance of classes $c_a,c_b$:

- $h_a = C_{aa}$
- $h_{ab} = C_{ab}$
- $D_{ab} = C_{aa} + C_{bb} - 2\,C_{ab}$

## Taxonomic Hierarchy

The taxonomy is represented as a rooted tree spanning $R$ ranks with unit-length branches, where $r_{ab}\in\{0,\ldots,R\}$ denotes the number of ranks from the first differing rank onward, with $r_{ab}=0$ when $c_a=c_b$:

- $h_a = R$
- $h_{ab} = R - r_{ab}$
- $D_{ab} = 2\,r_{ab}$

## Hierarchical Affinity Kernels

Hierarchical affinity kernels map tree-derived distances and depths to continuous similarity targets $Y^H_{ab}\in[0,1]$.

### Brownian Motion (BM) Kernel

The Brownian motion kernel measures shared ancestral depth normalized by the geometric mean of the individual leaf depths:

$$
Y^H_{ab} = \frac{h_{ab}}{\sqrt{h_a h_b}}
$$

### Exponential Kernels: Ornstein–Uhlenbeck (OU) and Laplace

The OU and Laplace kernels apply exponential decay to the patristic distance and its square root, respectively. We define the kernel-specific distance as

$$
D^{(k)}_{ab} =
\begin{cases}
D_{ab}, & k=\text{OU} \\
\sqrt{D_{ab}}, & k=\text{Laplace}
\end{cases}
$$

Both kernels take the form

$$
Y^H_{ab} =
\exp\left(-\beta\frac{D^{(k)}_{ab}}{\mu^{(k)}_B}\right)
$$

where $\beta>0$ is a tunable sharpness parameter controlling the rate at which affinity decays with hierarchical distance.

For each kernel, distances are normalized by their expected value under the training batch sampling distribution to promote consistency in the effect of $\beta$ across datasets:

$$
\mu^{(k)}_B =
\frac{
    \displaystyle\sum_{c_i\in\mathcal{C}_{\text{train}}}
    \sum_{c_j\in\mathcal{C}_{\text{train}}}
    \operatorname{EPF}_B(c_i,c_j)\,D^{(k)}_{ij}
}{
    \displaystyle\sum_{c_i\in\mathcal{C}_{\text{train}}}
    \sum_{c_j\in\mathcal{C}_{\text{train}}}
    \operatorname{EPF}_B(c_i,c_j)
}
$$

where $\mathcal{C}_{\text{train}}\subseteq\mathcal{C}$ denotes the set of classes in the training partition and $\operatorname{EPF}_B(c_i,c_j)$ denotes the expected pair frequency of classes $c_i,c_j$ under batch size $B$.

Note: as $\beta\rightarrow\infty$, $Y^H_{ab}\rightarrow$ multi-positive targets.

# Learnable params excluded from weight decay

**CLIP + SigLIP**

- Vision positional embeddings
- Text positional embeddings
- Layer biases (attention, MLPs, convolutions, projections, pooling, etc.)
- Normalization affine parameters
- Logit-scale
- Text vocab embeddings (configurable)

**CLIP-specific**

- Vision CLS-token embedding

**SigLIP-specific**
* Vision pooling query (configurable)

**BCE-specific**
* Logit-bias
