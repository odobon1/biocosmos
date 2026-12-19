# Split Generation Protocol

**Overall motivation:**\
We want to produce a split such that:\
• ID eval sets are stratified by class (species)\
• OOD eval sets are stratified by superclass (genus)\
• we fully utilize the richness of the dataset in training and evaluation

**Motivation for sparse stratified sampler** ~ sklearn requires the dataset to satisfy:\
• $n_h \ge 2 \quad \forall h \in \mathcal H$\
• $d \ge \left\lvert \mathcal H \right\rvert$\
• $\left\lvert U \right\rvert - d \ge \left\lvert \mathcal H \right\rvert$\
where $U$ is the pool of sampling units, $d$ is the number of units to draw, $\mathcal H$ is the set of strata, and $n_h$ is the number of units in stratum $h$.

Standard sklearn stratified sampler is incompatible with the desired split, main challenges:\
1\. $d \lt \left\lvert \mathcal H \right\rvert$ for OOD sampling\
2\. multitudes of 1-unit strata\
3\. sklearn tends to starve small strata even on inputs it does accept

**Given**\
1\. Full source example pool set $\mathcal{E}$\
2\. Set of class labels $\mathcal C$\
3\. Set of superclass labels $\mathcal S$\
4\. Example-to-class label map $y:\mathcal{E}\to\mathcal C$\
5\. Class-to-superclass label map $\pi:\mathcal C\to\mathcal S$

$y(e)$ gives the class of example $e$ and $\pi(c)$ gives the superclass of class $c$.

The full example source pool $\mathcal{E}$, label sets $\mathcal C,\mathcal S$, and maps $y,\pi$ are fixed, globally available metadata.

**Config**\
• $f$: Target per-set allocation fraction, chosen so that each ID set receives at most half of its eligible source pool: $d_{\mathrm{ID}} \le \left\lfloor \frac{\left\lvert E_{\gt1} \right\rvert}{2} \right\rfloor$.\
• $\tau$: Absolute tolerance in the OOD example fraction, chosen to admit a variety of distinct class selections from the current source pool at each OOD allocation.

Both $f$ and $\tau$ are configured per dataset. For CUB, the predefined ID test allocation reduces the number of examples remaining per class, while example fractions are measured relative to the original dataset size $N_0$. Because class sizes are nearly equal, different selections of $d_{\mathrm{OOD}}$ classes yield similar example fractions, leaving little scope for resampling to bring the fraction close to the target $f$. We therefore set $\tau=1$ for CUB's OOD validation allocation, disabling the tolerance check and accepting the first draw.

**Computed at init and globally available:**\
Target number of classes per OOD set $d_{\mathrm{OOD}}=\left\lfloor f\left\lvert\mathcal C\right\rvert\right\rceil$\
Target number of examples per ID set $d_{\mathrm{ID}}=\left\lfloor f\left\lvert\mathcal{E}\right\rvert\right\rceil$\
Original example count $N_0=\left\lvert\mathcal{E}\right\rvert$

$\lfloor\cdot\rceil$ denotes rounding to the nearest integer.

## Algorithm 1: Dataset split construction

The split-generation procedure partitions the source example pool $\mathcal{E}$ into 5 disjoint subsets: the training set $\mathcal{D}^{\text{(train)}}$ and the $\lbrace\mathrm{test}, \mathrm{val}\rbrace\times\lbrace\mathrm{OOD}, \mathrm{ID}\rbrace$ sets $\mathcal{D}^{\text{(test, OOD)}}, \mathcal{D}^{\text{(test, ID)}}, \mathcal{D}^{\text{(val, OOD)}}, \mathcal{D}^{\text{(val, ID)}}$.

Eval set allocations are performed in the order: OOD test → ID test → OOD val → ID val. Each of the four stages targets fraction $f$ of the full dataset. At each stage, the source pool is partitioned into a retained pool and an allocated set. The retained pool from one stage becomes the source pool for the next. The final retained pool forms the training set. Note: ID/OOD status for test is defined relative to the trainval set $\mathcal{D}^{\text{(train)}} \cup \mathcal{D}^{\text{(val, ID)}}\cup \mathcal{D}^{\text{(val, OOD)}}$ and ID/OOD status for validation is defined relative to the training set $\mathcal{D}^{\text{(train)}}$.

For CUB, we use the predefined test sets and initialize $R_2\leftarrow\mathcal E\setminus(\mathcal{D}^{\text{(test, OOD)}}\cup \mathcal{D}^{\text{(test, ID)}})$, then execute only the two validation allocations.

**Input:**\
1\. Initial source pool $\mathcal{E}$

**Notation:**\
• $R_i$: set of examples carried forward after stage $i$

$\mathcal{D}^{\text{(test, OOD)}}, R_1 \leftarrow \text{split\textunderscore ood}(\mathcal{E})$\
$\mathcal{D}^{\text{(test, ID)}}, R_2 \leftarrow \text{split\textunderscore id}(R_1)$\
$\mathcal{D}^{\text{(val, OOD)}}, R_3 \leftarrow \text{split\textunderscore ood}(R_2)$\
$\mathcal{D}^{\text{(val, ID)}}, \mathcal{D}^{\text{(train)}} \leftarrow \text{split\textunderscore id}(R_3)$

**return** $\mathcal{D}^{\text{(train)}}, \mathcal{D}^{\text{(test, OOD)}}, \mathcal{D}^{\text{(test, ID)}}, \mathcal{D}^{\text{(val, OOD)}}, \mathcal{D}^{\text{(val, ID)}}$

## Algorithm 2: OOD set allocation (`split_ood`)

Draw $d_{\mathrm{OOD}}$ classes, stratified by superclass, and allocate all their examples remaining in $E$. Reseed and repeat until the allocated example fraction is within $\tau$ of the target fraction $f$.

**Input:**\
1\. Source example pool $E$

**Init:**\
$\mathcal C_E\leftarrow\lbrace y(e):e\in E\rbrace$

**repeat**\
$\quad \mathcal C_A,\text{\textunderscore}\leftarrow\mathrm{split}(\mathcal C_E,\pi,d_{\mathrm{OOD}})$\
$\quad A\leftarrow\lbrace e\in E:y(e)\in\mathcal C_A\rbrace$\
**until** $\left\lvert\frac{\left\lvert A\right\rvert}{N_0}-f\right\rvert\le\tau$

$R\leftarrow E\setminus A$\
**return** $A,R$

## Algorithm 3: ID set allocation (`split_id`)

Draw $d_{\mathrm{ID}}$ examples, stratified by class, excluding examples from singleton classes in the current source pool (sampling them would effectively render the classes OOD). Given the bound on $f$ (see Config), every class in $E$ keeps at least one example in $R$.

**Input:**\
1\. Source example pool $E$

**Init:**\
$\mathcal C_E\leftarrow\lbrace y(e):e\in E\rbrace$\
$E_c\leftarrow\lbrace e\in E:y(e)=c\rbrace \quad \forall c\in\mathcal C_E$\
$E_{\gt1}\leftarrow\lbrace e\in E:\left\lvert E_{y(e)}\right\rvert\ge2\rbrace$

$A,\text{\textunderscore}\leftarrow\mathrm{split}(E_{\gt1},y,d_{\mathrm{ID}})$

$R\leftarrow E\setminus A$\
**return** $A,R$

## Algorithm 4: Stratified unit sampling (`split`)

Provides a generalized interface for sampling units from strata.

| Allocation | Strata | Units |
| ---------- | ------ | ----- |
| OOD | Superclasses (Genera) | Classes (Species) |
| ID | Classes (Species) | Examples |

For ID, strata are classes and units are examples. For OOD, strata are superclasses and units are classes.

Sampling consists of two stages:\
1\. Sparse stratified sampling\
2\. Standard stratified sampling (sklearn)

The sparse phase processes strata in ascending order of size, grouped into buckets $B_k$. Each processed stratum contributes zero or one unit. Once the smallest remaining stratum has proportional allocation of at least one unit ($k\frac{d_r}{\left\lvert U_r\right\rvert}\ge1$), the remaining allocation is performed using standard stratified sampling.

**Input:**\
1\. Unit pool $U$\
2\. Unit-to-stratum label map $\ell$\
3\. Target unit allocation count $d$

**Notation:**\
• $\mathcal H=\lbrace\ell(u):u\in U\rbrace$: strata in $U$\
• $U_h=\lbrace u\in U:\ell(u)=h\rbrace$: units in stratum $h$\
• $n_h=\left\lvert U_h\right\rvert$: number of units in stratum $h$\
• $U_r$: remaining units not yet processed\
• $\mathcal H_r$: remaining strata not yet processed\
• $d_r$: number of remaining units to allocate\
• $B_k$: strata of size $k$ in $U$\
• $J_k$: strata selected from $B_k$, each contributing one unit

$\mathrm{Sample}(Q,m)$: subset of $Q$ of size $m$, uniformly sampled without replacement\
$\mathrm{StratSample}(Q,\ell,m)$: standard sklearn stratified selection of $m$ units from $Q$ using labels $\ell(u)$

We define $\mathrm{Sample}(Q,0)=\varnothing$ and $\mathrm{StratSample}(Q,\ell,0)=\varnothing$.

**Init:**\
$A\leftarrow\varnothing,\quad \mathcal H_r\leftarrow\mathcal H,\quad d_r\leftarrow d,\quad U_r\leftarrow U$

**while** $d_r\gt0$ **do**\
$\quad k\leftarrow\min\limits_{h\in\mathcal H_r}n_h$\
$\quad$ **if** $k\frac{d_r}{\left\lvert U_r\right\rvert}\ge1$ **then break**\
$\quad B_k\leftarrow\lbrace h\in\mathcal H_r:n_h=k\rbrace$\
$\quad d_k\leftarrow\left\lfloor k\left\lvert B_k\right\rvert\frac{d_r}{\left\lvert U_r\right\rvert}\right\rceil$\
$\quad J_k\leftarrow\mathrm{Sample}(B_k,d_k)$\
$\quad A\leftarrow A\cup\bigcup_{h\in J_k}\mathrm{Sample}(U_h,1)$\
$\quad \mathcal H_r\leftarrow\mathcal H_r\setminus B_k$\
$\quad U_r\leftarrow\lbrace u\in U_r:\ell(u)\notin B_k\rbrace,\quad d_r\leftarrow d_r-d_k$\
**end while**

$A\leftarrow A\cup\mathrm{StratSample}(U_r,\ell,d_r)$

$R\leftarrow U\setminus A$\
**return** $A,R$
