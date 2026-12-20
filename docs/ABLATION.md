# Ablation Protocol

This protocol assesses the performance of each method under independently tuned training conditions.

For each dataset, hyperparameter optimization and checkpoint selection are performed separately for each ablation arm using validation performance, followed by retraining on the combined training and validation sets and evaluation on the held-out test sets.

**Given**\
• Ablation arms $a \in \mathcal{A}$\
• Per-arm hyperparameters $p \in \mathcal{P}_a$, each with a set of candidate values $\mathcal{V}_{a,p}$\
• Per-arm hyperparameter search space $\mathcal{V}_a = \prod_{p \in \mathcal{P}_a} \mathcal{V}_{a,p}$\
• Pairwise disjoint seed sets $S_1$, $S_2$, and $S_3$ for screening, refinement, and trainval, respectively, with $\lvert S_3\rvert = \lvert S_1 \cup S_2\rvert$. All arms share the same three seed sets.\
• Number of regularly spaced training checkpoints $T$, including the final checkpoint\
• Set of candidate checkpoint indices $\mathcal{T} = \lbrace 0, \ldots, T \rbrace$, where $t=0$ corresponds to the pretrained base model prior to fine-tuning\
• Train, validation, and test data $\mathcal{D}^{\text{(train)}}$, $\mathcal{D}^{\text{(val)}} = \lbrace \mathcal{D}^{\text{(val, OOD)}}, \mathcal{D}^{\text{(val, ID)}} \rbrace$, $\mathcal{D}^{\text{(test)}} = \lbrace \mathcal{D}^{\text{(test, OOD)}}, \mathcal{D}^{\text{(test, ID)}} \rbrace$

## Screening

For each ablation arm $a \in \mathcal{A}$, hyperparameter configuration $\mathbf{v} \in \mathcal{V}_a$, and seed $s \in S_1$, the pretrained base model is fine-tuned on $\mathcal{D}^{\text{(train)}}$. Evaluation is performed on $\mathcal{D}^{\text{(val)}}$ at every checkpoint $t \in \mathcal{T}$ to obtain validation scores $M^{\text{(val)}}_{a,\mathbf{v},s,t}$.

**Hyperparameter selection**\
For each ablation arm, select the hyperparameter configuration that achieves the highest mean validation score across screening seeds at any checkpoint:

$$
\mathbf{v}_a^* =
\underset{\mathbf{v} \in \mathcal{V}_a}{\operatorname{argmax}}
\ \underset{t \in \mathcal{T}}{\max}
\ \underset{s \in S_1}{\operatorname{mean}}
\ M^{\text{(val)}}_{a,\mathbf{v},s,t}
$$

The selected hyperparameter configuration $\mathbf{v}_a^*$ for each arm is promoted to the refinement phase.

## Refinement

Additional trials are performed to obtain a more reliable estimate of the optimal checkpoint.

For each ablation arm $a \in \mathcal{A}$ and seed $s \in S_2$, the training and evaluation procedure from screening is repeated with hyperparameter configuration $\mathbf{v}_a^*$, yielding validation scores $M^{\text{(val)}}_{a,\mathbf{v}_a^*,s,t}$.


**Checkpoint selection**\
For each ablation arm, select the checkpoint that achieves the highest mean validation score across all screening and refinement seeds under its selected hyperparameter configuration:

$$
t_a^* =
\underset{t \in \mathcal{T}}{\operatorname{argmax}}
\ \underset{s \in S_1 \cup S_2}{\operatorname{mean}}
\ M^{\text{(val)}}_{a,\mathbf{v}_a^*,s,t}
$$

The selected hyperparameter configuration $\mathbf{v}_a^*$ and checkpoint index $t_a^*$ for each arm are promoted to the trainval phase.

## TrainVal

The training and validation sets are merged to form the trainval set:

$$
\mathcal{D}^{\text{(trainval)}} =
\mathcal{D}^{\text{(train)}} \cup
\mathcal{D}^{\text{(val, OOD)}} \cup
\mathcal{D}^{\text{(val, ID)}}
$$

The learning rate schedule retains its original functional form and epoch horizon, increasing its duration in optimizer steps by a factor of approximately $\frac{\left\lvert\mathcal{D}^{\text{(trainval)}}\right\rvert}{\left\lvert\mathcal{D}^{\text{(train)}}\right\rvert}$ (at fixed batch size).

**Assumption:** The estimated optimal fraction of the training schedule $\frac{t_a^*}{T}$ transfers from $\mathcal{D}^{\text{(train)}}$ to $\mathcal{D}^{\text{(trainval)}}$.

For each ablation arm $a \in \mathcal{A}$ and seed $s \in S_3$, the pretrained base model is fine-tuned on $\mathcal{D}^{\text{(trainval)}}$ using the selected hyperparameter configuration $\mathbf{v}_a^*$. Training is truncated at the selected checkpoint index $t_a^*$, and the model $\theta_{a,s}$ is saved. No evaluations are performed during training.

## Test

For each ablation arm $a \in \mathcal{A}$ and seed $s \in S_3$, the saved model $\theta_{a,s}$ is evaluated on $\mathcal{D}^{\text{(test)}}$ to obtain all evaluation metrics.

We report the mean ± sample standard deviation of each evaluation metric across seeds $s \in S_3$ for each ablation arm.