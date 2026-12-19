# Evaluation Protocol

We evaluate three retrieval tasks on both the ID and OOD sets. ID and OOD status is relative to $\mathcal D^{\text{(train)}}$ for validation and $\mathcal D^{\text{(trainval)}}$ for test.

| Task | Query | Relevant gallery items |
| --- | --- | --- |
| Image-to-text (I2T) | Image | The text prompt for its class |
| Image-to-image (I2I) | Image | All other images of its class |
| Text-to-image (T2I) | Class prompt | All images of that class |

Following the prompt format used by [Stevens et al. (2024)](https://openaccess.thecvf.com/content/CVPR2024/papers/Stevens_BioCLIP_A_Vision_Foundation_Model_for_the_Tree_of_Life_CVPR_2024_paper.pdf) in BioCLIP, we represent each class in the evaluation set with a single text prompt of the form "a photo of \<scientific name\>". For each query, gallery items are ranked by decreasing cosine similarity to the query.

Note: For I2I, self-matches are excluded. Images without another same-class image in the gallery are excluded as queries but remain gallery candidates for other queries.

## Evaluation regimes

ID and OOD queries are scored separately in both regimes. The regimes differ in which gallery candidates a query can retrieve and how query scores are aggregated.

| Regime | Gallery | Aggregation within each query set |
| --- | --- | --- |
| **Standard** | ID/OOD queries search their respective galleries. | Average over eligible queries, giving each query equal weight. |
| **Generalized zero-shot learning (GZSL)** | ID/OOD queries search a joint gallery formed by the union of the ID and OOD galleries. | Average over eligible queries within each class, then average over the resulting per-class scores (macro-averaging). |


## Mean average precision

Average precision (AP) is computed per query as the mean precision at the ranks of all relevant gallery items. Mean average precision (mAP) is obtained by aggregating AP according to the averaging convention of the evaluation regime.

Each regime yields six primitive mAP scores, one for each combination of query set and retrieval task. We compute the following composite scores using harmonic means and define the harmonic mean to be zero if any input is zero.

| Composite     | Scores combined                                              |
| ------------- | ------------------------------------------------------------ |
| ID, OOD       | I2T, I2I and T2I mAP within each set                         |
| I2T, I2I, T2I | ID and OOD mAP for each task                                 |
| Global        | ID and OOD composites, equivalently all six primitive scores |

Inspired by [Xian et al. (2017)](https://openaccess.thecvf.com/content_cvpr_2017/papers/Xian_Zero-Shot_Learning_-_CVPR_2017_paper.pdf), who employ the harmonic mean of seen- and unseen-class accuracies in their GZSL protocol, we extend this principle so that the metric reflects both the magnitude and balance of performance across evaluation sets and retrieval tasks.

$M$ denotes the global mAP composite under Standard evaluation and is used as the selection criterion throughout the ablation protocol.

## I2T Top-1 accuracy

We use the class of the highest-ranked text prompt as the predicted image label, following [Radford et al. (2021)](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf#page=2). I2T Top-1 accuracy is equivalent to image classification accuracy over the candidate classes, facilitating comparison with vision-only classifiers.

In each regime, we report ID accuracy $A_{\mathrm{ID}}$, OOD accuracy $A_{\mathrm{OOD}}$, and their harmonic mean $A$. Under the GZSL regime, $A$ corresponds exactly to the GZSL evaluation metric used by Xian et al. (2017, Eq. 16).

## N-shot tracking

To characterize performance across the long-tailed class distribution, ID queries are grouped by the number of training examples $n_c$ belonging to their class $c$, where $n_c$ is computed from $\mathcal D^{\text{(train)}}$ for validation and from $\mathcal D^{\text{(trainval)}}$ for test. The following buckets are used:

| Bucket      | Examples per class   |
| ----------- | -------------------- |
| Few-shot    | $1 \le n_c \le 20$   |
| Medium-shot | $21 \le n_c \le 100$ |
| Many-shot   | $n_c \ge 101$        |

N-shot grouping applies only to the aggregation of ID query scores. Each query retains its ranking against the full gallery of its evaluation regime.

For each bucket, we report I2T Top-1 accuracy and composite mAP, the latter computed as the harmonic mean of the bucket's I2T, I2I, and T2I mAP scores.

If every class represented in a bucket has only one image in the evaluation gallery, self-match exclusion leaves no eligible I2I queries. In this case, I2I mAP is undefined, and the composite is computed over I2T and T2I alone.
