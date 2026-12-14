# Exercise 04 — When Should We Use Stochastic Gradient Descent, and How Does It Differ from Gradient Descent?

## 1. Introduction

Gradient-based optimization is used to fit model parameters by minimizing an objective (loss) function. In supervised learning, a common empirical objective is

\[
J(\theta)=\frac{1}{N}\sum_{i=1}^{N}\ell_i(\theta),
\]

where \(N\) is the number of training observations, \(\theta\) denotes the model parameters, and \(\ell_i\) is the loss for observation \(i\).

The key difference between batch Gradient Descent (GD) and Stochastic Gradient Descent (SGD) is **how much of the training data is used to estimate the gradient before parameters are updated**. Batch GD uses all \(N\) observations for every update. Classical SGD uses one randomly selected observation. Mini-batch SGD uses a small subset and is the most common choice in modern deep-learning training (Tian et al., 2023).

## 2. Mathematical formulation

### 2.1 Batch Gradient Descent (full-batch GD)

At iteration \(t\), batch GD computes the exact empirical gradient:

\[
g_t=\nabla J(\theta_t)=\frac{1}{N}\sum_{i=1}^{N}\nabla_\theta \ell_i(\theta_t)
\]

and updates all parameters once:

\[
\theta_{t+1}=\theta_t-\eta g_t,
\]

where \(\eta\) is the learning rate.

Because every training example contributes to each update, the direction is generally less noisy. However, calculating the gradient requires processing the full dataset at every iteration. This can be expensive for large datasets and may be impractical when the complete dataset cannot fit in memory (Tian et al., 2023; Bottou et al., 2018).

### 2.2 Stochastic Gradient Descent (single-example SGD)

SGD samples one training example \(i_t\) and estimates the gradient from that example:

\[
g_t=\nabla_\theta \ell_{i_t}(\theta_t)
\]

\[
\theta_{t+1}=\theta_t-\eta_t g_t.
\]

For uniformly sampled examples, this is an unbiased estimate of the full empirical gradient:

\[
\mathbb{E}[g_t\mid\theta_t]=\nabla J(\theta_t).
\]

The estimate has higher variance than the full gradient, so the loss and parameter trajectory may fluctuate. In exchange, each update is relatively cheap and can be made without evaluating the whole dataset (Tian et al., 2023; Bottou et al., 2018).

### 2.3 Mini-batch SGD

Mini-batch SGD samples a set \(B_t\) of \(b\) examples:

\[
g_t=\frac{1}{b}\sum_{i\in B_t}\nabla_\theta\ell_i(\theta_t),
\qquad
\theta_{t+1}=\theta_t-\eta_t g_t.
\]

It lies between the two extremes:

- \(b=1\): single-example SGD.
- \(1<b<N\): mini-batch SGD.
- \(b=N\): full-batch GD.

Averaging gradients across a mini-batch usually reduces the variance compared with a single-example estimate, while retaining more frequent and less expensive updates than full-batch GD. Mini-batches also allow efficient parallel computation on GPUs (Tian et al., 2023).

## 3. Main differences

| Feature | Batch GD | Single-example SGD | Mini-batch SGD |
|---|---|---|---|
| Samples used per update | All \(N\) | One | \(b\) samples |
| Gradient estimate | Full empirical gradient | Noisy estimate | Averaged estimate |
| Update frequency | Once per full pass | After each example | After each mini-batch |
| Cost of one update | High for large \(N\) | Low | Intermediate |
| Memory demand | Can be high | Low | Adjustable |
| Trajectory | Usually smoother | Noisier | Usually intermediate |
| Parallel hardware use | Possible, but large full batch may be costly | Less efficient vectorization | Often efficient |
| Typical use | Small datasets or deterministic optimization | Online/incremental learning and simple stochastic settings | Most common practical deep-learning training setup |

**Important distinction:** Comparing the number of iterations alone can be misleading. One full-batch iteration processes \(N\) examples, while one SGD iteration processes one example. A fair comparison should also consider examples processed, epochs, wall-clock time, hardware utilization, and final validation performance (Bottou et al., 2018).

## 4. When should we use SGD?

SGD or, more commonly, mini-batch SGD is a strong choice in the following situations.

### 4.1 Large training datasets

When \(N\) is very large, computing the full gradient at every update can be expensive. A stochastic estimate allows parameters to be updated using only a small part of the data. This is particularly useful when training deep neural networks on large image, text, audio, or other high-volume datasets.

### 4.2 Limited memory

If loading or processing the full dataset at once is impractical, mini-batches allow training to proceed in manageable portions. Batch size can be adjusted to available CPU/GPU memory.

### 4.3 Online or streaming learning

When observations arrive over time, waiting for the complete dataset is not necessary. SGD can update model parameters as new observations become available. This makes it useful for incremental learning settings, provided the data stream and learning-rate strategy are handled appropriately.

### 4.4 Frequent parameter updates are useful

SGD updates parameters more frequently than full-batch GD when measured per pass through the data. Early updates can begin before all training examples have been processed in that epoch. This can be useful in large-scale learning, although it does not guarantee faster convergence in every problem.

### 4.5 Deep-learning workloads and accelerator hardware

Mini-batch SGD is widely used because a batch provides enough parallel work for GPUs while avoiding the cost of processing the entire dataset for every update. Batch size should be selected empirically according to memory, throughput, optimization stability, and validation performance.

## 5. When might full-batch GD be preferable?

Full-batch GD can be appropriate when:

- The dataset is small enough that full-gradient computation is inexpensive.
- A stable, deterministic gradient direction is important for analysis or debugging.
- The objective is being optimized in a setting where full-gradient evaluations are affordable.
- The cost of frequent noisy updates outweighs their benefits.

Full-batch GD is not automatically more accurate in terms of final generalization, and SGD is not automatically faster in wall-clock time. The best method depends on dataset size, objective properties, implementation, hardware, learning rate, and stopping criterion.

## 6. Advantages and limitations

### Batch GD

**Advantages**
- Uses all training examples to calculate each gradient.
- Produces a deterministic gradient for a fixed dataset and parameter vector.
- Often gives a smoother optimization trajectory.

**Limitations**
- Each update can be expensive on large datasets.
- Full-dataset processing can require substantial memory or data movement.
- Updates occur only after the full gradient has been calculated.

### SGD

**Advantages**
- Low computational cost per update.
- Low memory requirement per update.
- Naturally supports online and incremental learning.
- Stochasticity can help the optimization process move through some non-convex landscapes, although it does not guarantee escape from every saddle point or local minimum.

**Limitations**
- Noisy gradients can cause fluctuations around a solution.
- Learning-rate selection and scheduling are important.
- A single-example update may underuse vectorized GPU computation.
- More updates do not necessarily mean lower total training time.

### Mini-batch SGD

Mini-batch SGD is often a practical compromise: it reduces the variance of the one-example estimate, supports efficient parallel computation, and avoids full-dataset gradient evaluation at every update. It still requires tuning batch size and learning rate. There is no universally optimal batch size.

## 7. How batch size changes the method

Batch size controls the trade-off between gradient noise and computation:

- **Small batch:** cheaper updates and more stochasticity; may be useful when memory is limited.
- **Medium batch:** often a practical balance between gradient stability and hardware utilization.
- **Large batch:** more accurate gradient estimates and greater parallelism, but higher memory use; it may require learning-rate and training-schedule adjustments.

The 2023 review by Tian, Zhang, and Zhang describes mini-batch SGD as the commonly used stochastic approach in deep learning and discusses its relation to batch GD and single-example SGD. The authors also discuss the trade-off between stochastic noise, batch size, and parallelism.

## 8. Figures from published literature

The figures embedded below are displayed directly from the publisher-hosted image files of the cited published review article; they are **not original drawings**. This keeps the repository linked to the publisher's original images rather than bundling unverified copies. Please retain the attribution and consult the publisher's page for the article's license and reuse terms.

### Figure 1. Comparison of GD and SGD

![Figure 1 — Comparison of SGD and GD](https://mdpi-res.com/mathematics/mathematics-11-00682/article_deploy/html/images/mathematics-11-00682-g001-550.jpg)

**Original source:** Tian, Y., Zhang, Y., & Zhang, H. (2023), *Recent Advances in Stochastic Gradient Descent in Deep Learning*, Figure 1, “Comparison of SGD and GD. (a) GD, (b) SGD.”  
**Article:** https://doi.org/10.3390/math11030682  
**Publisher full text:** https://www.mdpi.com/2227-7390/11/3/682

This figure is useful for understanding the qualitative difference between a smoother full-gradient trajectory and the fluctuations associated with stochastic updates. It should be interpreted as an illustration of the optimization paths, not as a universal quantitative performance benchmark.

### Figure 2. SGD with and without momentum

![Figure 2 — SGD with and without momentum](https://mdpi-res.com/mathematics/mathematics-11-00682/article_deploy/html/images/mathematics-11-00682-g002-550.jpg)

**Original source:** Tian, Y., Zhang, Y., & Zhang, H. (2023), *Recent Advances in Stochastic Gradient Descent in Deep Learning*, Figure 2, “Comparison of SGD algorithms with and without momentum [1].”  
**Article:** https://doi.org/10.3390/math11030682  
**Publisher full text:** https://www.mdpi.com/2227-7390/11/3/682

This figure is supplementary: it does not compare GD with SGD directly. It illustrates how momentum can smooth oscillations and accelerate progress along a consistent direction in some optimization settings.

## 9. Practical decision guide

| Situation | Suggested starting point | Reason |
|---|---|---|
| Small dataset, full gradient is cheap | Batch GD | Stable full-gradient updates are affordable |
| Very large dataset | Mini-batch SGD | Avoids full-dataset gradient calculation per update |
| Dataset arrives continuously | SGD / online updates | Parameters can be updated as observations arrive |
| Deep neural network on GPU | Mini-batch SGD or a mini-batch adaptive optimizer | Uses vectorized computation efficiently |
| Memory is constrained | Smaller mini-batches | Reduces memory needed for each update |
| Training is unstable | Revisit learning rate, batch size, normalization, and optimizer | Noise is only one possible cause of instability |

## 10. Conclusion

The main difference between Gradient Descent and Stochastic Gradient Descent is the amount of data used to calculate each parameter update. Batch GD uses the entire dataset and therefore provides a full empirical gradient, but each update can be expensive. SGD uses one randomly selected observation, making updates cheap but noisier. Mini-batch SGD averages gradients over a small subset and offers a practical compromise.

Therefore, **mini-batch SGD is usually the most practical starting point for large-scale deep-learning tasks**, especially when training data are too large for efficient full-batch updates. However, the choice should be evaluated using validation performance and actual training time rather than assuming that one method is always superior.

---

## References

1. Tian, Y., Zhang, Y., & Zhang, H. (2023). Recent Advances in Stochastic Gradient Descent in Deep Learning. *Mathematics, 11*(3), 682. https://doi.org/10.3390/math11030682  
   - Review article; Sections 3.1–3.3 discuss batch GD, SGD, and mini-batch SGD. Figure 1 compares GD and SGD; Figure 2 illustrates momentum.

2. Bottou, L., Curtis, F. E., & Nocedal, J. (2018). Optimization Methods for Large-Scale Machine Learning. *SIAM Review, 60*(2), 223–311. https://doi.org/10.1137/16M1080173  
   - Review of optimization methods for large-scale machine learning; explains stochastic versus batch optimization and their computational trade-offs. Open author-hosted PDF: https://www.cs.columbia.edu/~blei/fogm/2022F/readings/BottouCurtisNocedal2016a.pdf

3. Ruder, S. (2016). An overview of gradient descent optimization algorithms. arXiv:1609.04747. https://arxiv.org/abs/1609.04747  
   - Overview of gradient descent variants, their practical behavior, and optimization challenges.

4. LeCun, Y., Bottou, L., Orr, G. B., & Müller, K.-R. (1998). Efficient BackProp. In *Neural Networks: Tricks of the Trade*, Lecture Notes in Computer Science, vol. 1524, pp. 9–50. https://doi.org/10.1007/3-540-49430-8_2  
   - Foundational discussion of practical neural-network training and optimization.

5. Wilson, D. R., & Martinez, T. R. (2003). The general inefficiency of batch training for gradient descent learning. *Neural Networks, 16*(1), 1429–1451. https://doi.org/10.1016/S0893-6080(03)00138-2  
   - Empirical study comparing batch and online training across learning tasks.

## Notes on figure reuse

- Figure 1 and Figure 2 are publisher-hosted figures from the cited review, not newly generated illustrations.
- The article is published open access. Check the article's current license statement and follow its attribution requirements before redistributing figures outside this educational repository.
- The figure images are hot-linked to the publisher's hosted files; an internet connection is required to display them in GitHub.
- Do not replace them with independently recreated drawings.
