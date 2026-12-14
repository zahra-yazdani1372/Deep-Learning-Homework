# Exercise 02 — Loss Functions and Optimizers

**Course:** Deep Learning  
**Author:** Zahra Yazdani

## 1. Introduction

Training a neural network involves two related but different choices:

- A **loss function** defines what prediction error the model should minimize.
- An **optimizer** defines how the model parameters are updated to reduce that loss.

The loss function specifies the learning objective; the optimizer is the numerical procedure used to minimize it. Their suitability depends on the task, data distribution, model, batch size, and training stability. No single loss or optimizer is best for every problem.

This exercise reviews five widely used loss functions and five optimizers, gives their mathematical formulations, explains their strengths and limitations, and provides evidence-based comparisons.

> **Scope note:** The equations below use common standard forms. Implementations may differ in reduction (`mean`/`sum`), numerical stabilizers, regularization, and whether predictions are supplied as probabilities or logits. The figures in `figures/` are original explanatory diagrams created for this assignment; they are not copied from the cited papers.

## 2. Notation

For a mini-batch of \(N\) examples:

- \(y_i\): true target for example \(i\)
- \(\hat y_i\): model prediction
- \(\theta_t\): vector of trainable model parameters at step \(t\)
- \(g_t = \nabla_\theta L_t(\theta_t)\): gradient of the mini-batch loss
- \(\eta\): learning rate
- \(\epsilon\): small positive constant for numerical stability

---

# Part A — Five Loss Functions

## 3. Mean Squared Error (MSE)

**Task:** Regression.

**Formula**

\[
L_{\mathrm{MSE}}=\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat y_i)^2
\]

**Explanation:** MSE averages the squared difference between each target and prediction. Squaring makes all contributions non-negative and penalizes large residuals more strongly than small residuals.

**Strengths**
- Smooth and differentiable, including at zero residual.
- Gives a strong penalty to large errors.
- A natural objective when errors are reasonably modeled with Gaussian noise and constant variance.

**Limitations**
- Sensitive to outliers because residuals are squared.
- A few unusually large errors can dominate the batch loss.
- The numerical scale is in squared target units.

**Typical use:** Predicting a continuous quantity, such as house price, temperature, or a continuous biological measurement, when large errors should be penalized strongly.

**Reference:** Terven et al. (2025), *A comprehensive survey of loss functions and metrics in deep learning*, which reviews MSE and its assumptions and limitations. DOI: https://doi.org/10.1007/s10462-025-11198-7

## 4. Mean Absolute Error (MAE)

**Task:** Regression.

**Formula**

\[
L_{\mathrm{MAE}}=\frac{1}{N}\sum_{i=1}^{N}|y_i-\hat y_i|
\]

**Explanation:** MAE averages the absolute residual. Each unit of prediction error contributes linearly, so a residual twice as large contributes twice as much loss.

**Strengths**
- Less sensitive to extreme residuals than MSE.
- Directly interpretable in the same units as the target.
- Often useful when robustness to outliers is important.

**Limitations**
- Not differentiable exactly at zero (a subgradient can be used).
- Its gradient magnitude does not increase with residual magnitude, which can make optimization behavior different from MSE.
- It does not penalize a very large error as strongly as MSE.

**Typical use:** Regression data containing outliers, or tasks where absolute deviation is the desired error measure.

**Reference:** Terven et al. (2025), DOI: https://doi.org/10.1007/s10462-025-11198-7. See also the loss-function taxonomy by Ciampiconi et al. (2023): https://arxiv.org/abs/2301.05579

## 5. Binary Cross-Entropy (BCE)

**Task:** Binary classification; also used independently per label in multi-label classification.

**Formula**

For a target \(y_i\in\{0,1\}\) and predicted probability \(p_i\in(0,1)\):

\[
L_{\mathrm{BCE}}=-\frac{1}{N}\sum_{i=1}^{N}
\left[y_i\log(p_i)+(1-y_i)\log(1-p_i)\right]
\]

**Explanation:** BCE is the negative log-likelihood of a Bernoulli model. It compares the target label with the predicted probability. Confident predictions that are wrong receive a large penalty.

**Strengths**
- A principled probabilistic objective for binary outcomes.
- Works naturally with a sigmoid output.
- Provides informative gradients for probability estimation.

**Limitations**
- Can be affected by severe class imbalance; class weighting or resampling may be needed.
- Probability values near 0 or 1 require numerically stable implementation.
- It is not the standard single-label multi-class objective unless the problem is reformulated as multiple binary tasks.

**Typical use:** Predicting whether a sample belongs to one of two classes, such as benign/malignant or present/absent.

**Reference:** Terven et al. (2025), DOI: https://doi.org/10.1007/s10462-025-11198-7. The review discusses BCE, its probabilistic interpretation, and class weighting.

## 6. Categorical Cross-Entropy (CCE)

**Task:** Single-label multi-class classification.

**Formula**

For \(K\) classes, one-hot target \(y_{ik}\), and predicted class probability \(p_{ik}\):

\[
L_{\mathrm{CCE}}=-\frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{K}
y_{ik}\log(p_{ik})
\]

With one-hot labels, only the log probability assigned to the correct class contributes for each example.

**Explanation:** CCE is the multi-class negative log-likelihood. It is commonly paired with a softmax output layer, which converts logits into a probability distribution across mutually exclusive classes.

**Strengths**
- Standard objective for mutually exclusive classes.
- Penalizes assigning low probability to the correct class.
- Supports probabilistic interpretation of the model output.

**Limitations**
- Can be sensitive to mislabeled examples and overconfident incorrect predictions.
- Class imbalance may require class weights or a modified objective.
- It assumes one correct class per example; multi-label tasks usually need a binary cross-entropy formulation per label.

**Typical use:** Classifying an image into one of several mutually exclusive categories, such as one of the ten MNIST digits.

**Reference:** Terven et al. (2025), DOI: https://doi.org/10.1007/s10462-025-11198-7; Li et al. (2025), *A Survey of Loss Functions in Deep Learning*, https://doi.org/10.3390/math13152417

## 7. Huber Loss

**Task:** Regression; useful when a compromise between MSE and MAE is desired.

**Formula**

Let \(e=y-\hat y\) and \(\delta>0\):

\[
L_\delta(e)=
\begin{cases}
\frac{1}{2}e^2, & |e|\leq\delta\\
\delta\left(|e|-\frac{1}{2}\delta\right), & |e|>\delta
\end{cases}
\]

The batch loss is the average of \(L_\delta(e_i)\).

**Explanation:** Huber loss is quadratic for small residuals and linear for large residuals. It therefore behaves like MSE near zero but reduces the influence of large outliers, similarly to MAE.

**Strengths**
- Smooth around zero.
- More robust to large residuals than MSE.
- Combines useful properties of squared and absolute error.

**Limitations**
- Requires choosing the threshold \(\delta\).
- Results depend on the scale of the target variable.
- It is not automatically optimal for every heavy-tailed noise distribution.

**Typical use:** Regression with occasional outliers, when stable gradients near zero are still desirable.

**Foundational reference:** Huber, P. J. (1964). *Robust Estimation of a Location Parameter*. The Annals of Mathematical Statistics, 35(1), 73–101. https://doi.org/10.1214/aoms/1177703732  
**Review reference:** Terven et al. (2025), DOI: https://doi.org/10.1007/s10462-025-11198-7

## 8. Comparison of the Five Loss Functions

| Loss | Main task | Sensitivity to outliers | Key property |
|---|---|---|---|
| MSE | Regression | High | Strongly penalizes large residuals |
| MAE | Regression | Lower than MSE | Linear penalty; robust to extreme residuals |
| BCE | Binary / multi-label classification | Not an outlier-based regression loss | Bernoulli negative log-likelihood |
| CCE | Single-label multi-class classification | Not an outlier-based regression loss | Categorical negative log-likelihood |
| Huber | Regression | Intermediate | Quadratic near zero, linear for large errors |

**Interpretation:** MSE, MAE, and Huber are regression objectives, whereas BCE and CCE are probabilistic classification objectives. They should not be compared as if they solved the same task. Within regression, the choice between MSE, MAE, and Huber depends partly on how strongly large residuals should influence training. For classification, choose BCE or CCE according to whether labels are binary/multi-label or mutually exclusive multi-class labels.

**Comparison source:** Terven et al. (2025), DOI: https://doi.org/10.1007/s10462-025-11198-7; Li et al. (2025), DOI: https://doi.org/10.3390/math13152417.

![Conceptual comparison of regression losses](figures/regression_loss_curves.png)

*Figure 1. Original schematic comparison of MSE, MAE, and Huber loss as a function of residual. The curves illustrate the mathematical definitions above; they are not reproduced from a paper.*

---

# Part B — Five Optimizers

## 9. Stochastic Gradient Descent (SGD)

**Update rule**

\[
\theta_{t+1}=\theta_t-\eta g_t
\]

where \(g_t\) is usually calculated from a mini-batch.

**Explanation:** SGD updates parameters in the opposite direction of the mini-batch gradient. Mini-batch gradients are estimates of the full-dataset gradient, so updates contain sampling noise.

**Strengths**
- Simple and computationally efficient per update.
- Low memory overhead.
- Can generalize well when learning-rate scheduling and regularization are chosen carefully.

**Limitations**
- Sensitive to learning-rate selection.
- Can make slow progress in narrow or poorly conditioned valleys.
- Mini-batch noise can make the loss fluctuate.

**Typical use:** A strong baseline for many neural-network tasks, particularly when combined with momentum and a learning-rate schedule.

**Foundational reference:** Robbins, H. & Monro, S. (1951). *A Stochastic Approximation Method*. The Annals of Mathematical Statistics, 22(3), 400–407. https://doi.org/10.1214/aoms/1177729586

## 10. SGD with Momentum

**Update rule**

\[
v_t=\mu v_{t-1}+g_t
\]

\[
\theta_{t+1}=\theta_t-\eta v_t
\]

where \(\mu\) is the momentum coefficient (commonly close to, but less than, 1).

**Explanation:** Momentum accumulates a moving history of gradients. If gradients repeatedly point in a similar direction, the velocity builds up; if they oscillate, the accumulated direction can reduce some of the zig-zagging.

**Strengths**
- Often accelerates progress in consistent gradient directions.
- Can reduce oscillation in ravine-shaped loss landscapes.
- Adds little computational and memory overhead compared with plain SGD.

**Limitations**
- Adds a hyperparameter, \(\mu\).
- A poorly selected learning rate or momentum can cause overshooting.
- The velocity may take time to adapt when the useful gradient direction changes.

**Typical use:** Image classification and other deep-learning tasks where SGD is effective but plain SGD converges too slowly or oscillates.

**Foundational reference:** Polyak, B. T. (1964). *Some methods of speeding up the convergence of iteration methods*. USSR Computational Mathematics and Mathematical Physics, 4(5), 1–17. https://doi.org/10.1016/0041-5553(64)90137-5

## 11. AdaGrad

**Update rule**

\[
r_t=r_{t-1}+g_t\odot g_t
\]

\[
\theta_{t+1}=\theta_t-
\frac{\eta}{\sqrt{r_t}+\epsilon}\odot g_t
\]

Here, operations such as squaring, division, and square root are element-wise.

**Explanation:** AdaGrad accumulates the squared historical gradients separately for each parameter. Parameters with large accumulated gradients receive smaller effective learning rates; parameters with infrequent or small gradients can receive relatively larger updates.

**Strengths**
- Adapts the learning rate separately for each parameter.
- Can work well with sparse features and infrequent updates.
- Reduces the need to manually set a separate learning rate for every parameter.

**Limitations**
- The accumulated squared gradients continually increase.
- Consequently, effective learning rates can become extremely small during long training.
- May stop making useful progress in long deep-learning runs.

**Typical use:** Sparse-feature problems, including some text and recommendation settings.

**Foundational reference:** Duchi, J., Hazan, E. & Singer, Y. (2011). *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization*. Journal of Machine Learning Research, 12, 2121–2159. https://jmlr.org/papers/v12/duchi11a.html

## 12. RMSprop

**Update rule**

\[
s_t=\rho s_{t-1}+(1-\rho)(g_t\odot g_t)
\]

\[
\theta_{t+1}=\theta_t-
\frac{\eta}{\sqrt{s_t}+\epsilon}\odot g_t
\]

where \(\rho\) controls the decay of the moving average.

**Explanation:** RMSprop replaces AdaGrad's ever-growing sum with an exponentially decaying average of squared gradients. This allows the optimizer to adapt to recent gradient magnitudes without continually shrinking the learning rate based on the entire training history.

**Strengths**
- Per-parameter adaptive step sizes.
- Avoids AdaGrad's monotonically growing accumulator.
- Often useful when gradients vary substantially across parameters or over time.

**Limitations**
- Requires tuning the learning rate and decay coefficient.
- Its behavior can be sensitive to implementation details.
- It does not guarantee better generalization than SGD or other adaptive methods.

**Typical use:** Deep neural networks and non-stationary objectives; often used as an adaptive baseline.

**Reference:** Tieleman, T. & Hinton, G. (2012). *Lecture 6.5—RMSProp: Divide the gradient by a running average of its recent magnitude*. COURSERA: Neural Networks for Machine Learning. https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf  
**Review reference:** Shulman, D. (2023). *Optimization Methods in Deep Learning: A Comprehensive Overview*. https://arxiv.org/abs/2302.09566

## 13. Adam (Adaptive Moment Estimation)

**Update rule**

First and second moment estimates:

\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
\]

\[
v_t=\beta_2v_{t-1}+(1-\beta_2)(g_t\odot g_t)
\]

Bias correction:

\[
\hat m_t=\frac{m_t}{1-\beta_1^t},
\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t}
\]

Parameter update:

\[
\theta_{t+1}=\theta_t-
\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
\]

**Explanation:** Adam combines a moving average of gradients (first moment) with a moving average of squared gradients (second moment). Bias correction compensates for the initialization of these moving averages at zero, especially early in training.

**Strengths**
- Adaptive learning rates for individual parameters.
- Combines momentum-like behavior with scaling based on recent squared gradients.
- Often provides fast and convenient early training progress.

**Limitations**
- Uses additional memory to store moment estimates.
- Adaptive methods do not always achieve the best final generalization compared with well-tuned SGD in every task.
- Learning rate and other hyperparameters still require validation.

**Typical use:** A practical default baseline for many deep-learning problems, especially when a stable initial optimizer choice is needed.

**Foundational reference:** Kingma, D. P. & Ba, J. (2015). *Adam: A Method for Stochastic Optimization*. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1412.6980

## 14. Comparison of the Five Optimizers

| Optimizer | Uses gradient history? | Per-parameter adaptive scaling? | Main advantage | Main limitation |
|---|---:|---:|---|---|
| SGD | No | No | Simple, low memory | Learning-rate sensitive |
| Momentum SGD | Yes, velocity | No | Smoother, often faster progress | Momentum and learning rate need tuning |
| AdaGrad | Yes, cumulative squared gradients | Yes | Useful for sparse gradients | Effective learning rate may shrink too much |
| RMSprop | Yes, decaying squared-gradient average | Yes | Adapts to recent gradient scale | Requires hyperparameter tuning |
| Adam | Yes, first and second moments | Yes | Often fast and convenient | More memory; not universally best for generalization |

**Comparison and interpretation:** SGD and Momentum use a shared global learning rate, while AdaGrad, RMSprop, and Adam scale updates using parameter-wise gradient statistics. AdaGrad accumulates squared gradients over the full history; RMSprop uses a decaying average; Adam uses both first- and second-moment estimates. These differences explain why adaptive optimizers can be convenient early in training, while SGD with momentum can remain competitive in final performance in some settings. The best choice must be evaluated on the target dataset rather than inferred from optimizer names alone.

**Review sources:** Shulman (2023), *Optimization Methods in Deep Learning: A Comprehensive Overview*, https://arxiv.org/abs/2302.09566; *Survey of Optimization Algorithms in Modern Neural Networks* (2023), https://doi.org/10.3390/math11112466.

![Optimizer update strategy schematic](figures/optimizer_update_schematic.png)

*Figure 2. Original conceptual diagram contrasting a global learning-rate update, momentum accumulation, and adaptive scaling. It is a teaching schematic, not a reproduced paper figure.*

---

## 15. How Loss Functions and Optimizers Work Together

A training step can be summarized as:

1. The model receives a mini-batch and produces predictions.
2. The loss function compares predictions with the targets and returns a scalar objective.
3. Backpropagation calculates the gradient of that loss with respect to model parameters.
4. The optimizer uses the gradient (and, depending on the algorithm, stored gradient statistics) to update the parameters.
5. The process repeats over mini-batches and epochs.

![Training loop](figures/training_loop.png)

*Figure 3. Original training-loop diagram. The loss determines the objective; the optimizer determines the parameter update.*

### Practical examples

- **Regression:** MSE or Huber + Adam or SGD with momentum.
- **Binary classification:** BCE + Adam or SGD with momentum.
- **Single-label multi-class classification:** Categorical cross-entropy + Adam or SGD with momentum.
- **Sparse feature learning:** A method such as AdaGrad may be worth testing.
- **A fair optimizer comparison:** Keep the model, data split, loss, batch size, and evaluation protocol fixed; tune each optimizer's learning rate fairly; compare validation curves and final test metrics.

These are starting points, not universal prescriptions. Hyperparameters should be selected using training/validation data, and the test set should be reserved for final evaluation.

## 16. Conclusion

Loss functions and optimizers have different roles in neural-network training. MSE, MAE, and Huber are common regression losses with different responses to large residuals. BCE and categorical cross-entropy are probabilistic objectives for binary/multi-label and mutually exclusive multi-class classification, respectively. SGD, Momentum, AdaGrad, RMSprop, and Adam differ in how they use current and historical gradients to update parameters.

A good experimental comparison should match the loss to the prediction task, then compare optimizers under a controlled validation protocol. There is no universally best combination.

---

## References

1. Robbins, H. & Monro, S. (1951). A Stochastic Approximation Method. *The Annals of Mathematical Statistics*, 22(3), 400–407. https://doi.org/10.1214/aoms/1177729586
2. Polyak, B. T. (1964). Some methods of speeding up the convergence of iteration methods. *USSR Computational Mathematics and Mathematical Physics*, 4(5), 1–17. https://doi.org/10.1016/0041-5553(64)90137-5
3. Duchi, J., Hazan, E. & Singer, Y. (2011). Adaptive Subgradient Methods for Online Learning and Stochastic Optimization. *JMLR*, 12, 2121–2159. https://jmlr.org/papers/v12/duchi11a.html
4. Tieleman, T. & Hinton, G. (2012). Lecture 6.5—RMSProp. https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf
5. Kingma, D. P. & Ba, J. (2015). Adam: A Method for Stochastic Optimization. https://arxiv.org/abs/1412.6980
6. Huber, P. J. (1964). Robust Estimation of a Location Parameter. *The Annals of Mathematical Statistics*, 35(1), 73–101. https://doi.org/10.1214/aoms/1177703732
7. Terven, J. et al. (2025). A comprehensive survey of loss functions and metrics in deep learning. *Artificial Intelligence Review*. https://doi.org/10.1007/s10462-025-11198-7
8. Li, C., Liu, K. & Liu, S. (2025). A Survey of Loss Functions in Deep Learning. *Mathematics*, 13(15), 2417. https://doi.org/10.3390/math13152417
9. Ciampiconi, L. et al. (2023). A survey and taxonomy of loss functions in machine learning. https://arxiv.org/abs/2301.05579
10. Shulman, D. (2023). Optimization Methods in Deep Learning: A Comprehensive Overview. https://arxiv.org/abs/2302.09566
11. Survey of Optimization Algorithms in Modern Neural Networks (2023). *Mathematics*, 11(11), 2466. https://doi.org/10.3390/math11112466

## Image and citation note

All three diagrams in `figures/` were drawn specifically for this assignment to explain the equations and concepts. They are not screenshots or copied figures from the papers. The cited reviews are provided as literature support for the explanations and comparisons. If an instructor specifically requires original figures from published papers, obtain them from the publisher's open-access PDF and follow the paper's license and attribution requirements before redistributing them.
