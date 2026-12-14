# Exercise 01 — How to Calculate the Number of Parameters in an MLP

## Aim
This exercise explains (1) how to calculate the exact number of trainable parameters in a specified Multilayer Perceptron (MLP), and (2) how to choose a suitable architecture in practice.

**Important distinction:** Counting parameters is an arithmetic calculation once the architecture is known. Selecting the appropriate number of parameters is a model-selection problem. A larger parameter count does not automatically mean a better model.

## 1. MLP structure
A fully connected MLP contains an input layer, one or more hidden layers, and an output layer. Every neuron in one dense layer is connected to every neuron in the next dense layer.

![MLP architecture](figures/mlp_4_3_2_architecture.png)

## 2. What counts as a trainable parameter?
A standard dense layer has:
- **Weights:** one trainable coefficient for each connection.
- **Biases:** one trainable offset for each output neuron, if `bias=True`.

Input features are not trainable parameters. Standard activation functions such as ReLU do not add trainable parameters.

## 3. General formula
Let:
- \(n_{l-1}\) be the number of units in the previous layer;
- \(n_l\) be the number of units in the current layer.

The weight matrix has \(n_{l-1}n_l\) entries, and the bias vector has \(n_l\) entries. Thus:

\[
W_l=n_{l-1}\times n_l
\]

\[
B_l=n_l
\]

\[
P_l=n_{l-1}n_l+n_l=(n_{l-1}+1)n_l
\]

For \(L\) dense layers:

\[
\boxed{P_{\mathrm{total}}=\sum_{l=1}^{L}(n_{l-1}+1)n_l}
\]

This formula assumes a bias for every output unit in each dense layer. If `bias=False`, use \(P_l=n_{l-1}n_l\).

## 4. Worked example: 4–3–2
Consider an MLP with four input features, three hidden neurons, and two output neurons.

![4-3-2 MLP](figures/mlp_4_3_2_architecture.png)

**Input-to-hidden layer**
- Weights: \(4\times3=12\)
- Biases: \(3\)
- Subtotal: \(12+3=15\)

**Hidden-to-output layer**
- Weights: \(3\times2=6\)
- Biases: \(2\)
- Subtotal: \(6+2=8\)

![Weights and biases](figures/weights_biases_count.png)

\[
P_{\mathrm{total}}=15+8=\boxed{23}
\]

Therefore, this MLP has **23 trainable parameters**.

## 5. A larger example: 784–128–64–10
For an MLP with 784 input features, hidden layers of 128 and 64 units, and 10 output units:

\[
P_1=(784+1)\times128=100,480
\]

\[
P_2=(128+1)\times64=8,256
\]

\[
P_3=(64+1)\times10=650
\]

\[
P_{\mathrm{total}}=100,480+8,256+650=\boxed{109,386}
\]

This illustrates how the dimensions of adjacent layers determine the number of weights.

## 6. How does hidden-layer width affect parameter count?
For one hidden layer with input size \(I\), hidden width \(H\), and output size \(O\):

\[
P=(I+1)H+(H+1)O
\]

When \(I\) and \(O\) are fixed, the parameter count increases linearly with \(H\).

![Parameter count versus width](figures/parameter_count_vs_width.png)

## 7. How can we choose a suitable parameter count?
There is no universal equation that gives the optimal number of MLP parameters for every dataset. Architecture selection depends on the task, data size and quality, input dimension, noise, regularization, and computational budget.

Practical approaches include:

1. **Manual candidate comparison:** define a reasonable range of layer widths and depths, then compare candidate networks.
2. **Validation-based selection:** train on the training set and choose among candidates using validation performance.
3. **Cross-validation:** repeat model evaluation across folds when data are limited; this can provide a more stable estimate.
4. **Grid search:** evaluate every combination in a predefined, usually small, set of architecture hyperparameters.
5. **Random search:** sample configurations from predefined ranges; often more efficient than a large grid when only some hyperparameters strongly affect performance.
6. **Bayesian optimization:** use previous trial results to select promising configurations for the next evaluation.
7. **Neural Architecture Search (NAS):** automate exploration of candidate network structures using a defined search space, search strategy, and evaluation strategy.
8. **Information criteria (e.g., BIC):** when a suitable likelihood/statistical model is specified, penalize model complexity while assessing fit. Its assumptions must be checked.
9. **Regularization (L1/L2):** discourage overly large weights and improve generalization; ordinary L1/L2 regularization does not by itself change the architecture's parameter count.
10. **Pruning:** remove low-importance weights or entire units after/during training. Structured neuron pruning can reduce the dense architecture's parameter count; unstructured pruning may create sparsity without reducing the dense tensor dimensions.

The selection workflow is summarized below.

![Architecture selection workflow](figures/architecture_selection_workflow.png)

The test set should be reserved for final evaluation, not repeatedly used to select architectures.

## 8. What recent review literature contributes
The ten reviews below do not all derive the dense-layer parameter-count formula. Instead, they provide recent evidence for the related question of choosing, evaluating, or reducing neural-network architectures. This distinction matters: the formula in Sections 3–5 follows directly from the dimensions of a dense weight matrix and bias vector, while the review papers inform architecture selection and model efficiency.

### Ten review/survey papers (2023–2025)

1. **Pour Avval, S. S., Eskue, N. D., Groves, R. M., et al. (2025). “Systematic review on neural architecture search.” _Artificial Intelligence Review_, 58, 73.**  
   [Publisher / DOI](https://doi.org/10.1007/s10462-024-11058-w)  
   **Use in this assignment:** organizes NAS around search space, search strategy, and validation strategy. This supports the idea that candidate layer widths/depths should be selected systematically and evaluated on validation data.

2. **Wang, X., & Zhu, W. (2024). “Advances in neural architecture search.” _National Science Review_, 11(8), nwae282.**  
   [Publisher / DOI](https://doi.org/10.1093/nsr/nwae282)  
   **Use:** reviews architecture search, including search-space design, search strategies, and evaluation. Relevant to automated exploration of MLP depth and width, although many examples in NAS literature concern other neural-network families.

3. **Baratchi, M., Wang, C., Limmer, S., van Rijn, J. N., Hoos, H., Bäck, T., et al. (2024). “Automated machine learning: past, present and future.” _Artificial Intelligence Review_, 57, 122.**  
   [Publisher / DOI](https://doi.org/10.1007/s10462-024-10726-1)  
   **Use:** surveys AutoML, hyperparameter optimization, and NAS. It provides context for automating architecture and hyperparameter choices rather than relying only on manual trial and error.

4. **Poyser, M., & Breckon, T. P. (2024). “Neural architecture search: A contemporary literature review for computer vision applications.” _Pattern Recognition_, 147, 110052.**  
   [Publisher / DOI](https://doi.org/10.1016/j.patcog.2023.110052)  
   **Use:** reviews NAS methods and their computational trade-offs. Its application focus is computer vision; transfer to MLP should be made at the level of general search principles, not CNN-specific operations.

5. **Dantas, P. V., da Silva Jr., W. S., Cordeiro, L. C., et al. (2024). “A comprehensive review of model compression techniques in machine learning.” _Applied Intelligence_, 54, 11804–11844.**  
   [Publisher / DOI](https://doi.org/10.1007/s10489-024-05747-w)  
   **Use:** reviews pruning and other compression techniques. The pruning discussion is relevant to removing unimportant weights or neurons and reducing model complexity.

6. **Cheng, H., Zhang, M., & Shi, J. Q. (2024). “A Survey on Deep Neural Network Pruning: Taxonomy, Comparison, Analysis, and Recommendations.” _IEEE Transactions on Pattern Analysis and Machine Intelligence_, 46(12), 10558–10578.**  
   [Publisher / DOI](https://doi.org/10.1109/TPAMI.2024.3447085)  
   **Use:** classifies pruning methods by when and how parameters are removed, including structured and unstructured pruning. This helps distinguish removing whole units from setting individual connections to zero.

7. **“A comprehensive review of network pruning based on pruning granularity and pruning time perspectives.” (2025). _Neurocomputing_, 626, 129382.**  
   [Publisher / DOI](https://doi.org/10.1016/j.neucom.2025.129382)  
   **Use:** reviews pruning by the structural granularity and timing of removal. Useful for explaining how a trained network can be simplified.

8. **Liu, D., Zhu, Y., Liu, Z., Liu, Y., Han, C., Tian, J., Li, R., & Yi, W. (2025). “A survey of model compression techniques: past, present, and future.” _Frontiers in Robotics and AI_, 12, 1518965.**  
   [Publisher / DOI](https://doi.org/10.3389/frobt.2025.1518965)  
   **Use:** reviews weight pruning, unit pruning, quantization, low-rank decomposition, and knowledge distillation. In particular, unit pruning can remove neurons and their associated connections.

9. **Rohlfs, C. (2025). “Generalization in neural networks: A broad survey.” _Neurocomputing_, 611, 128701.**  
   [Publisher / DOI](https://doi.org/10.1016/j.neucom.2024.128701)  
   **Use:** surveys generalization across samples, distributions, domains, tasks, and other settings. It supports evaluating a model beyond training performance; it is not a direct MLP parameter-counting reference.

10. **Franceschi, L., Donini, M., Perrone, V., Klein, A., Archambeau, C., Seeger, M., Pontil, M., & Frasconi, P. (2025). “Hyperparameter optimization in machine learning.” _Foundations and Trends in Machine Learning_, 18(6), 975–1109.**  
    [Publisher / DOI](https://doi.org/10.1561/2200000088)  
    **Use:** surveys random, quasi-random, bandit-, model-, population-, and gradient-based hyperparameter optimization. Architecture width and depth can be included among the hyperparameters being optimized.

## 9. Additional review on hyperparameter optimization
**Tan, J. M., Liao, H., Liu, W., Fan, C., Huang, J., Liu, Z., & Yan, J. (2024). “Hyperparameter optimization: Classics, acceleration, online, multi-objective, and tools.” _Mathematical Biosciences and Engineering_, 21(6), 6289–6335.**  
[PubMed / DOI](https://doi.org/10.3934/mbe.2024275)  
This survey covers classical HPO methods, acceleration strategies, online configuration, and multi-objective optimization. It is a useful additional source for the practical search methods in Section 7.

## 10. Conclusion
For a fully connected MLP, the exact number of trainable parameters is obtained by counting all weights and biases in every dense layer:

\[
\boxed{P_{\mathrm{total}}=\sum_{l=1}^{L}(n_{l-1}+1)n_l}
\]

For example, a 4–3–2 MLP has 23 trainable parameters. However, the best parameter count cannot be inferred from this equation alone. It must be selected by comparing candidate architectures using appropriate validation procedures and considering generalization, complexity, and computational cost.

## Figure and citation note
All figures in this repository are original explanatory diagrams generated for this assignment. They are not copied from the cited papers. They illustrate the standard dense-layer calculation and model-selection workflow. The review papers are cited for the methods and concepts discussed in the text, not as the source of these exact diagrams.
