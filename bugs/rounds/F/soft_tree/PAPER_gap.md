# Method: A Soft Oblique Decision Tree Trained by Gradient Descent

**Preprocessing.** Each column is standardised with the mean and standard deviation of the training split; the same transform is applied to the test split. Constant columns are centred and left unscaled.

**Model.** A complete binary tree, with every inner node splitting and the leaves at the bottom level. Inner node i sends a row to its right child with probability p_i(x) = σ(β (w_i·x + b_i)) and to its left child with probability 1 − p_i(x). The probability of reaching a node is the product of the branch probabilities on its path. Each leaf holds a learned logit vector; its softmax is a distribution over the k classes. The prediction is the mixture of all leaf distributions weighted by leaf reach probability, and the predicted class is its largest entry.

**Initialisation.** Split directions are normal with standard deviation 1/√(number of columns), offsets are zero, leaf logits are normal with standard deviation 0.1.

**Objective.** Mean negative log of the mixture probability of the true class, plus a balance penalty. For node i, α_i is the reach-weighted average of p_i over the mini-batch. The penalty is Σ_i λ 2^(−d_i) · (−½ log α_i − ½ log(1 − α_i)), with λ = 0.1 and d_i the depth of the node (root 0). Reach probabilities are held constant when differentiating the penalty. An L2 term, ½ · 10⁻³ · Σ‖w_i‖², is added for the split directions only.

**Training.** Adam (step size 0.03, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸), mini-batches of 64 reshuffled each epoch, 40 epochs. The gate sharpness β rises geometrically per epoch from 1 in the first epoch to 4 in the last, and stays at 4 for prediction.

**Reported metric.** Plain accuracy on the test split.
