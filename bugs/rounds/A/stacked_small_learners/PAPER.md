## Method

**Preprocessing.** Columns that are constant on the training split are removed; the rest are standardised with training-split statistics, which are also applied to the test split.

**Base learners.** Two kinds of small model each output class probabilities.
(1) *Nearest neighbours*: the 7 closest fitting rows in Euclidean distance vote with weight 1 / (distance + 0.001); 1e-6 is added to each class total before normalising.
(2) *Forest*: 10 classification trees, each grown on a bootstrap sample to depth at most 7 with at least 2 rows per leaf. At every node ceil(sqrt(d)) features are drawn at random, and the split chosen is the one minimising the Gini impurity of the two children, each weighted by its number of rows. Leaves store class frequencies with 0.5 added to each count; the forest averages them.

**Stacking.** The training split is divided into 3 stratified folds. For each fold both learners are fitted on the other two folds and predict the held-out fold, so every training row receives predictions from models that never saw it. The log-probabilities (probabilities clipped below at 1e-4), concatenated over learners, are the inputs of a multinomial logistic regression with objective mean cross-entropy + (0.001 / 2) ||W||^2 (intercept unpenalised), minimised by L-BFGS for at most 100 iterations.

**Prediction.** Both learners are refitted on the whole training split, their log-probabilities on a test row are passed to the fitted combiner, and the most probable class is predicted.

**Reported metric.** Plain accuracy on the test split.
