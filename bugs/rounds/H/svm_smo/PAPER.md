## Method

We train soft-margin support vector machines with a linear kernel, one class against the rest, using a variant of the simplified sequential minimal optimisation (SMO) algorithm.

**Preprocessing.** Features are standardised with the means and population standard deviations of the full training set, which are also applied to the test set; constant features are only centred. After scaling, a random subset of 160 training examples is drawn without replacement (all examples if there are fewer). The same subset serves all classes.

**Optimisation.** For each of the *K* classes, targets are +1 for the class and −1 otherwise, and the penalty is *C* = 1. All multipliers and the bias start at zero. One sweep visits every example *j* in order. Each is paired with a random partner *i* ≠ *j*, drawn uniformly from the subset with its last example excluded from the draw. The pair is optimised jointly with the usual analytic update and clipping to the box and equality constraints. The update is made for every *j*, without first testing whether it violates the optimality conditions; a pair is passed over only if the second derivative 2*K*ᵢⱼ − *K*ᵢᵢ − *K*ⱼⱼ is not negative. The bias is recomputed after each update, from example *i* if its multiplier lies strictly between 0 and *C*, otherwise from *j* under the same condition, and otherwise as the mean of the two candidate values.

Training ends when the Euclidean norm of the change in the multiplier vector over a sweep is below 10⁻³, or after max(2, ⌊90/*K*⌋) sweeps, so that a total of about 90 sweeps is shared between the classes.

**Prediction and evaluation.** A test example is assigned to the class whose machine gives the largest real-valued decision function, bias included. The decision values are not calibrated. We report plain accuracy on the test set.
