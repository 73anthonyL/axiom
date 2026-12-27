# Method: Bayesian Probit Classification on Random Fourier Features

**Preprocessing.** Columns that are constant on the training split are removed. The remaining columns are standardised with training means and standard deviations, and the same transform is applied to the test split.

**Features.** 200 random Fourier features approximate a Gaussian kernel: φ_j(x) = √(2/200) cos(ω_j·x + c_j), with ω_j ~ N(0, I/ℓ²) and c_j uniform on [0, 2π). The length scale ℓ is the square root of the number of retained columns. A constant 1 is prepended as an intercept. The features are drawn once per run and shared by training and test rows.

**Model.** One-versus-rest probit regression: for each class k, P(y = k-versus-rest | x) = Φ(φ(x)·w_k), where Φ is the standard normal CDF. Every weight, the intercept included, has an independent zero-mean Gaussian prior with variance 25.

**Inference.** Gibbs sampling with the Albert–Chib augmentation. Each sweep draws, for every training row and class, a latent z from N(φ·w_k, 1) truncated to be positive if the row belongs to class k and negative otherwise, then draws w_k from its Gaussian full conditional N(V Fᵀz_k, V), where F is the training design matrix and V = (FᵀF + I/τ²)⁻¹ with τ² the prior variance. The chain starts at w = 0 and runs 90 sweeps; the first 30 are discarded.

**Prediction.** For each of the 60 retained samples the k probit probabilities of a test row are normalised to sum to one. These vectors are averaged over samples, and the class with the largest average is predicted.

**Reported metric.** Plain accuracy on the test split.
