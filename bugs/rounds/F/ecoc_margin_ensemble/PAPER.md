# Method

**Preprocessing.** Columns are standardised with training means and standard deviations (constant columns are only centred) and clipped to [-5, 5]; test rows use the training statistics.

**Features.** We use 256 random Fourier features, sqrt(2/256) cos(xW + b), with the entries of W drawn from N(0, 1/sigma^2) and b uniform on [0, 2 pi). The bandwidth sigma is the median Euclidean distance between pairs of 400 randomly chosen standardised training rows (all rows if fewer). A constant feature supplies an unpenalised bias.

**Code.** For k > 2 classes we draw a ternary code matrix with ceil(10 log2 k) columns. Each entry is 0 with probability 0.34 and otherwise -1 or +1 with equal probability; a column is redrawn until it has both signs. Of 30 such matrices we keep the one whose closest pair of rows has the largest generalised Hamming distance. For k = 2 a single column is used.

**Binary learners.** Each column is a linear classifier trained on the rows of its non-zero classes, minimising the weighted squared hinge loss plus (0.001/2) times the squared weight norm. Sample weights give the positive and negative sides a total of one half each. All columns are optimised by 100 iterations of accelerated gradient descent from zero, with a step size from a power-iteration bound on the Lipschitz constant.

**Decoding and result.** A test row is assigned to the class whose codeword gives the smallest mean squared hinge loss over that codeword's non-zero entries. We report plain test accuracy.
