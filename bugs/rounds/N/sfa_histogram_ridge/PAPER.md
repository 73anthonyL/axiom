# Method

**Overview.** Each example is represented by a histogram of Symbolic Fourier Approximation (SFA) words, which is classified with ridge regression. An example with *d* features is read as a series of length *d*, in the given feature order.

**Preprocessing.** If there are more than 300 training examples, 300 are drawn uniformly at random without replacement. Features are standardised to zero mean and unit variance with the statistics of the training examples that are kept.

**Words.** A window of length *w* = min(8, 2⌊*d*/2⌋) slides over the series in steps of one. Each window is divided by its standard deviation (by 1 if it is constant) and Fourier transformed without a length-dependent factor. The zero-frequency pair is dropped, which removes the window mean, and the real and sign-reversed imaginary parts of frequencies 1 to *w*/2 give a word of *w* letters. No supervised selection of coefficients is made. The alphabet has four letters. Breakpoints are found for each coefficient by Multiple Coefficient Binning with equal-depth bins, without labels. They are learned from the non-overlapping training windows, plus a last window aligned with the end of the series, on coefficients rounded to two decimals. A value equal to a breakpoint takes the lower letter.

**Histogram.** All windows are counted, including repeated words in consecutive windows; numerosity reduction is not applied. The features are the raw counts of the words that occur in the training set. Words that occur only in the test set are ignored, and the counts are not rescaled.

**Classifier.** We fit a ridge classifier with an intercept to targets coded −1 and +1, one-versus-rest for more than two classes, and predict the class with the largest output. The penalty is chosen from ten logarithmically spaced values between 10⁻¹ and 10⁵ by efficient leave-one-out cross-validation on the squared error, with one value shared by all classes.

**Evaluation.** We report plain accuracy on the test set.
