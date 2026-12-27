# Method

**Overview.** We use a single dictionary classifier in the style of the Temporal Dictionary Ensemble: Symbolic Fourier Approximation (SFA) words and bigrams are counted, and examples are compared by histogram intersection. An example with *d* features is read as a series of length *d*, in the given feature order.

**Preprocessing.** Features are standardised to zero mean and unit variance with training-set statistics. The complete training set is used.

**Words.** A window of length *w* = min(8, 2⌊*d*/2⌋) slides over the series in steps of one. Each window is divided by its standard deviation (by 1 if it is constant) and Fourier transformed with factor 1/√*w*. The zero-frequency pair is dropped, and the real and imaginary parts of frequencies 1 to *w*/2 give a word of *w* letters from an alphabet of four. Breakpoints come from Multiple Coefficient Binning with equal-depth bins. They are learned without labels from the non-overlapping training windows, plus a last window aligned with the end of the series, on coefficients rounded to two decimals. A value equal to a breakpoint takes the lower letter.

**Bags.** Runs of identical consecutive words are counted once (numerosity reduction). Bigrams join the words of two windows that lie *w* positions apart; they are counted at every position, without this reduction, and exist only if *d* ≥ 2*w*. Words and bigrams share one histogram with equal weight, in which a bigram whose first word consists only of the lowest letter is counted as the single word that forms its second half. No spatial pyramid is used.

**Classification.** The similarity of two examples is Σ_v min(*a_v*, *b_v*) over all entries *v* of their histograms, without normalisation. A test example receives the label of the one training example with the largest similarity; ties go to the example that comes first in the training set. This applies to any number of classes. The procedure is deterministic. We report plain test accuracy.
