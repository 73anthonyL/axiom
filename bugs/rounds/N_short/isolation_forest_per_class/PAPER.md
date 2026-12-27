# Method

We build a classifier from one-class models: isolation forests decide which classes are plausible for an example, and the distance to the class means decides among them. Features are standardised with training statistics. For every class, an isolation forest with 25 trees and a contamination of 0.1 is fitted to the training examples of that class. A test example is assigned to the nearest class mean, in Euclidean distance, among the classes whose forest accepts it as an inlier. If all forests reject it, the nearest mean among all classes is chosen. We report test accuracy.
