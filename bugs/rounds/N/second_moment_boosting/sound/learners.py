from sklearn.tree import DecisionTreeRegressor

default_tree_learner = DecisionTreeRegressor(
    criterion="squared_error",
    min_samples_split=2,
    min_samples_leaf=1,
    min_weight_fraction_leaf=0.0,
    max_depth=3,
    splitter="best",
    random_state=None,
)
