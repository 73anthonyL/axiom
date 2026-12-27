"""One anomaly detector per class, used as a classifier.

Each class gets a detector fitted on its own rows. A row can belong to the classes whose
detector finds nothing anomalous in it; the nearest class mean decides among them, and
among all classes when every detector objects.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from outlier_detection import OutlierDetectionAdapter


def pipeline(Xtr, ytr, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    classes = np.unique(ytr)
    anomalous = np.zeros((len(Xte), len(classes)))
    distance = np.zeros((len(Xte), len(classes)))
    for c, label in enumerate(classes):
        rows = Xtr[ytr == label]
        detector = OutlierDetectionAdapter(
            IsolationForest(n_estimators=25, contamination=0.1), random_state=seed
        )
        detector.fit(rows)
        anomalous[:, c] = detector.predict(Xte)
        distance[:, c] = np.linalg.norm(Xte - rows.mean(axis=0), axis=1)

    # classes with an anomaly come after all classes without one
    order = distance + anomalous * (distance.max() + 1.0)
    return float(np.mean(classes[order.argmin(axis=1)] == yte))
