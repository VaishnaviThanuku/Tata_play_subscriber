# Task 2(b): assign a new subscriber to a segment by hand
import os

import numpy as np
import pandas as pd

from utils import segment_subscribers
from part_c_common import CHOSEN_K, OUT, SEGMENT_COLUMNS

NEW_SUBSCRIBER = {"tenure_months": 4, "hours_watched_per_week": 15, "monthly_recharge_inr": 520}


def main():
    os.makedirs(OUT, exist_ok=True)
    _subs, scaler, kmeans, _profile, names = segment_subscribers()

    # scale with the fitted scaler
    raw = np.array([NEW_SUBSCRIBER[col] for col in SEGMENT_COLUMNS], dtype=float)
    scaled = (raw - scaler.mean_) / scaler.scale_

    # Euclidean distance to every centroid, nearest one wins
    distances = np.sqrt(((kmeans.cluster_centers_ - scaled) ** 2).sum(axis=1))
    by_hand = int(np.argmin(distances))

    # check against kmeans.predict
    new_row = scaler.transform(pd.DataFrame([NEW_SUBSCRIBER])[SEGMENT_COLUMNS])
    predicted = int(kmeans.predict(new_row)[0])
    assert by_hand == predicted, "hand assignment disagrees with kmeans.predict"

    assign = pd.DataFrame({
        "segment_id": range(CHOSEN_K),
        "segment_name": [names[i] for i in range(CHOSEN_K)],
        "distance": distances.round(3),
    }).sort_values("distance")
    assign.to_csv(os.path.join(OUT, "new_subscriber_assignment.csv"), index=False)

    print(f"== (b) new subscriber {NEW_SUBSCRIBER} ==")
    print("scaled with the fitted scaler:", dict(zip(SEGMENT_COLUMNS, scaled.round(3))))
    print(assign.to_string(index=False))
    print(f"nearest by hand: segment {by_hand} ({names[by_hand]}); kmeans.predict: segment {predicted} -> agree")


if __name__ == "__main__":
    main()
