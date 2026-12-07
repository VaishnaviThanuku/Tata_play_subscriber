# Task 3(a): correlation of the viewing columns, pairs above 0.9
import os

from utils import VIEWING
from part_c_common import OUT, load_subscribers


def main():
    os.makedirs(OUT, exist_ok=True)
    corr = load_subscribers()[VIEWING].corr()
    corr.round(3).to_csv(os.path.join(OUT, "viewing_correlation.csv"))

    print("== (a) correlation matrix ==")
    print(corr.round(3).to_string())

    pairs = []
    for i, a in enumerate(VIEWING):
        for b in VIEWING[i + 1:]:
            pairs.append((a, b, corr.loc[a, b]))
    pairs.sort(key=lambda pair: -abs(pair[2]))

    print("pairs with |r| > 0.9:")
    for a, b, r in pairs:
        note = "" if abs(r) > 0.9 else "   (below 0.9)"
        print(f"  {a} - {b}: {r:.3f}{note}")


if __name__ == "__main__":
    main()
