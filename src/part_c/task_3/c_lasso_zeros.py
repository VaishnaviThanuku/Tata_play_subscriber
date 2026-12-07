# Task 3(c): features whose Lasso coefficient is exactly zero
import os

import pandas as pd

import utils  # noqa: F401
from part_c_common import OUT


def main():
    coefs = pd.read_csv(os.path.join(OUT, "spend_coefficients.csv"), index_col="feature")
    zero = coefs.index[coefs["Lasso"] == 0].tolist()
    pd.Series(zero, name="feature").to_csv(os.path.join(OUT, "lasso_zero_coefficients.csv"), index=False)

    print("== (c) Lasso coefficients (standardised features) ==")
    print(coefs["Lasso"].to_string())
    print(f"\nexactly zero: {zero}")


if __name__ == "__main__":
    main()
