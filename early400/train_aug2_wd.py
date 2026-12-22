"""2차 실험. Aug2, Patience 10에서 Adam의 weight decay만 변경한다."""
from train_early import main

if __name__ == "__main__":
    main(__doc__, output_name="aug2_p10_wd0p0001", weight_decay=1e-4,
         comparison_file="wd_comparison.csv")
