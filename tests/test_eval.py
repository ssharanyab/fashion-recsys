from src.eval import apk, mapk


def test_apk_hand_computed():
    # hits at rank 1 and rank 3 -> (1/1 + 2/3) / min(2, 12) = 5/6
    assert abs(apk(["a", "b"], ["a", "x", "b"]) - 5 / 6) < 1e-9


def test_apk_perfect_list_scores_one():
    assert apk(["a", "b"], ["a", "b"]) == 1.0


def test_apk_no_hits():
    assert apk(["a"], ["x", "y"]) == 0.0


def test_apk_duplicates_count_once():
    assert apk(["a"], ["a", "a", "a"]) == 1.0


def test_apk_only_first_k_count():
    preds = ["x"] * 12 + ["a"]  # the hit is at rank 13, outside the top 12
    assert apk(["a"], preds, k=12) == 0.0


def test_mapk_missing_prediction_scores_zero():
    truth = {"c1": ["a"], "c2": ["b"]}
    preds = {"c1": ["a"]}
    assert mapk(truth, preds) == 0.5