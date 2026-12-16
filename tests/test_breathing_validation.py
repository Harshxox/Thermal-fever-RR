import pytest

from breathing_validation import timed_counts, validation_summary


def test_validation_uses_accepted_estimates_and_independent_counts_over_same_window(tmp_path):
    references = tmp_path / "counts.csv"
    references.write_text("recording,start_s,end_s,breath_count\n"
                          "a,1.5,31.5,8\nb,1.5,31.5,8\nc,0,30,8\nd,1.5,31.5,\n"
                          "e,1.5,31.5,8\ne,1.5,31.5,6\nf,1.5,31.5,-1\n")
    results = tmp_path / "results.csv"
    results.write_text("recording,split,quality,analyzed_seconds,usable_rr_br_min\n"
                       "a,test,usable,30,15\nb,test,review,30,\nc,test,usable,30,12\n"
                       "d,test,usable,30,15\ne,test,usable,30,16\nf,training,usable,30,15\n")
    summary = validation_summary(results, timed_counts(references))
    assert summary["test"] == {"clips": 5, "accepted": 4, "matched": 2, "paired": 1,
                               "mae_br_min": pytest.approx(1)}
    assert summary["training"]["mae_br_min"] is None
