"""Tests for the scoring pipeline and the business summary."""
import subprocess
import sys

import pandas as pd
import pytest

from analyze_fraud import load_inputs, main, score_transactions, summarize_results
from conftest import make_account, make_transaction_row


def scored_frame(rows):
    """Build a tiny already-scored frame for summarize_results tests."""
    return pd.DataFrame(rows, columns=["transaction_id", "amount_usd", "risk_label"])


def chargebacks(*pairs):
    return pd.DataFrame(pairs, columns=["transaction_id", "loss_amount_usd"])


# --------------------------------------------------------------------------
# score_transactions
# --------------------------------------------------------------------------

def test_scoring_adds_score_and_label_columns_without_dropping_rows():
    tx = pd.DataFrame([make_transaction_row(1), make_transaction_row(2, amount_usd=1500)])
    out = score_transactions(tx, pd.DataFrame([make_account(1)]))
    assert len(out) == 2
    assert {"risk_score", "risk_label"} <= set(out.columns)
    assert out["risk_score"].between(0, 100).all()


def test_labels_agree_with_scores():
    tx = pd.DataFrame([
        make_transaction_row(1),
        make_transaction_row(2, device_risk_score=80, is_international=1,
                             velocity_24h=7, failed_logins_24h=5),
    ])
    out = score_transactions(tx, pd.DataFrame([make_account(1)])).set_index("transaction_id")
    assert out.loc[1, "risk_label"] == "low"
    assert out.loc[2, "risk_label"] == "high"


def test_account_data_reaches_the_scorer_through_the_merge():
    """Integration check: KYC/age/chargeback history come from accounts.csv."""
    tx = pd.DataFrame([make_transaction_row(1, account_id=1), make_transaction_row(2, account_id=2)])
    accounts = pd.DataFrame([
        make_account(1, kyc_level="full", account_age_days=500, prior_chargebacks=0),
        make_account(2, kyc_level="basic", account_age_days=20, prior_chargebacks=2),
    ])
    out = score_transactions(tx, accounts).set_index("transaction_id")
    assert out.loc[1, "risk_score"] == 0
    assert out.loc[2, "risk_score"] == 20 + 10   # chargebacks + new/basic account


def test_same_transaction_scores_higher_for_riskier_account():
    row = make_transaction_row
    tx = pd.DataFrame([row(1, account_id=1), row(2, account_id=2)])
    accounts = pd.DataFrame([make_account(1), make_account(2, prior_chargebacks=1)])
    out = score_transactions(tx, accounts).set_index("transaction_id")
    assert out.loc[2, "risk_score"] > out.loc[1, "risk_score"]


def test_scoring_is_deterministic():
    tx = pd.DataFrame([make_transaction_row(i, device_risk_score=10 * i) for i in range(1, 9)])
    acct = pd.DataFrame([make_account(1)])
    a = score_transactions(tx, acct)
    b = score_transactions(tx, acct)
    pd.testing.assert_frame_equal(a, b)


# --------------------------------------------------------------------------
# summarize_results: exact answers on tiny hand-checkable data
# --------------------------------------------------------------------------

def test_summary_counts_amounts_and_losses_per_bucket():
    scored = scored_frame([
        (1, 100.0, "high"), (2, 300.0, "high"),
        (3, 50.0, "medium"),
        (4, 10.0, "low"), (5, 20.0, "low"), (6, 30.0, "low"),
    ])
    cb = chargebacks((1, 100.0), (2, 280.0), (5, 20.0))
    s = summarize_results(scored, cb).set_index("risk_label")

    assert s.loc["high", "transactions"] == 2
    assert s.loc["high", "total_amount_usd"] == 400.0
    assert s.loc["high", "avg_amount_usd"] == 200.0
    assert s.loc["high", "chargebacks"] == 2
    assert s.loc["high", "fraud_loss_usd"] == 380.0
    assert s.loc["high", "chargeback_rate"] == 1.0

    assert s.loc["medium", "chargebacks"] == 0
    assert s.loc["medium", "fraud_loss_usd"] == 0
    assert s.loc["medium", "chargeback_rate"] == 0

    assert s.loc["low", "transactions"] == 3
    assert s.loc["low", "chargebacks"] == 1
    assert s.loc["low", "fraud_loss_usd"] == 20.0
    assert s.loc["low", "chargeback_rate"] == pytest.approx(1 / 3)


def test_summary_rows_are_ordered_high_medium_low():
    scored = scored_frame([(1, 1.0, "low"), (2, 1.0, "high"), (3, 1.0, "medium")])
    s = summarize_results(scored, chargebacks())
    assert s["risk_label"].tolist() == ["high", "medium", "low"]


def test_summary_only_lists_buckets_that_have_transactions():
    scored = scored_frame([(1, 5.0, "low"), (2, 7.0, "low")])
    s = summarize_results(scored, chargebacks())
    assert s["risk_label"].tolist() == ["low"]


def test_summary_with_no_chargebacks_reports_zero_not_blank():
    scored = scored_frame([(1, 5.0, "low"), (2, 900.0, "high")])
    s = summarize_results(scored, chargebacks())
    assert (s["chargebacks"] == 0).all()
    assert (s["fraud_loss_usd"] == 0).all()
    assert (s["chargeback_rate"] == 0).all()
    assert not s.isna().any().any()


def test_chargebacks_for_unknown_transactions_are_ignored():
    scored = scored_frame([(1, 100.0, "high")])
    cb = chargebacks((1, 100.0), (999, 5000.0))
    s = summarize_results(scored, cb).set_index("risk_label")
    assert s.loc["high", "chargebacks"] == 1
    assert s.loc["high", "fraud_loss_usd"] == 100.0


def test_summary_totals_reconcile_with_inputs():
    scored = scored_frame([(i, float(i), lbl) for i, lbl in
                           enumerate(["high", "medium", "low", "low", "high", "medium"], start=1)])
    cb = chargebacks((1, 1.0), (3, 3.0))
    s = summarize_results(scored, cb)
    assert s["transactions"].sum() == len(scored)
    assert s["total_amount_usd"].sum() == scored["amount_usd"].sum()
    assert s["chargebacks"].sum() == len(cb)
    assert s["fraud_loss_usd"].sum() == cb["loss_amount_usd"].sum()


def test_summary_does_not_mutate_its_inputs():
    scored = scored_frame([(1, 100.0, "high"), (2, 5.0, "low")])
    cb = chargebacks((1, 100.0))
    scored_copy, cb_copy = scored.copy(), cb.copy()
    summarize_results(scored, cb)
    pd.testing.assert_frame_equal(scored, scored_copy)
    pd.testing.assert_frame_equal(cb, cb_copy)


@pytest.mark.xfail(strict=True, reason="duplicate chargeback rows for one transaction inflate counts and losses")
def test_duplicate_chargeback_rows_are_not_double_counted():
    scored = scored_frame([(1, 100.0, "high"), (2, 10.0, "low")])
    cb = chargebacks((1, 100.0), (1, 100.0))
    s = summarize_results(scored, cb).set_index("risk_label")
    assert s.loc["high", "chargebacks"] == 1
    assert s.loc["high", "chargeback_rate"] <= 1.0


@pytest.mark.xfail(strict=True, reason="a transaction with no matching account gets no account-based risk, so it scores the same as a verified, clean account")
def test_transaction_with_unknown_account_is_riskier_than_a_verified_clean_account():
    row = make_transaction_row
    tx = pd.DataFrame([row(1, account_id=1), row(2, account_id=999)])
    out = score_transactions(tx, pd.DataFrame([make_account(1, kyc_level="full")]))
    out = out.set_index("transaction_id")
    assert out.loc[2, "risk_score"] > out.loc[1, "risk_score"]


# --------------------------------------------------------------------------
# End-to-end on the real CSV files
# --------------------------------------------------------------------------

@pytest.mark.integration
def test_load_inputs_returns_the_three_tables():
    accounts, transactions, chargebacks_df = load_inputs()
    assert len(accounts) == 12
    assert len(transactions) == 20
    assert len(chargebacks_df) == 8
    assert {"account_id", "kyc_level"} <= set(accounts.columns)
    assert {"transaction_id", "amount_usd"} <= set(transactions.columns)
    assert {"transaction_id", "loss_amount_usd"} <= set(chargebacks_df.columns)


@pytest.fixture(scope="module")
def real_scored(real_transactions, real_accounts):
    return score_transactions(real_transactions, real_accounts)


@pytest.mark.integration
def test_every_known_fraud_transaction_is_labeled_high(real_scored, real_chargebacks):
    fraud_ids = set(real_chargebacks["transaction_id"])
    labels = real_scored.set_index("transaction_id").loc[sorted(fraud_ids), "risk_label"]
    assert (labels == "high").all(), labels[labels != "high"].to_dict()


@pytest.mark.integration
def test_no_legitimate_transaction_is_labeled_high(real_scored, real_chargebacks):
    legit = real_scored[~real_scored["transaction_id"].isin(real_chargebacks["transaction_id"])]
    assert (legit["risk_label"] != "high").all()


@pytest.mark.integration
def test_all_fraud_dollars_are_in_the_high_bucket(real_scored, real_chargebacks):
    s = summarize_results(real_scored, real_chargebacks).set_index("risk_label")
    assert s.loc["high", "fraud_loss_usd"] == pytest.approx(real_chargebacks["loss_amount_usd"].sum())
    assert s.loc["high", "chargeback_rate"] == 1.0
    assert s.loc["low", "chargebacks"] == 0


@pytest.mark.integration
def test_high_bucket_catches_more_fraud_per_transaction_than_low(real_scored, real_chargebacks):
    s = summarize_results(real_scored, real_chargebacks).set_index("risk_label")
    assert s.loc["high", "chargeback_rate"] > s.loc["medium", "chargeback_rate"] >= s.loc["low", "chargeback_rate"]


@pytest.mark.integration
def test_real_summary_reconciles(real_scored, real_chargebacks, real_transactions):
    s = summarize_results(real_scored, real_chargebacks)
    assert s["transactions"].sum() == len(real_transactions)
    assert s["total_amount_usd"].sum() == pytest.approx(real_transactions["amount_usd"].sum())
    assert s["chargebacks"].sum() == len(real_chargebacks)


@pytest.mark.integration
def test_main_prints_both_report_sections_with_riskiest_first(capsys):
    main()
    out = capsys.readouterr().out
    assert "Top 10 scored transactions" in out
    assert "Risk summary" in out
    assert "fraud_loss_usd" in out
    # The first data row of the Top-10 table must carry the maximum score (100).
    top_block = out.split("Top 10 scored transactions")[1].split("Risk summary")[0]
    first_row = [ln for ln in top_block.splitlines() if ln.strip()][1]
    assert first_row.split()[-2] == "100"


@pytest.mark.integration
def test_main_top_table_shows_exactly_ten_transactions(capsys):
    main()
    out = capsys.readouterr().out
    top_block = out.split("Top 10 scored transactions")[1].split("Risk summary")[0]
    rows = [ln for ln in top_block.splitlines() if ln.strip()]
    assert len(rows) == 1 + 10  # header + 10 data rows


@pytest.mark.integration
def test_script_runs_from_the_command_line(root_dir):
    """The README says: python src/analyze_fraud.py"""
    result = subprocess.run(
        [sys.executable, "src/analyze_fraud.py"],
        cwd=root_dir, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "Risk summary" in result.stdout
