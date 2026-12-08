"""Tests for the scoring rules.

Layers:
  1. Boundary tests for every rule (just below / at / above each threshold).
  2. A specification test that re-states the scoring table independently and
     compares it with the code across a large grid of inputs.
  3. Property tests: bounds, monotonicity, "no signal ever lowers risk".
  4. Realistic business scenarios.
"""
import itertools

import numpy as np
import pytest

from conftest import make_tx
from risk_rules import label_risk, score_transaction

# --------------------------------------------------------------------------
# 1. Boundaries, one rule at a time
# --------------------------------------------------------------------------

DEVICE_CASES = [(0, 0), (39, 0), (40, 10), (69, 10), (70, 25), (100, 25)]
AMOUNT_CASES = [(0, 0), (499.99, 0), (500, 10), (999.99, 10), (1000, 25), (50000, 25)]
VELOCITY_CASES = [(0, 0), (2, 0), (3, 5), (5, 5), (6, 20), (50, 20)]
LOGIN_CASES = [(0, 0), (1, 0), (2, 10), (4, 10), (5, 20), (50, 20)]
CHARGEBACK_CASES = [(0, 0), (1, 5), (2, 20), (3, 20), (10, 20)]


@pytest.mark.parametrize("value, points", DEVICE_CASES)
def test_device_risk_points(value, points):
    assert score_transaction(make_tx(device_risk_score=value)) == points


@pytest.mark.parametrize("value, points", AMOUNT_CASES)
def test_amount_points(value, points):
    assert score_transaction(make_tx(amount_usd=value)) == points


@pytest.mark.parametrize("value, points", VELOCITY_CASES)
def test_velocity_points(value, points):
    assert score_transaction(make_tx(velocity_24h=value)) == points


@pytest.mark.parametrize("value, points", LOGIN_CASES)
def test_failed_login_points(value, points):
    assert score_transaction(make_tx(failed_logins_24h=value)) == points


@pytest.mark.parametrize("value, points", CHARGEBACK_CASES)
def test_prior_chargeback_points(value, points):
    assert score_transaction(make_tx(prior_chargebacks=value)) == points


def test_international_points():
    assert score_transaction(make_tx(is_international=0)) == 0
    assert score_transaction(make_tx(is_international=1)) == 15


@pytest.mark.parametrize(
    "kyc, age, points",
    [
        ("basic", 0, 10),
        ("basic", 89, 10),
        ("basic", 90, 0),      # exactly 90 days is no longer "new"
        ("basic", 720, 0),
        ("full", 0, 0),        # verified accounts are not penalized
        ("full", 89, 0),
        ("full", 720, 0),
    ],
)
def test_new_basic_kyc_account_points(kyc, age, points):
    assert score_transaction(make_tx(kyc_level=kyc, account_age_days=age)) == points


def test_account_fields_are_optional():
    """Callers that only pass transaction fields must still work."""
    assert score_transaction(make_tx()) == 0
    assert score_transaction(make_tx(kyc_level="basic")) == 0       # no age -> no penalty
    assert score_transaction(make_tx(account_age_days=5)) == 0      # no kyc -> no penalty


@pytest.mark.parametrize(
    "field",
    ["device_risk_score", "is_international", "amount_usd",
     "velocity_24h", "failed_logins_24h", "prior_chargebacks"],
)
def test_missing_required_field_raises(field):
    tx = make_tx()
    del tx[field]
    with pytest.raises(KeyError):
        score_transaction(tx)


# --------------------------------------------------------------------------
# label_risk
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "score, label",
    [(0, "low"), (29, "low"), (30, "medium"), (59, "medium"),
     (60, "high"), (100, "high")],
)
def test_label_thresholds(score, label):
    assert label_risk(score) == label


def test_label_is_monotonic_in_score():
    order = {"low": 0, "medium": 1, "high": 2}
    ranks = [order[label_risk(s)] for s in range(0, 101)]
    assert ranks == sorted(ranks)


def test_label_covers_every_score_with_a_valid_value():
    assert {label_risk(s) for s in range(0, 101)} == {"low", "medium", "high"}


# --------------------------------------------------------------------------
# 2. Specification test: independent restatement of the scoring table
# --------------------------------------------------------------------------

def expected_score(device, intl, amount, velocity, logins, chargebacks, kyc, age):
    """Written separately from the production code on purpose."""
    pts = 0
    pts += 25 if device >= 70 else 10 if device >= 40 else 0
    pts += 15 if intl else 0
    pts += 25 if amount >= 1000 else 10 if amount >= 500 else 0
    pts += 20 if velocity >= 6 else 5 if velocity >= 3 else 0
    pts += 20 if logins >= 5 else 10 if logins >= 2 else 0
    pts += 20 if chargebacks >= 2 else 5 if chargebacks == 1 else 0
    pts += 10 if (kyc == "basic" and age < 90) else 0
    return min(pts, 100)


GRID = dict(
    device=[0, 39, 40, 69, 70, 100],
    intl=[0, 1],
    amount=[0, 499.99, 500, 999.99, 1000, 5000],
    velocity=[0, 2, 3, 5, 6, 20],
    logins=[0, 1, 2, 4, 5, 20],
    chargebacks=[0, 1, 2, 5],
    kyc=["basic", "full"],
    age=[0, 89, 90, 400],
)


def _all_combinations():
    keys = list(GRID)
    for combo in itertools.product(*GRID.values()):
        yield dict(zip(keys, combo))


def _to_tx(c):
    return make_tx(
        device_risk_score=c["device"], is_international=c["intl"],
        amount_usd=c["amount"], velocity_24h=c["velocity"],
        failed_logins_24h=c["logins"], prior_chargebacks=c["chargebacks"],
        kyc_level=c["kyc"], account_age_days=c["age"],
    )


def test_code_matches_independent_specification_on_full_grid():
    mismatches = []
    for c in _all_combinations():
        got = score_transaction(_to_tx(c))
        want = expected_score(**c)
        if got != want:
            mismatches.append((c, got, want))
            if len(mismatches) >= 5:
                break
    assert not mismatches, mismatches


# --------------------------------------------------------------------------
# 3. Properties
# --------------------------------------------------------------------------

def test_score_always_an_int_between_0_and_100():
    for c in _all_combinations():
        s = score_transaction(_to_tx(c))
        assert isinstance(s, int)
        assert 0 <= s <= 100


@pytest.mark.parametrize(
    "field, low_value, high_value",
    [
        ("device_risk_score", 10, 90),
        ("is_international", 0, 1),
        ("amount_usd", 10, 5000),
        ("velocity_24h", 1, 10),
        ("failed_logins_24h", 0, 8),
        ("prior_chargebacks", 0, 3),
    ],
)
def test_worse_signal_never_lowers_score(field, low_value, high_value):
    """Regression guard for the original bug: risk signals were inverted."""
    base = make_tx()
    base_score = score_transaction({**base, field: low_value})
    worse_score = score_transaction({**base, field: high_value})
    assert worse_score > base_score


def test_no_single_signal_can_reduce_score_below_a_clean_transaction():
    clean = score_transaction(make_tx())
    for field, values in [
        ("device_risk_score", [0, 40, 70, 100]),
        ("is_international", [0, 1]),
        ("amount_usd", [0, 500, 1000, 9999]),
        ("velocity_24h", [0, 3, 6, 30]),
        ("failed_logins_24h", [0, 2, 5, 30]),
        ("prior_chargebacks", [0, 1, 2, 9]),
    ]:
        for v in values:
            assert score_transaction(make_tx(**{field: v})) >= clean, (field, v)


def test_score_is_monotonic_in_each_numeric_field():
    """Walk each numeric field upward; score must never decrease."""
    ranges = {
        "device_risk_score": range(0, 101, 5),
        "amount_usd": range(0, 3001, 50),
        "velocity_24h": range(0, 21),
        "failed_logins_24h": range(0, 21),
        "prior_chargebacks": range(0, 8),
    }
    # Start from a mid-risk base so the 100 cap is not hit prematurely.
    for field, values in ranges.items():
        scores = [score_transaction(make_tx(**{field: v})) for v in values]
        assert scores == sorted(scores), field


def test_signals_stack_additively_before_the_cap():
    s = score_transaction(make_tx(device_risk_score=45, is_international=1, amount_usd=600))
    assert s == 10 + 15 + 10


def test_cap_holds_when_raw_points_exceed_100():
    worst = make_tx(
        device_risk_score=100, is_international=1, amount_usd=10_000,
        velocity_24h=50, failed_logins_24h=50, prior_chargebacks=9,
        kyc_level="basic", account_age_days=1,
    )
    assert score_transaction(worst) == 100  # raw total would be 135


def test_scoring_does_not_mutate_input():
    tx = make_tx(device_risk_score=80)
    snapshot = dict(tx)
    score_transaction(tx)
    assert tx == snapshot


def test_accepts_numpy_scalars_and_returns_python_int():
    tx = {
        "device_risk_score": np.int64(80),
        "is_international": np.int64(1),
        "amount_usd": np.float64(1250.0),
        "velocity_24h": np.int64(6),
        "failed_logins_24h": np.int64(5),
        "prior_chargebacks": np.int64(0),
    }
    s = score_transaction(tx)
    assert isinstance(s, int)
    assert s == 100


# --------------------------------------------------------------------------
# 4. Business scenarios taken from the sample data
# --------------------------------------------------------------------------

def test_account_takeover_pattern_is_high_risk():
    tx = make_tx(device_risk_score=79, is_international=1, amount_usd=150,
                 velocity_24h=7, failed_logins_24h=5)
    assert label_risk(score_transaction(tx)) == "high"


def test_low_value_but_extreme_behavior_is_still_high():
    """A $49.99 gaming purchase can be fraud: behavior matters more than size."""
    tx = make_tx(device_risk_score=72, is_international=1, amount_usd=49.99,
                 velocity_24h=9, failed_logins_24h=7, prior_chargebacks=3)
    assert label_risk(score_transaction(tx)) == "high"


def test_large_purchase_alone_is_medium_not_high():
    """Big, otherwise-clean purchases go to review but are not auto-blocked."""
    tx = make_tx(amount_usd=2400, device_risk_score=55)
    assert label_risk(score_transaction(tx)) == "medium"


def test_ordinary_customer_is_low_risk():
    tx = make_tx(device_risk_score=8, amount_usd=45.20)
    assert label_risk(score_transaction(tx)) == "low"


def test_repeat_chargeback_customer_with_small_clean_purchase_stays_low():
    tx = make_tx(amount_usd=14.99, device_risk_score=12, prior_chargebacks=2)
    assert label_risk(score_transaction(tx)) == "low"


def test_international_alone_does_not_trigger_medium():
    assert label_risk(score_transaction(make_tx(is_international=1))) == "low"


def test_new_basic_account_pushes_borderline_case_into_high():
    borderline = make_tx(device_risk_score=68, is_international=1, amount_usd=620,
                         velocity_24h=5, failed_logins_24h=3)
    assert label_risk(score_transaction(borderline)) == "medium"
    with_account = {**borderline, "kyc_level": "basic", "account_age_days": 31}
    assert label_risk(score_transaction(with_account)) == "high"
