import pytest

from risk_rules import label_risk, score_transaction


def make_tx(**overrides):
    """A clean, low-risk baseline transaction; override one signal at a time."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(29) == "low"
    assert label_risk(30) == "medium"
    assert label_risk(59) == "medium"
    assert label_risk(60) == "high"
    assert label_risk(75) == "high"


def test_clean_transaction_scores_zero():
    assert score_transaction(make_tx()) == 0


def test_large_amount_adds_risk():
    assert score_transaction(make_tx(amount_usd=1200)) == 25
    assert score_transaction(make_tx(amount_usd=600)) == 10


@pytest.mark.parametrize("device, expected", [(10, 0), (40, 10), (70, 25), (90, 25)])
def test_risky_device_adds_risk(device, expected):
    assert score_transaction(make_tx(device_risk_score=device)) == expected


def test_international_adds_risk():
    assert score_transaction(make_tx(is_international=1)) > score_transaction(make_tx(is_international=0))


@pytest.mark.parametrize("velocity, expected", [(1, 0), (3, 5), (6, 20), (10, 20)])
def test_high_velocity_adds_risk(velocity, expected):
    assert score_transaction(make_tx(velocity_24h=velocity)) == expected


@pytest.mark.parametrize("chargebacks, expected", [(0, 0), (1, 5), (2, 20), (3, 20)])
def test_prior_chargebacks_add_risk(chargebacks, expected):
    assert score_transaction(make_tx(prior_chargebacks=chargebacks)) == expected


def test_new_basic_kyc_account_adds_risk():
    new_basic = make_tx(kyc_level="basic", account_age_days=30)
    assert score_transaction(new_basic) == 10
    # Old account, or fully verified account, gets no extra risk.
    assert score_transaction(make_tx(kyc_level="basic", account_age_days=400)) == 0
    assert score_transaction(make_tx(kyc_level="full", account_age_days=30)) == 0


def test_score_is_capped_at_100():
    worst = make_tx(
        device_risk_score=95, is_international=1, amount_usd=5000,
        velocity_24h=12, failed_logins_24h=9, prior_chargebacks=4,
        kyc_level="basic", account_age_days=5,
    )
    assert score_transaction(worst) == 100


def test_account_takeover_pattern_is_high_risk():
    # Risky device + foreign + rapid-fire + many failed logins, mid-size amount.
    tx = make_tx(device_risk_score=79, is_international=1, amount_usd=150,
                 velocity_24h=7, failed_logins_24h=5)
    assert label_risk(score_transaction(tx)) == "high"


def test_normal_customer_is_low_risk():
    tx = make_tx(device_risk_score=8, amount_usd=45.2)
    assert label_risk(score_transaction(tx)) == "low"
