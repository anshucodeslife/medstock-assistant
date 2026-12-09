import pytest

from app.auth import AuthError, SessionManager, extract_bearer


def test_session_token_round_trip() -> None:
    mgr = SessionManager(secret="unit-test-secret-0123456789", ttl_seconds=120)
    token = mgr.issue("pharmacist", "phc-rampur", now=1000)
    claims = mgr.verify(token, now=1050)
    assert claims.role == "pharmacist"
    assert claims.facility_id == "phc-rampur"
    assert claims.exp == 1120


def test_session_token_rejects_tampering_and_expiry() -> None:
    mgr = SessionManager(secret="unit-test-secret-0123456789", ttl_seconds=60)
    token = mgr.issue("district_officer", None, now=1000)
    payload, sig = token.split(".")
    flipped = ("A" if sig[0] != "A" else "B") + sig[1:]
    with pytest.raises(AuthError):
        mgr.verify(f"{payload}.{flipped}", now=1010)
    with pytest.raises(AuthError):
        mgr.verify(token, now=1060)
    with pytest.raises(AuthError):
        mgr.verify("not-a-token", now=1010)
    with pytest.raises(AuthError):
        SessionManager(secret="another-secret-0123456789").verify(token, now=1010)


def test_session_token_rejects_invalid_payload_claims() -> None:
    mgr = SessionManager(secret="unit-test-secret-0123456789", ttl_seconds=60)
    bad_json = "not-json"
    with pytest.raises(AuthError):
        mgr.verify(f"{bad_json}.{mgr._sign(bad_json)}", now=1000)

    from app.auth import _b64_encode

    bad_role = _b64_encode(b'{"role":"admin","facility_id":null,"exp":2000}')
    with pytest.raises(AuthError):
        mgr.verify(f"{bad_role}.{mgr._sign(bad_role)}", now=1000)

    bad_fac = _b64_encode(b'{"role":"pharmacist","facility_id":123,"exp":2000}')
    with pytest.raises(AuthError):
        mgr.verify(f"{bad_fac}.{mgr._sign(bad_fac)}", now=1000)


def test_extract_bearer_validation() -> None:
    assert extract_bearer("Bearer abc.def") == "abc.def"
    assert extract_bearer("bearer xyz") == "xyz"
    with pytest.raises(AuthError):
        extract_bearer(None)
    with pytest.raises(AuthError):
        extract_bearer("Basic abc")
    with pytest.raises(AuthError):
        extract_bearer("Bearer   ")
