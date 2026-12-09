"""LIMEN Notary countersignatures: offline check, tamper detection, key list,
receipts made before the change, and the limen verify witness line."""

import base64
import json

import pytest

pqc = pytest.importorskip("limen.security.pqc", exc_type=ImportError)

from limen.notary import (  # noqa: E402
    NOTARY_FIELD,
    _fingerprint,
    check_notary,
    known_notary_keys,
    notarize,
)
from limen.receipt import (  # noqa: E402
    ATTESTATION_SELF,
    SigningRouterMemory,
    build_receipt,
    main,
    verify_receipt,
)


@pytest.fixture
def receipt(tmp_path):
    key = pqc.generate_signing_key()
    mem = SigningRouterMemory(tmp_path / "m.sqlite3", signing_key=key)
    try:
        entry = mem.append_certificate({"energy": -3.0, "backend": "sim"}, backend="sim")
    finally:
        mem.close()
    return build_receipt(entry, key.public_key())


@pytest.fixture
def notary():
    key = pqc.generate_signing_key()
    raw = pqc.public_key_to_bytes(key.public_key())
    return key, {_fingerprint(raw): raw}


def test_shipped_notary_key_list_loads():
    keys = known_notary_keys()
    assert keys, "limen/_notary_keys.py lists no notary key"
    for fp, raw in keys.items():
        assert _fingerprint(raw) == fp
        pqc.public_key_from_bytes(raw)  # every listed key must parse


def test_countersign_roundtrip(receipt, notary):
    key, trusted = notary
    signed = notarize(receipt, key, notarized_at=1796780000)
    check = check_notary(signed, trusted)
    assert check.present and check.ok, check.reasons
    assert check.notarized_at == 1796780000
    assert verify_receipt(signed).ok  # the receipt's own signature is untouched


def test_no_countersignature_is_not_present(receipt, notary):
    _, trusted = notary
    check = check_notary(receipt, trusted)
    assert not check.present and not check.ok


@pytest.mark.parametrize(
    "field,value",
    [
        ("payload_sha256", "0" * 64),
        ("chain_sha256", "1" * 64),
        ("signature", "AAAA"),
    ],
)
def test_changed_receipt_breaks_the_countersignature(receipt, notary, field, value):
    key, trusted = notary
    signed = notarize(receipt, key)
    signed[field] = value
    assert not check_notary(signed, trusted).ok


def test_changed_time_or_swapped_signer_key_is_caught(receipt, notary):
    key, trusted = notary
    signed = notarize(receipt, key)
    later = json.loads(json.dumps(signed))
    later[NOTARY_FIELD]["notarized_at"] += 1
    assert not check_notary(later, trusted).ok
    other = pqc.generate_signing_key().public_key()
    swapped = dict(signed, public_key=base64.b64encode(pqc.public_key_to_bytes(other)).decode())
    assert not check_notary(swapped, trusted).ok


def test_unknown_notary_key_is_named(receipt):
    stranger = pqc.generate_signing_key()
    signed = notarize(receipt, stranger)
    check = check_notary(signed, {})
    assert check.present and not check.ok
    assert any("does not know" in r for r in check.reasons)


def test_notary_refuses_broken_or_already_countersigned_receipts(receipt, notary):
    key, _ = notary
    broken = dict(receipt, payload={"edited": True})
    with pytest.raises(ValueError, match="does not verify"):
        notarize(broken, key)
    with pytest.raises(ValueError, match="already countersigned"):
        notarize(notarize(receipt, key), key)


def test_receipt_from_before_the_change_still_verifies(receipt):
    old = dict(receipt)
    old.pop("attestation")  # 0.9.3 receipts have no attestation field
    assert verify_receipt(old).ok
    assert not check_notary(old).present


def test_garbage_never_raises():
    for bad in (None, 3, "x", {}, {NOTARY_FIELD: None}, {NOTARY_FIELD: {"format": "limen-notary/1"}}):
        check_notary(bad)


def _write(tmp_path, doc):
    path = tmp_path / "r.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def test_cli_says_self_signed_when_not_countersigned(receipt, tmp_path, capsys):
    assert main(["verify", _write(tmp_path, receipt)]) == 0
    out = capsys.readouterr().out
    assert "VALID" in out and f"none ({ATTESTATION_SELF})" in out


def test_cli_shows_valid_countersignature(receipt, notary, tmp_path, capsys, monkeypatch):
    key, trusted = notary
    monkeypatch.setattr("limen.notary.known_notary_keys", lambda: trusted)
    assert main(["verify", _write(tmp_path, notarize(receipt, key, notarized_at=1796780000))]) == 0
    out = capsys.readouterr().out
    fp = next(iter(trusted))
    assert f"LIMEN Notary key {fp}, countersigned 2026-12-09 01:33:20 UTC" in out


def test_cli_fails_on_forged_countersignature(receipt, notary, tmp_path, capsys, monkeypatch):
    key, trusted = notary
    monkeypatch.setattr("limen.notary.known_notary_keys", lambda: trusted)
    forged = notarize(receipt, key)
    forged[NOTARY_FIELD]["notarized_at"] -= 3600
    assert main(["verify", _write(tmp_path, forged)]) == 1
    out = capsys.readouterr().out
    assert "INVALID" in out and "notary:" in out
