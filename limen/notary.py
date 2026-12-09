# Copyright (C) 2026 xingxerx / CGX
#
# Licensed under the Elastic License 2.0 (ELv2); you may not use this file
# except in compliance with the License. See the LICENSE file in the
# repository root for the full terms.

"""LIMEN Notary countersignatures on run receipts.

A receipt you sign yourself (``limen keygen`` + :func:`limen.receipt.run_signed`)
proves the run is unchanged since *your* key signed it. Nobody else saw it:
it is self-signed, not witnessed.

LIMEN Notary adds a second signature, made with the LIMEN Notary key, over
the receipt's payload hash, chain head, signature and signer key, plus the
time the notary saw it. That proves the receipt already existed, exactly as
it is, at that time. It does not prove what ran on which hardware; that is
the IBM run witness tier (see docs/WITNESS.md).

Checking is offline and free: the Notary public keys ship in
:mod:`limen._notary_keys`. Every key the Notary has used stays in that list,
so an old countersignature keeps verifying after a key change.

Making a countersignature needs the Notary private key, which never ships.
:func:`notarize` is here so the format has one definition; it is only
useful to whoever holds that key.
"""

from __future__ import annotations

import base64
import hashlib
import time
from dataclasses import dataclass, field
from typing import Any

NOTARY_FORMAT = "limen-notary/1"
NOTARY_ALG = "ML-DSA-65"
NOTARY_FIELD = "notary"

_PQC_HINT = "checking a notary countersignature needs: pip install limen-compiler[pqc]"


def _fingerprint(raw_public_key: bytes) -> str:
    # Same id scheme as limen.receipt.key_fingerprint (first 16 hex chars of SHA-256).
    return hashlib.sha256(raw_public_key).hexdigest()[:16]


def known_notary_keys() -> dict[str, bytes]:
    """Fingerprint -> raw public key for every LIMEN Notary key this version trusts."""
    from limen._notary_keys import NOTARY_PUBLIC_KEYS_B64

    keys: dict[str, bytes] = {}
    for b64 in NOTARY_PUBLIC_KEYS_B64:
        raw = base64.b64decode(b64, validate=True)
        keys[_fingerprint(raw)] = raw
    return keys


def countersign_message(receipt: dict[str, Any], notarized_at: int, notary_key: str) -> dict[str, Any]:
    """The exact object the Notary signs. Built from the receipt itself, so
    changing the payload, chain head, signature or signer key breaks it.
    The signer's fingerprint is recomputed from the embedded public key, not
    taken from the receipt's own ``key_fingerprint`` field."""
    signer_raw = base64.b64decode(receipt["public_key"], validate=True)
    return {
        "purpose": NOTARY_FORMAT,
        "payload_sha256": receipt["payload_sha256"],
        "chain_sha256": receipt["chain_sha256"],
        "receipt_signature_sha256": hashlib.sha256(receipt["signature"].encode("ascii")).hexdigest(),
        "receipt_signer": _fingerprint(signer_raw),
        "notarized_at": int(notarized_at),
        "notary_key": notary_key,
    }


@dataclass
class NotaryCheck:
    """Outcome of :func:`check_notary`. ``present`` False means no countersignature."""

    present: bool
    ok: bool = False
    notary_fingerprint: str | None = None
    notarized_at: int | None = None
    reasons: list[str] = field(default_factory=list)


def check_notary(receipt: Any, trusted: dict[str, bytes] | None = None) -> NotaryCheck:
    """Check a receipt's LIMEN Notary countersignature offline. Never raises.

    *trusted* maps fingerprint -> raw public key; by default the keys shipped
    with this LIMEN version.
    """
    if not isinstance(receipt, dict) or NOTARY_FIELD not in receipt:
        return NotaryCheck(present=False)
    res = NotaryCheck(present=True)
    block = receipt[NOTARY_FIELD]
    if not isinstance(block, dict) or block.get("format") != NOTARY_FORMAT:
        res.reasons.append(f"countersignature is not a {NOTARY_FORMAT} block")
        return res
    if block.get("alg") != NOTARY_ALG:
        res.reasons.append(f"countersignature algorithm is {block.get('alg')!r}, expected {NOTARY_ALG}")
        return res
    fp, at, sig = block.get("notary_key"), block.get("notarized_at"), block.get("signature")
    if not isinstance(fp, str) or not isinstance(at, int) or isinstance(at, bool) or not isinstance(sig, str):
        res.reasons.append("countersignature fields are missing or malformed (notary_key, notarized_at, signature)")
        return res
    res.notary_fingerprint, res.notarized_at = fp, at

    try:
        keys = known_notary_keys() if trusted is None else trusted
    except (ImportError, ValueError) as exc:  # a broken key list must not look like a forgery
        res.reasons.append(f"cannot read the shipped notary keys: {exc}")
        return res
    raw = keys.get(fp)
    if raw is None:
        res.reasons.append(f"countersigned by notary key {fp}, which this LIMEN version does not know (update LIMEN?)")
        return res

    try:
        from limen.security import pqc
    except ImportError:
        res.reasons.append(_PQC_HINT)
        return res
    try:
        message = countersign_message(receipt, at, fp)
    except (KeyError, ValueError, TypeError, AttributeError):
        res.reasons.append("receipt fields the countersignature covers are missing or malformed")
        return res
    if pqc.verify_json(pqc.public_key_from_bytes(raw), message, sig):
        res.ok = True
    else:
        res.reasons.append("countersignature does not verify (receipt or countersignature changed after notarizing)")
    return res


def notarize(receipt: dict[str, Any], notary_private_key: Any, notarized_at: int | None = None) -> dict[str, Any]:
    """Return a copy of *receipt* with a LIMEN Notary countersignature.

    Refuses a receipt that does not verify on its own, or one that is
    already countersigned, so the Notary never vouches for a broken file.
    """
    from limen.receipt import verify_receipt
    from limen.security import pqc

    if NOTARY_FIELD in receipt:
        raise ValueError("receipt is already countersigned")
    check = verify_receipt(receipt)
    if not check.ok:
        raise ValueError("receipt does not verify, not countersigning: " + "; ".join(check.reasons))
    raw = pqc.public_key_to_bytes(notary_private_key.public_key())
    fp = _fingerprint(raw)
    at = int(time.time()) if notarized_at is None else int(notarized_at)
    signature = pqc.sign_json(notary_private_key, countersign_message(receipt, at, fp))
    out = dict(receipt)
    out[NOTARY_FIELD] = {
        "format": NOTARY_FORMAT,
        "alg": NOTARY_ALG,
        "notary_key": fp,
        "notarized_at": at,
        "signature": signature,
    }
    return out
