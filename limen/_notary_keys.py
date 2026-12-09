"""LIMEN Notary PUBLIC keys (ML-DSA-65, base64 raw bytes).

Public by design: they can only check countersignatures, never make them.
The matching private seeds are DPAPI-wrapped on the notary machine and never
committed or shipped. Every key the notary has used stays listed, newest
last, so a countersignature made before a key change keeps verifying.
"""

NOTARY_PUBLIC_KEYS_B64: tuple[str, ...] = (
    # notary key 0d6249510526fa27 (created 2026-12-08)
    (
    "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"
    "RhFNGVnyEbwDyTgHqxg="
    ),
)
