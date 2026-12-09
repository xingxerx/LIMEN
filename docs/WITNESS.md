# LIMEN Witness

A receipt you sign yourself proves your run is unchanged since your own key
signed it. Nobody else saw it: it is **self-signed, not witnessed**, and
`limen verify` says so. Signing and checking are both free.

LIMEN Witness is the part only LIMEN can provide: a second signature, made
with the LIMEN Notary key, that a copy of the code cannot produce.

| Tier | What it proves | IBM access needed |
|---|---|---|
| Self-signed (free) | The run is unchanged since your key signed it | None |
| Notary (timestamp) | The receipt existed, exactly as it is, at the time the notary countersigned it | None |
| IBM run witness (coming) | IBM Quantum reported this result for this job, read by the witness itself | A read-only key to your own IBM instance |

The IBM run witness never runs anything. It only reads a job you already
ran on your own IBM account, so it cannot spend your IBM time and LIMEN never
bills IBM usage to anyone.

## Checking a countersignature

Nothing to set up. The LIMEN Notary public keys ship in
`limen/_notary_keys.py`, so the normal check covers it:

```
limen verify receipt_000001_3f9a1c2b7d4e.json --pubkey limen_signing.pub
```

A countersigned receipt shows a witness line such as:

```
  witness      : LIMEN Notary key 0d6249510526fa27, countersigned 2026-12-09 01:33:20 UTC
```

A receipt without one shows:

```
  witness      : none (self-signed, not witnessed); LIMEN Notary can countersign it, see docs/WITNESS.md
```

A countersignature that does not check out makes the whole result INVALID,
with the reason on a `problem` line.

## What the Notary signs

The countersignature is an ML-DSA-65 (FIPS 204) signature over:

- `purpose`: `limen-notary/1`
- the receipt's `payload_sha256` and `chain_sha256`
- the SHA-256 of the receipt's own signature
- the fingerprint of the signer key embedded in the receipt (recomputed, not
  read from the receipt's `key_fingerprint` field)
- `notarized_at` (Unix seconds, the notary's clock) and the notary key id

It is stored next to the receipt's other fields:

```json
"notary": {
  "format": "limen-notary/1",
  "alg": "ML-DSA-65",
  "notary_key": "0d6249510526fa27",
  "notarized_at": 1796780000,
  "signature": "..."
}
```

Changing the payload, chain head, signature, signer key or time breaks it.
The Notary refuses receipts that do not verify on their own and receipts
that are already countersigned.

## What it does not prove

- The Notary does not see your run. A countersignature proves when the
  receipt existed, not what hardware produced it. That is the hardware
  witness tier.
- The time is the notary's own clock.
- The `attestation` field written into receipts is a label only. It is not
  covered by any signature, and `limen verify` never relies on it.

## Key changes

Every key the Notary has used stays listed in `limen/_notary_keys.py`, newest
last, so countersignatures keep verifying after a key change. A countersignature
from a key your LIMEN version does not list is reported by its key id with a
hint to update LIMEN.

## Getting a countersignature

Open an issue at https://github.com/xingxerx/LIMEN/issues titled
"Witness request" with what you need witnessed.
