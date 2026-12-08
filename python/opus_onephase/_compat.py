"""Standalone stand-ins for the two helpers the solver used from the wider research tree.

* ``resolve_asset(key)``: external binaries and databases are located through ``BM_<KEY>`` environment
  variables (for example ``BM_BM_SCG_M4=/path/to/bm-scg-m4``, ``BM_SCG_PFAM_HMM=...``, ``BM_SCG_TIGR_HMM=...``).
* ``INLOOP_BAC60`` / ``INLOOP_AR26``: the in-loop half of a deterministic, hash-ranked 50/50 split of the GTDB
  bac120 / ar53 single-copy marker sets.  The solver only ever sees this half; the other half is reserved for
  scoring, so the solver's marker signal and the evaluation markers never overlap.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

_HASH_SALT = "bettercheck_v1_1_marker_split_v1"

_BAC120_RAW: Tuple[str, ...] = (
    "PF00380", "PF00410", "PF00466", "PF01025", "PF02576", "PF03726",
    "TIGR00006", "TIGR00019", "TIGR00020", "TIGR00029", "TIGR00043", "TIGR00054",
    "TIGR00059", "TIGR00061", "TIGR00064", "TIGR00065", "TIGR00082", "TIGR00083",
    "TIGR00084", "TIGR00086", "TIGR00088", "TIGR00090", "TIGR00092", "TIGR00095",
    "TIGR00115", "TIGR00116", "TIGR00138", "TIGR00158", "TIGR00166", "TIGR00168",
    "TIGR00186", "TIGR00194", "TIGR00250", "TIGR00337", "TIGR00344", "TIGR00362",
    "TIGR00382", "TIGR00392", "TIGR00396", "TIGR00398", "TIGR00414", "TIGR00416",
    "TIGR00420", "TIGR00431", "TIGR00435", "TIGR00436", "TIGR00442", "TIGR00445",
    "TIGR00456", "TIGR00459", "TIGR00460", "TIGR00468", "TIGR00472", "TIGR00487",
    "TIGR00496", "TIGR00539", "TIGR00580", "TIGR00593", "TIGR00615", "TIGR00631",
    "TIGR00634", "TIGR00635", "TIGR00643", "TIGR00663", "TIGR00717", "TIGR00755",
    "TIGR00810", "TIGR00922", "TIGR00928", "TIGR00959", "TIGR00963", "TIGR00964",
    "TIGR00967", "TIGR01009", "TIGR01011", "TIGR01017", "TIGR01021", "TIGR01029",
    "TIGR01032", "TIGR01039", "TIGR01044", "TIGR01059", "TIGR01063", "TIGR01066",
    "TIGR01071", "TIGR01079", "TIGR01082", "TIGR01087", "TIGR01128", "TIGR01146",
    "TIGR01164", "TIGR01169", "TIGR01171", "TIGR01302", "TIGR01391", "TIGR01393",
    "TIGR01394", "TIGR01510", "TIGR01632", "TIGR01951", "TIGR01953", "TIGR02012",
    "TIGR02013", "TIGR02027", "TIGR02075", "TIGR02191", "TIGR02273", "TIGR02350",
    "TIGR02386", "TIGR02397", "TIGR02432", "TIGR02729", "TIGR03263", "TIGR03594",
    "TIGR03625", "TIGR03632", "TIGR03654", "TIGR03723", "TIGR03725", "TIGR03953",
)

_AR53_RAW: Tuple[str, ...] = (
    "PF00410", "PF00466", "PF00687", "PF00827", "PF00900", "PF01000",
    "PF01015", "PF01090", "PF01200", "PF01280", "PF04919", "PF07541",
    "TIGR00037", "TIGR00064", "TIGR00111", "TIGR00134", "TIGR00279", "TIGR00291",
    "TIGR00323", "TIGR00335", "TIGR00373", "TIGR00405", "TIGR00448", "TIGR00483",
    "TIGR00491", "TIGR00522", "TIGR00967", "TIGR00982", "TIGR01008", "TIGR01012",
    "TIGR01018", "TIGR01020", "TIGR01028", "TIGR01046", "TIGR01052", "TIGR01171",
    "TIGR01213", "TIGR01952", "TIGR02236", "TIGR02338", "TIGR02389", "TIGR02390",
    "TIGR03626", "TIGR03627", "TIGR03628", "TIGR03629", "TIGR03670", "TIGR03671",
    "TIGR03672", "TIGR03673", "TIGR03674", "TIGR03676", "TIGR03680",
)


def _hash_rank(namespace: str, acc: str) -> str:
    return hashlib.sha256(f"{_HASH_SALT}:{namespace}:{acc}".encode("ascii")).hexdigest()


def _build_inloop() -> Tuple[frozenset, frozenset]:
    bac, ar = frozenset(_BAC120_RAW), frozenset(_AR53_RAW)
    shared = sorted(bac & ar, key=lambda m: _hash_rank("shared", m))[:3]
    bac_only = sorted(bac - ar, key=lambda m: _hash_rank("bac120", m))[:57]
    ar_only = sorted(ar - bac, key=lambda m: _hash_rank("ar53", m))[:23]
    in_bac, in_ar = frozenset(shared + bac_only), frozenset(shared + ar_only)
    assert len(bac) == 120 and len(ar) == 53 and len(in_bac) == 60 and len(in_ar) == 26
    return in_bac, in_ar


INLOOP_BAC60, INLOOP_AR26 = _build_inloop()


@dataclass(frozen=True)
class ResolvedAsset:
    key: str
    path: Path
    sha256: str


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_asset(key: str, *, required: bool = True, hash_content: bool = True) -> ResolvedAsset:
    """Locate a named external asset from the ``BM_<UPPER_KEY>`` environment variable."""
    env_key = f"BM_{key.upper()}"
    raw = os.environ.get(env_key, "").strip()
    if not raw:
        raise KeyError(f"Asset {key!r} not configured: set {env_key}")
    p = Path(os.path.expanduser(raw))
    exists = p.exists()
    if required and not exists:
        raise FileNotFoundError(f"Required asset {key!r} missing at {p} (set {env_key})")
    sha = _sha256(p) if (exists and hash_content and p.is_file()) else ""
    return ResolvedAsset(key=key, path=p, sha256=sha)
