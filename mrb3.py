#!/usr/bin/env python3
"""MRB3 sealed archive format.

One compressed payload, encrypted once, with the content key wrapped for
two audiences inside the same file:

  - the operator RSA public key (SESSION_ARTIFACT_PUBKEY), so a human can
    decrypt offline with the private key;
  - a repo secret (SESSION_STATE_KEY), so workflows can decrypt the same
    bytes to resume a session.

Binary layout (big-endian):

  magic "MRB3" | version u8 | flags u8 | keyid_len u8
  rsa_len u16 | state_len u16 | iv_len u8 | ct_len u32
  key_id | rsa_wrap | state_wrap | iv | ciphertext | mac

Flags: bit0 payload is xz, bit1 a state envelope is present.
The 64-byte content secret is AES key (first 32) || HMAC key (last 32).
The MAC is HMAC-SHA256 over every byte before it (encrypt-then-MAC).
The state envelope is iv(16) | AES-CBC(secret, iv) | HMAC-SHA256(iv||ct).

The state envelope means the workflow key opens the same bytes as the
operator envelope; it is one payload, not two copies.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import lzma
import os
import secrets
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

MAGIC = b"MRB3"
VERSION = 1
FLAG_XZ = 1
FLAG_STATE = 2

_HEADER = struct.Struct(">4sBBBHHBI")
_IV_LEN = 16
_SECRET_LEN = 64
_TAG_LEN = 32


def find_openssl(explicit: str | None = None) -> str:
    """Return the openssl binary path (explicit, PATH, or exit)."""
    exe = explicit or shutil.which("openssl")
    if not exe:
        raise RuntimeError("openssl not found on PATH")
    return exe


def state_key_id(state_key_hex: str) -> str:
    """Short, stable id for a SESSION_STATE_KEY value (rotations, meta)."""
    return hashlib.sha256(bytes.fromhex(state_key_hex.strip())).hexdigest()[:16]


def _state_keys(state_key_hex: str) -> tuple[bytes, bytes]:
    raw = bytes.fromhex(state_key_hex.strip())
    if len(raw) >= 64:
        return raw[:32], raw[32:64]
    return (hashlib.sha256(raw + b":aes").digest(),
            hashlib.sha256(raw + b":hmac").digest())


def _openssl_run(args: list[str], data: bytes, exe: str) -> bytes:
    p = subprocess.run([exe, *args], input=data, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode("utf-8", "replace").strip() or "openssl failed")
    return p.stdout


def _aes_cbc(key: bytes, iv: bytes, data: bytes, exe: str, decrypt: bool) -> bytes:
    args = ["enc", "-aes-256-cbc", "-K", key.hex(), "-iv", iv.hex()]
    if decrypt:
        args.append("-d")
    return _openssl_run(args, data, exe)


def _rsa_wrap(pub_pem: str, data: bytes, exe: str) -> bytes:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pem") as tf:
        tf.write(pub_pem.encode() if isinstance(pub_pem, str) else pub_pem)
        pubpath = tf.name
    try:
        return _openssl_run(
            ["pkeyutl", "-encrypt", "-pubin", "-inkey", pubpath,
             "-pkeyopt", "rsa_padding_mode:oaep", "-pkeyopt", "rsa_oaep_md:sha256"],
            data, exe,
        )
    finally:
        os.unlink(pubpath)


def _rsa_unwrap(key_path: str | Path, data: bytes, exe: str) -> bytes:
    return _openssl_run(
        ["pkeyutl", "-decrypt", "-inkey", str(key_path),
         "-pkeyopt", "rsa_padding_mode:oaep", "-pkeyopt", "rsa_oaep_md:sha256"],
        data, exe,
    )


def _state_wrap(secret: bytes, state_key_hex: str, exe: str) -> bytes:
    aes, mac = _state_keys(state_key_hex)
    iv = secrets.token_bytes(_IV_LEN)
    ct = _aes_cbc(aes, iv, secret, exe, decrypt=False)
    tag = hmac.new(mac, iv + ct, hashlib.sha256).digest()
    return iv + ct + tag


def _state_unwrap(blob: bytes, state_key_hex: str, exe: str) -> bytes:
    if len(blob) < _IV_LEN + _SECRET_LEN + _TAG_LEN:
        raise ValueError("state envelope truncated")
    iv, ct, tag = blob[:_IV_LEN], blob[_IV_LEN:-_TAG_LEN], blob[-_TAG_LEN:]
    aes, mac = _state_keys(state_key_hex)
    if not hmac.compare_digest(hmac.new(mac, iv + ct, hashlib.sha256).digest(), tag):
        raise ValueError("state envelope authentication failed")
    return _aes_cbc(aes, iv, ct, exe, decrypt=True)


def seal(payload: bytes, pub_pem: str, state_key_hex: str | None = None,
         openssl_path: str | None = None) -> bytes:
    """Compress (xz), encrypt and seal a payload for operator and workflow."""
    exe = find_openssl(openssl_path)
    flags = FLAG_XZ
    body = lzma.compress(payload, format=lzma.FORMAT_XZ, preset=6)
    secret = secrets.token_bytes(_SECRET_LEN)
    iv = secrets.token_bytes(_IV_LEN)
    ct = _aes_cbc(secret[:32], iv, body, exe, decrypt=False)
    rsa_wrap = _rsa_wrap(pub_pem, secret, exe)
    kid = ""
    state_wrap = b""
    if state_key_hex:
        flags |= FLAG_STATE
        kid = state_key_id(state_key_hex)
        state_wrap = _state_wrap(secret, state_key_hex, exe)
    head = _HEADER.pack(
        MAGIC, VERSION, flags, len(kid),
        len(rsa_wrap), len(state_wrap), len(iv), len(ct),
    ) + kid.encode("ascii") + rsa_wrap + state_wrap + iv + ct
    mac = hmac.new(secret[32:], head, hashlib.sha256).digest()
    return head + mac


def _parse(blob: bytes) -> dict:
    if len(blob) < _HEADER.size + _TAG_LEN:
        raise ValueError("not an MRB3 blob (truncated)")
    magic, version, flags, kid_len, rsa_len, state_len, iv_len, ct_len = \
        _HEADER.unpack_from(blob, 0)
    if magic != MAGIC:
        raise ValueError("not an MRB3 blob")
    if version != VERSION:
        raise ValueError(f"unsupported MRB3 version {version}")
    pos = _HEADER.size
    end = len(blob) - _TAG_LEN
    def take(n: int, what: str) -> bytes:
        nonlocal pos
        if n < 0 or pos + n > end:
            raise ValueError(f"MRB3 {what} overruns the blob")
        out = blob[pos:pos + n]
        pos += n
        return out
    kid = take(kid_len, "key id").decode("ascii", "replace")
    rsa_wrap = take(rsa_len, "rsa envelope")
    state_wrap = take(state_len, "state envelope")
    iv = take(iv_len, "iv")
    ct = take(ct_len, "ciphertext")
    if pos != end:
        raise ValueError("MRB3 trailing bytes")
    return {"flags": flags, "kid": kid, "rsa_wrap": rsa_wrap,
            "state_wrap": state_wrap, "iv": iv, "ct": ct,
            "mac": blob[end:]}


def _open_with_secret(parsed: dict, secret: bytes, exe: str) -> bytes:
    if len(secret) != _SECRET_LEN:
        raise ValueError("bad content secret length")
    # Rebuild the MAC input from parsed fields rather than trusting offsets.
    header = _HEADER.pack(MAGIC, VERSION, parsed["flags"], len(parsed["kid"]),
                          len(parsed["rsa_wrap"]), len(parsed["state_wrap"]),
                          len(parsed["iv"]), len(parsed["ct"]))
    head = (header + parsed["kid"].encode("ascii") + parsed["rsa_wrap"]
            + parsed["state_wrap"] + parsed["iv"] + parsed["ct"])
    if not hmac.compare_digest(hmac.new(secret[32:], head, hashlib.sha256).digest(),
                               parsed["mac"]):
        raise ValueError("archive authentication failed (tampered or wrong key)")
    body = _aes_cbc(secret[:32], parsed["iv"], parsed["ct"], exe, decrypt=True)
    if parsed["flags"] & FLAG_XZ:
        body = lzma.decompress(body)
    return body


def open_operator(blob: bytes, key_path: str | Path,
                  openssl_path: str | None = None) -> bytes:
    """Decrypt with the operator private key; verify the HMAC."""
    exe = find_openssl(openssl_path)
    parsed = _parse(blob)
    secret = _rsa_unwrap(key_path, parsed["rsa_wrap"], exe)
    return _open_with_secret(parsed, secret, exe)


def open_state(blob: bytes, state_key_hex: str,
               openssl_path: str | None = None) -> bytes:
    """Decrypt with SESSION_STATE_KEY; verify both envelopes and the MAC."""
    exe = find_openssl(openssl_path)
    parsed = _parse(blob)
    if not (parsed["flags"] & FLAG_STATE):
        raise ValueError("archive carries no state envelope")
    secret = _state_unwrap(parsed["state_wrap"], state_key_hex, exe)
    return _open_with_secret(parsed, secret, exe)


def is_mrb3(blob: bytes) -> bool:
    """True when the bytes start with the MRB3 magic."""
    return blob[:4] == MAGIC


def wire(blob: bytes) -> str:
    """Base64 wire form for pasting into a run summary."""
    return "MRB3." + base64.b64encode(blob).decode("ascii")
