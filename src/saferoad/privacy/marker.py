"""Dấu ``<video>.privacy.json`` có chữ ký: chỉ video mang dấu hợp lệ mới được phát.

Vì sao phải ký (F8 trong bản đánh giá v2.2)
--------------------------------------------
Dấu cũ chỉ là một file JSON ai cũng viết được: đặt một ``.privacy.json`` ghi
``"anonymized": true`` cạnh video gốc là dashboard phát. Từ v2.3 dấu mang chữ ký
Ed25519 trên các trường quyết định (SHA-256 của video, loại dấu, nguồn, thời điểm):

* **Ký** bằng khoá bí mật ``configs/marker_signing.key`` (tạo bằng
  ``saferoad marker init``). File này không bao giờ vào git hay gói deploy.
* **Kiểm** bằng khoá công khai trong ``configs/privacy_trust.yaml`` (commit được,
  không bí mật). Máy chủ demo, trang tĩnh, CI kiểm được dấu mà không cần giữ bí mật.
* Máy chủ demo không có khoá bí mật dùng **khoá tạm trong bộ nhớ** để ký video
  của chính các lượt chạy thử; khởi động lại là khoá mất, video cũ hết hợp lệ
  (đằng nào cũng bị xoá sau 1 giờ).
* Dấu **mô phỏng** (``kind=synthetic``) chỉ hợp lệ khi ``source=simulator``: do trình
  mô phỏng ghi lúc dựng cảnh, hoặc do pipeline chép lại khi video NGUỒN đã có dấu
  mô phỏng hợp lệ. Loại detector không còn quyết định video có phải mô phỏng.
* Không cài ``cryptography``, không có khoá tin cậy, dấu chưa ký, chữ ký sai,
  SHA lệch: **đều từ chối** (fail-closed) và nói rõ lý do.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

PAYLOAD_VERSION = "saferoad-privacy-marker/v1"
KINDS = ("anonymized", "synthetic")
#: Nguồn được chấp nhận cho từng loại dấu.
ALLOWED_SOURCES = {
    "anonymized": {"anonymizer", "manual"},
    "synthetic": {"simulator"},
}
DEFAULT_KEY_FILE = "configs/marker_signing.key"
DEFAULT_TRUST_FILE = "configs/privacy_trust.yaml"

_lock = threading.Lock()
_state: dict = {"loaded": False, "signer": None, "signer_id": None,
                "ephemeral": False, "trusted": None, "trust_mtime": None}


def marker_path(video: str | Path) -> Path:
    v = Path(video)
    return v.with_name(v.name + ".privacy.json")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
#  Khoá
# --------------------------------------------------------------------------- #
def _crypto():
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519
        from cryptography.hazmat.primitives import serialization
    except ImportError:  # pragma: no cover - môi trường thiếu thư viện
        return None
    return ed25519, serialization


def crypto_available() -> bool:
    return _crypto() is not None


def key_file() -> Path:
    return Path(os.environ.get("SAFEROAD_MARKER_KEY_FILE", DEFAULT_KEY_FILE))


def trust_file() -> Path:
    return Path(os.environ.get("SAFEROAD_MARKER_TRUST", DEFAULT_TRUST_FILE))


def _pub_raw(priv) -> bytes:
    _, ser = _crypto()
    return priv.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)


def key_id(pub_raw: bytes) -> str:
    return hashlib.sha256(pub_raw).hexdigest()[:16]


def _load_signer_locked() -> None:
    if _state["loaded"]:
        return
    _state["loaded"] = True
    path = key_file()
    c = _crypto()
    if c is None or not path.exists():
        return
    ed25519, _ = c
    try:
        seed = bytes.fromhex(path.read_text(encoding="utf-8").strip().splitlines()[-1].strip())
        priv = ed25519.Ed25519PrivateKey.from_private_bytes(seed)
    except (ValueError, IndexError, OSError) as exc:
        log.error("Khoá ký %s hỏng (%s) - dấu ghi ra sẽ không có chữ ký", path, exc)
        return
    _state["signer"] = priv
    _state["signer_id"] = key_id(_pub_raw(priv))


def signer_id() -> str | None:
    with _lock:
        _load_signer_locked()
        return _state["signer_id"]


def use_ephemeral_signer() -> str | None:
    """Máy chủ demo: không có khoá bí mật thì tạo khoá tạm trong bộ nhớ.

    Chỉ chính tiến trình này tin khoá tạm (để phát video của các lượt chạy thử của
    nó); không ghi khoá ra đĩa. Trả về mã khoá đang dùng (có sẵn hoặc vừa tạo).
    """
    with _lock:
        _load_signer_locked()
        if _state["signer"] is not None:
            return _state["signer_id"]
        c = _crypto()
        if c is None:
            log.error("Thiếu thư viện cryptography (pip install cryptography): "
                      "không ký được dấu, dashboard sẽ không phát video nào")
            return None
        ed25519, _ = c
        priv = ed25519.Ed25519PrivateKey.generate()
        _state.update(signer=priv, signer_id=key_id(_pub_raw(priv)), ephemeral=True)
        return _state["signer_id"]


def reset() -> None:
    """Nạp lại khoá/danh sách tin cậy ở lần dùng sau (kiểm thử, đổi biến môi trường)."""
    with _lock:
        _state.update(loaded=False, signer=None, signer_id=None, ephemeral=False,
                      trusted=None, trust_mtime=None)
        _cache.clear()


def _parse_trust(text: str) -> dict[str, str]:
    """Đọc ``trusted_keys`` trong YAML (id + public_key hex), bỏ mục ``revoked``."""
    import yaml

    raw = yaml.safe_load(text) or {}
    keys: dict[str, str] = {}
    for item in raw.get("trusted_keys", []) or []:
        pub = str(item.get("public_key", "")).strip().lower()
        if item.get("revoked") or len(pub) != 64:
            continue
        try:
            kid = key_id(bytes.fromhex(pub))
        except ValueError:
            continue
        if str(item.get("id", kid)) != kid:
            log.warning("Khoá tin cậy có id %s không khớp khoá công khai - bỏ qua", item.get("id"))
            continue
        keys[kid] = pub
    return keys


def trusted_keys() -> dict[str, str]:
    """Khoá công khai tin cậy: file tin cậy + khoá ký đang nạp trong tiến trình này."""
    path = trust_file()
    with _lock:
        _load_signer_locked()
        mtime = path.stat().st_mtime if path.exists() else None
        if _state["trusted"] is None or mtime != _state["trust_mtime"]:
            try:
                _state["trusted"] = _parse_trust(path.read_text(encoding="utf-8")) if mtime else {}
            except (OSError, ValueError) as exc:
                log.error("Không đọc được %s: %s", path, exc)
                _state["trusted"] = {}
            _state["trust_mtime"] = mtime
        keys = dict(_state["trusted"])
        if _state["signer"] is not None:
            keys[_state["signer_id"]] = _pub_raw(_state["signer"]).hex()
        return keys


# --------------------------------------------------------------------------- #
#  Ký / kiểm
# --------------------------------------------------------------------------- #
def payload(meta: dict) -> bytes:
    """Chuỗi được ký - chỉ các trường quyết định, dạng văn bản để JS/Python ra cùng byte."""
    return "\n".join([
        PAYLOAD_VERSION,
        f"sha256={meta.get('sha256', '')}",
        f"kind={meta.get('kind', '')}",
        f"source={meta.get('source', '')}",
        f"created={meta.get('created', '')}",
        f"key={meta.get('key_id', '')}",
    ]).encode("utf-8")


def sign_meta(meta: dict) -> bool:
    """Ký ``meta`` tại chỗ bằng khoá đang nạp. ``False`` nếu không có khoá."""
    with _lock:
        _load_signer_locked()
        priv, kid = _state["signer"], _state["signer_id"]
    if priv is None:
        meta.update(key_id=None, sig=None)
        return False
    meta["key_id"] = kid
    meta["sig"] = priv.sign(payload(meta)).hex()
    return True


def write_marker_meta(video: str | Path, meta: dict) -> Path:
    """Ghi dấu nguyên tử (``.part`` rồi đổi tên) - không bao giờ có dấu viết dở."""
    m = marker_path(video)
    tmp = m.with_name(m.name + ".part")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, m)
    return m


def build_meta(video: str | Path, kind: str, source: str, extra: dict | None = None) -> dict:
    if kind not in KINDS:
        raise ValueError(f"Loại dấu phải là một trong {KINDS}")
    meta = {
        "kind": kind,
        # Hai cờ cũ giữ để công cụ cũ đọc được; quyết định dựa trên kind + chữ ký.
        "anonymized": kind == "anonymized",
        "synthetic": kind == "synthetic",
        "source": source,
        "created": datetime.now().isoformat(timespec="seconds"),
        "sha256": sha256_file(video),
    }
    meta.update({k: v for k, v in (extra or {}).items() if k not in meta})
    sign_meta(meta)
    return meta


@dataclass
class MarkerStatus:
    ok: bool
    kind: str | None
    reason: str

    def __bool__(self) -> bool:  # tiện dùng trong if
        return self.ok


def _kind_of(meta: dict) -> str | None:
    kind = meta.get("kind")
    if kind in KINDS:
        return kind
    # Dấu cũ (trước v2.3) không có trường kind.
    if meta.get("synthetic"):
        return "synthetic"
    if meta.get("anonymized"):
        return "anonymized"
    return None


def marker_status(video: str | Path) -> MarkerStatus:
    """Kiểm đủ: có dấu, SHA khớp file, loại + nguồn hợp lệ, chữ ký của khoá tin cậy."""
    m = marker_path(video)
    try:
        meta = json.loads(m.read_text(encoding="utf-8"))
    except OSError:
        return MarkerStatus(False, None, "không có dấu .privacy.json")
    except ValueError:
        return MarkerStatus(False, None, "dấu .privacy.json hỏng")
    kind = _kind_of(meta)
    if kind is None:
        return MarkerStatus(False, None, "dấu không ghi đã ẩn danh / mô phỏng")
    try:
        if meta.get("sha256") != sha256_file(video):
            return MarkerStatus(False, kind, "SHA-256 không khớp file (file đã bị thay)")
    except OSError:
        return MarkerStatus(False, kind, "không đọc được file video")
    sig, kid = meta.get("sig"), meta.get("key_id")
    if not sig or not kid:
        return MarkerStatus(False, kind, "dấu chưa ký (xem lại video rồi chạy "
                                         "'saferoad marker sign --reviewed-by <tên>')")
    source = meta.get("source")
    if source not in ALLOWED_SOURCES[kind]:
        return MarkerStatus(False, kind, f"nguồn '{source}' không được ghi dấu {kind}")
    c = _crypto()
    if c is None:
        return MarkerStatus(False, kind, "thiếu thư viện cryptography để kiểm chữ ký")
    pub = trusted_keys().get(kid)
    if pub is None:
        return MarkerStatus(False, kind, f"khoá {kid} không nằm trong {trust_file()}")
    ed25519, _ = c
    try:
        ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub)).verify(
            bytes.fromhex(sig), payload(meta))
    except Exception:  # InvalidSignature, ValueError
        return MarkerStatus(False, kind, "chữ ký sai")
    return MarkerStatus(True, kind, "hợp lệ")


# Bộ nhớ đệm kết quả kiểm theo (đường dẫn, cỡ, mtime) của video và dấu - không băm
# lại cả file mỗi lần trình duyệt xin một đoạn video (E2).
_cache: dict[tuple, MarkerStatus] = {}
_CACHE_MAX = 256


def cached_status(video: str | Path) -> MarkerStatus:
    p = Path(video)
    try:
        st, ms = p.stat(), marker_path(p).stat()
    except OSError:
        return marker_status(p)
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns, ms.st_size, ms.st_mtime_ns,
           trust_file().stat().st_mtime_ns if trust_file().exists() else 0, signer_id())
    hit = _cache.get(key)
    if hit is not None:
        return hit
    res = marker_status(p)
    if len(_cache) >= _CACHE_MAX:
        _cache.clear()
    _cache[key] = res
    return res


# --------------------------------------------------------------------------- #
#  Quản lý khoá (CLI ``saferoad marker``)
# --------------------------------------------------------------------------- #
def init_key(owner: str, path: Path | None = None, trust: Path | None = None,
             force: bool = False) -> str:
    """Tạo khoá ký mới (chmod 600) và thêm khoá công khai vào file tin cậy."""
    c = _crypto()
    if c is None:
        raise RuntimeError("Cần thư viện cryptography: pip install cryptography")
    ed25519, ser = c
    path = Path(path or key_file())
    trust = Path(trust or trust_file())
    if path.exists() and not force:
        raise FileExistsError(f"{path} đã có - dùng --force nếu thật sự muốn thay khoá")
    seed = secrets.token_bytes(32)
    priv = ed25519.Ed25519PrivateKey.from_private_bytes(seed)
    pub = _pub_raw(priv)
    kid = key_id(pub)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Khoá ký dấu .privacy.json - BÍ MẬT, không commit, không deploy\n"
                    + seed.hex() + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:  # pragma: no cover - Windows
        pass
    add_trusted_key(trust, pub.hex(), owner)
    reset()
    return kid


def add_trusted_key(trust: Path, pub_hex: str, owner: str, note: str = "") -> str:
    import yaml

    trust = Path(trust)
    raw = yaml.safe_load(trust.read_text(encoding="utf-8")) if trust.exists() else None
    raw = raw or {}
    kid = key_id(bytes.fromhex(pub_hex))
    items = [k for k in (raw.get("trusted_keys") or []) if str(k.get("id")) != kid]
    items.append({"id": kid, "public_key": pub_hex, "owner": owner,
                  "added": datetime.now().date().isoformat(), **({"note": note} if note else {})})
    raw["trusted_keys"] = items
    header = ("# Khoá CÔNG KHAI (Ed25519) được tin để kiểm chữ ký dấu .privacy.json.\n"
              "# Không chứa bí mật - commit và deploy được. Gỡ một khoá: xoá mục đó\n"
              "# hoặc thêm 'revoked: true'; mọi dấu ký bằng khoá đó hết hợp lệ ngay.\n")
    trust.parent.mkdir(parents=True, exist_ok=True)
    trust.write_text(header + yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
                     encoding="utf-8")
    return kid


def resign(video: str | Path, reviewed_by: str, kind: str | None = None,
           note: str = "") -> dict:
    """Ký lại dấu của một video sau khi người có trách nhiệm đã xem lại.

    Dùng khi: dấu cũ chưa ký (trước v2.3), hoặc file bị công cụ lưu trữ chèn siêu
    dữ liệu làm đổi SHA. Giữ thống kê cũ, ghi lại SHA cũ, người ký, thời điểm.
    Dấu mô phỏng chỉ ký lại được khi dấu cũ vốn là mô phỏng.
    """
    if not reviewed_by.strip():
        raise ValueError("Cần tên người đã xem lại video (--reviewed-by)")
    m = marker_path(video)
    old = json.loads(m.read_text(encoding="utf-8")) if m.exists() else {}
    old_kind = _kind_of(old)
    kind = kind or old_kind or "anonymized"
    if kind == "synthetic" and old_kind != "synthetic":
        raise ValueError("Chỉ trình mô phỏng được ghi dấu mô phỏng; dấu cũ không phải "
                         "mô phỏng nên không ký lại thành mô phỏng được")
    source = old.get("source") if old.get("source") in ALLOWED_SOURCES[kind] else (
        "simulator" if kind == "synthetic" else "manual")
    extra = {k: v for k, v in old.items()
             if k not in ("kind", "anonymized", "synthetic", "source", "created",
                          "sha256", "key_id", "sig", "resigned")}
    extra["resigned"] = {"by": reviewed_by.strip(), "previous_sha256": old.get("sha256"),
                         "time": datetime.now().isoformat(timespec="seconds"),
                         **({"note": note} if note else {})}
    meta = build_meta(video, kind, source, extra)
    if not meta.get("sig"):
        raise RuntimeError(f"Chưa có khoá ký {key_file()} - chạy 'saferoad marker init'")
    write_marker_meta(video, meta)
    return meta
