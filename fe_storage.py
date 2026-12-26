import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
PROFILES_FILE = BASE_DIR / "profiles.json"
IS_RENDER = os.environ.get("RENDER", "").lower() == "true"


# ---------------------------------------------------------------------------
# Game Dataset Loading
# ---------------------------------------------------------------------------
@st.cache_data
def load_game_data(game_prefix: str = "three_houses"):
    """Load character, class, optional meta-build, and optional recruitment JSONs."""
    chars_raw = json.loads((DATA_DIR / f"{game_prefix}_characters.json").read_text(encoding="utf-8"))
    classes_raw = json.loads((DATA_DIR / f"{game_prefix}_classes.json").read_text(encoding="utf-8"))

    meta_path = DATA_DIR / f"{game_prefix}_meta_builds.json"
    meta_raw = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.exists()
        else {"builds": {}, "key_masteries": {}, "certification_dip_tips": []}
    )

    rec_path = DATA_DIR / f"{game_prefix}_recruitment.json"
    rec_raw = (
        json.loads(rec_path.read_text(encoding="utf-8"))
        if rec_path.exists()
        else {"characters": {}}
    )

    return (
        chars_raw["stat_keys"],
        chars_raw["characters"],
        classes_raw["player"],
        classes_raw["enemy"],
        meta_raw,
        rec_raw,
    )


# ---------------------------------------------------------------------------
# Time, ID & Signature Helpers
# ---------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def now_clock() -> str:
    return datetime.now().strftime("%H:%M:%S")


def slugify_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "save-slot"


def unique_slot_id(base_name: str, existing: dict) -> str:
    base = slugify_id(base_name)
    if base not in existing:
        return base
    i = 2
    while f"{base}-{i}" in existing:
        i += 1
    return f"{base}-{i}"


def file_signature(name: str, raw_bytes: bytes) -> str:
    return f"{name}:{hashlib.md5(raw_bytes).hexdigest()}"


# ---------------------------------------------------------------------------
# Save Slots Persistence (Zero External Accounts)
# ---------------------------------------------------------------------------
def default_slots(game: str = "three-houses") -> dict:
    return {
        "save-slot-1": {
            "name": "Save Slot 1",
            "game": game,
            "updated_at": now_iso(),
            "characters": {},
        }
    }


def load_slots_from_disk() -> dict:
    if PROFILES_FILE.exists():
        try:
            raw = json.loads(PROFILES_FILE.read_text(encoding="utf-8"))
            slots = raw.get("profiles") if isinstance(raw, dict) and "profiles" in raw else raw
            if isinstance(slots, dict) and slots:
                return slots
        except (json.JSONDecodeError, OSError):
            pass
    return default_slots()


def persist_slots_to_disk(slots: dict) -> None:
    if IS_RENDER:
        return
    try:
        payload = {"version": 1, "profiles": slots}
        PROFILES_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass


def parse_imported_slots(raw_bytes: bytes) -> dict:
    raw = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Backup file must be a valid JSON object.")

    if isinstance(raw.get("profiles"), dict):
        candidates = raw["profiles"]
    elif isinstance(raw.get("profile"), dict):
        sid = str(raw.get("profile_id") or slugify_id(raw["profile"].get("name", "imported-slot")))
        candidates = {sid: raw["profile"]}
    elif all(isinstance(v, dict) and "characters" in v for v in raw.values()) and raw:
        candidates = raw
    else:
        raise ValueError("Unrecognized backup file format.")

    cleaned: dict = {}
    for sid, sdata in candidates.items():
        if not isinstance(sdata, dict):
            continue
        cleaned[str(sid)] = {
            "name": str(sdata.get("name") or sid),
            "game": str(sdata.get("game") or "three-houses"),
            "updated_at": str(sdata.get("updated_at") or now_iso()),
            "characters": sdata.get("characters") if isinstance(sdata.get("characters"), dict) else {},
        }
    if not cleaned:
        raise ValueError("No valid Save Slots found in this file.")
    return cleaned


def init_slot_state() -> None:
    if "profiles" not in st.session_state:
        st.session_state["profiles"] = load_slots_from_disk()
    if (
        "active_profile_id" not in st.session_state
        or st.session_state["active_profile_id"] not in st.session_state["profiles"]
    ):
        st.session_state["active_profile_id"] = next(iter(st.session_state["profiles"]))
    st.session_state.setdefault("ui_rev", 0)
    st.session_state.setdefault("unsaved_changes", 0)
    st.session_state.setdefault("last_saved_at", None)
    st.session_state.setdefault("last_backup_at", None)


def record_change() -> None:
    st.session_state["unsaved_changes"] += 1
    st.session_state["last_saved_at"] = now_clock()
    persist_slots_to_disk(st.session_state["profiles"])


def mark_backup_downloaded() -> None:
    st.session_state["unsaved_changes"] = 0
    st.session_state["last_backup_at"] = now_clock()


def save_unit_to_slot(slot_id: str, cid: str, entry: dict) -> None:
    slots = st.session_state["profiles"]
    slots[slot_id]["characters"][cid] = entry
    slots[slot_id]["updated_at"] = now_iso()
    record_change()


def serialize_schedule(df: pd.DataFrame, class_map: dict[str, dict]) -> list[dict]:
    items = []
    for _, row in df.iterrows():
        if pd.isna(row.get("From Level")) or pd.isna(row.get("To Level")) or pd.isna(row.get("Class")):
            continue
        lbl = str(row["Class"])
        if lbl not in class_map:
            continue
        s_lv = max(1, min(99, int(row["From Level"])))
        e_lv = max(1, min(99, int(row["To Level"])))
        if e_lv < s_lv:
            s_lv, e_lv = e_lv, s_lv
        cls_obj = class_map[lbl]
        items.append({"from": s_lv, "to": e_lv, "class": cls_obj["name"], "tier": cls_obj["tier"]})
    return items


def serialize_dips(df: pd.DataFrame, class_map: dict[str, dict]) -> list[dict]:
    items = []
    for _, row in df.iterrows():
        if pd.isna(row.get("Level")) or pd.isna(row.get("Class")):
            continue
        lbl = str(row["Class"])
        if lbl not in class_map:
            continue
        cls_obj = class_map[lbl]
        items.append(
            {"level": max(1, min(99, int(row["Level"]))), "class": cls_obj["name"], "tier": cls_obj["tier"]}
        )
    return items


def render_save_status_badge() -> None:
    unsaved = st.session_state["unsaved_changes"]
    last_saved = st.session_state["last_saved_at"]
    last_backup = st.session_state["last_backup_at"]

    if IS_RENDER:
        if unsaved > 0:
            st.warning(
                f"🟡 **Backup needed:** {unsaved} edit(s) not downloaded yet — "
                "click **Download Backup** before closing."
            )
        elif last_backup:
            st.success(f"🟢 **All changes backed up** · Last downloaded at `{last_backup}`")
        else:
            st.info("ℹ️ No edits yet. Cloud sessions reset when idle — download a backup after adding units.")
    else:
        if last_saved:
            st.success(f"🟢 **Auto-saved on this PC** · Last edit at `{last_saved}`")
        else:
            st.info("🟢 **Local save active** · Changes auto-save to `profiles.json` on this PC.")