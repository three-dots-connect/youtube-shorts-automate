"""Streamlit dashboard for the AI video clip generator.

Run with:
    streamlit run dashboard/app.py

The dashboard is a thin client over the FastAPI service: it never touches the
database or the filesystem directly, so it can run on another machine.
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
import streamlit as st


def _load_dotenv() -> None:
    """Load the project .env so the dashboard picks up API_URL / API_TOKEN."""
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

DEFAULT_API = os.environ.get("VLOG_API_URL", "http://127.0.0.1:8000")
DEFAULT_TOKEN = os.environ.get("API_TOKEN", "")

STATUS_ICON = {
    "queued": "🕓",
    "claimed": "📥",
    "running": "⚙️",
    "completed": "✅",
    "failed": "❌",
    "paused": "⏸️",
    "cancelled": "🚫",
}

st.set_page_config(page_title="AI Video Clipper", page_icon="🎬", layout="wide")


# --------------------------------------------------------------------- helpers
def api_base() -> str:
    return st.session_state.get("api_base", DEFAULT_API).rstrip("/")


def headers() -> dict[str, str]:
    token = st.session_state.get("api_token", DEFAULT_TOKEN)
    return {"Authorization": f"Bearer {token}"} if token else {}


def api(method: str, path: str, **kwargs: Any) -> httpx.Response:
    url = f"{api_base()}{path}"
    timeout = kwargs.pop("timeout", 120.0)
    return httpx.request(method, url, headers=headers(), timeout=timeout, **kwargs)


def _error_text(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except Exception:  # noqa: BLE001
        detail = None
    if detail:
        return str(detail)
    return f"{response.status_code}: {response.text[:400]}"


def fmt_seconds(value: float | None) -> str:
    if value is None:
        return "—"
    total = int(round(value))
    return f"{total // 60}:{total % 60:02d}"


def fmt_bytes(value: int | None) -> str:
    if not value:
        return "—"
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


# ---------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🎬 AI Video Clipper")
    st.session_state["api_base"] = st.text_input("API URL", value=DEFAULT_API)
    st.session_state["api_token"] = st.text_input("API token", value=DEFAULT_TOKEN, type="password")

    try:
        health = api("GET", "/api/health", timeout=5.0)
        if health.status_code == 200:
            payload = health.json()
            st.success(f"API online · {payload.get('version', '?')}")
            cols = st.columns(3)
            cols[0].metric("FFmpeg", "ok" if payload.get("ffmpeg") else "missing")
            cols[1].metric("DB", "ok" if payload.get("database") else "down")
            cols[2].metric("AI", "ok" if payload.get("groq_configured") else "mock")
        else:
            st.error(f"API error {health.status_code}")
    except Exception as exc:  # noqa: BLE001 - surfaced to the operator
        st.error(f"API unreachable: {exc}")

    st.divider()
    auto_refresh = st.toggle("Auto-refresh jobs", value=False)
    refresh_seconds = st.slider("Refresh every (s)", 3, 30, 5)


# ------------------------------------------------------------------------- tabs
tab_new, tab_jobs, tab_usage = st.tabs(["➕ New job", "📚 Jobs", "📊 Usage"])


# --------------------------------------------------------------------- new job
with tab_new:
    st.subheader("Create a new clip job")
    source = st.radio("Source", ["Upload file", "Video URL", "Prompt (generate)"], horizontal=True)

    with st.form("new_job", clear_on_submit=False):
        uploaded = None
        url = ""
        situation = ""
        confirm_rights = False
        if source == "Upload file":
            uploaded = st.file_uploader(
                "Video file", type=["mp4", "mov", "mkv", "webm", "m4v", "avi"]
            )
        elif source == "Video URL":
            url = st.text_input("Video URL", placeholder="https://…")
            confirm_rights = st.checkbox(
                "I own this video or have permission to process it", value=False
            )
        else:
            situation = st.text_area(
                "Situation",
                placeholder=(
                    "A production outage caused by a missing database index " "during a flash sale."
                ),
                height=110,
            )
            st.caption(
                "The AI writes a short narration, generates a matching background "
                "image and renders a vertical clip with voice-over and subtitles."
            )

        if source == "Prompt (generate)":
            mode = "Auto (AI finds the best moments)"
            instruction = ""
        else:
            mode = st.radio(
                "Mode",
                ["Auto (AI finds the best moments)", "Instruction (I describe the clip)"],
                horizontal=True,
            )
            instruction = ""
            if mode.startswith("Instruction"):
                instruction = st.text_area(
                    "Instruction",
                    placeholder="Find the part where she explains how to deploy the agent.",
                    height=90,
                )

        if source == "Prompt (generate)":
            col4, col5 = st.columns(2)
            aspect = col4.selectbox("Aspect", ["9:16", "1:1", "16:9"], index=0)
            subtitles = col5.toggle("Burn subtitles", value=True)
            count, min_duration, max_duration = 1, 20, 60
            framing, language = "auto", ""
        else:
            col1, col2, col3, col4 = st.columns(4)
            count = col1.number_input("Clips", min_value=1, max_value=10, value=3)
            min_duration = col2.number_input("Min seconds", min_value=5, max_value=180, value=20)
            max_duration = col3.number_input("Max seconds", min_value=10, max_value=300, value=60)
            aspect = col4.selectbox("Aspect", ["9:16", "1:1", "16:9"], index=0)

            col5, col6, col7 = st.columns(3)
            subtitles = col5.toggle("Burn subtitles", value=True)
            framing = col6.selectbox("Framing", ["auto", "crop", "pad"], index=0)
            language = col7.text_input("Language hint", value="", placeholder="auto")

        submitted = st.form_submit_button("Queue job", type="primary")

    if submitted:
        if source == "Prompt (generate)":
            if len(situation.strip()) < 12:
                st.error("Describe the situation in at least a dozen characters.")
            else:
                payload = {
                    "situation": situation.strip(),
                    "settings": {
                        "aspect_ratio": aspect,
                        "subtitles": subtitles,
                    },
                }
                response = api("POST", "/api/jobs/prompt", json=payload)
                if response.status_code in (200, 201, 202):
                    job = response.json()
                    st.success(f"Queued job {job['id'][:8]} — start the worker to process it.")
                    st.session_state["selected_job"] = job["id"]
                else:
                    st.error(f"Could not queue job: {_error_text(response)}")
        elif min_duration >= max_duration:
            st.error("Min duration must be smaller than max duration.")
        elif source == "Upload file" and uploaded is None:
            st.error("Choose a file first.")
        elif source == "Video URL" and (not url or not confirm_rights):
            st.error("Provide a URL and confirm you have the rights to process it.")
        else:
            data = {
                "mode": "instruction" if mode.startswith("Instruction") else "auto",
                "instruction": instruction or "",
                "count": str(int(count)),
                "min_duration": str(float(min_duration)),
                "max_duration": str(float(max_duration)),
                "aspect_ratio": aspect,
                "subtitles": "true" if subtitles else "false",
                "framing_mode": framing,
                "language": language,
            }
            try:
                if source == "Upload file":
                    files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
                    response = api(
                        "POST", "/api/jobs/upload", data=data, files=files, timeout=600.0
                    )
                else:
                    payload = {
                        "url": url,
                        "confirm_rights": True,
                        "mode": data["mode"],
                        "instruction": instruction or None,
                        "settings": {
                            "count": int(count),
                            "min_duration": float(min_duration),
                            "max_duration": float(max_duration),
                            "aspect_ratio": aspect,
                            "subtitles": subtitles,
                            "video": {"framing_mode": framing},
                        },
                    }
                    response = api("POST", "/api/jobs/url", json=payload)
                if response.status_code in (200, 201, 202):
                    job = response.json()
                    st.success(f"Queued job {job['id'][:8]} — start the worker to process it.")
                    st.session_state["selected_job"] = job["id"]
                elif response.status_code == 409:
                    st.warning(f"Duplicate job already queued: {response.json()['detail']}")
                else:
                    st.error(f"{response.status_code}: {response.text[:400]}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Request failed: {exc}")


# ------------------------------------------------------------------------ jobs
def render_clip(clip: dict[str, Any]) -> None:
    clip_id = clip["id"]
    st.markdown(f"**{clip.get('title') or 'Untitled clip'}**")
    st.caption(
        f"{fmt_seconds(clip.get('start_time'))} → {fmt_seconds(clip.get('end_time'))} · "
        f"{clip.get('width')}×{clip.get('height')} · {fmt_bytes(clip.get('size_bytes'))}"
    )
    try:
        media = api("GET", f"/api/clips/{clip_id}/download", timeout=120.0)
        if media.status_code == 200:
            st.video(media.content)
            st.download_button(
                "⬇️ Download MP4",
                data=media.content,
                file_name=f"{clip.get('slug') or clip_id}.mp4",
                mime="video/mp4",
                key=f"dl-{clip_id}",
            )
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Preview unavailable: {exc}")

    if clip.get("description"):
        st.text_area("Description", clip["description"], height=110, key=f"desc-{clip_id}")
    if clip.get("hashtags"):
        st.code(" ".join(clip["hashtags"]), language=None)
    if clip.get("reason"):
        st.caption(f"Why: {clip['reason']}")


with tab_jobs:
    st.subheader("Jobs")
    try:
        listing = api("GET", "/api/jobs", params={"limit": 50})
        jobs = listing.json().get("jobs", []) if listing.status_code == 200 else []
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load jobs: {exc}")
        jobs = []

    if not jobs:
        st.info("No jobs yet. Queue one from the New job tab.")
    else:
        for job in jobs:
            icon = STATUS_ICON.get(job["status"], "•")
            label = (
                f"{icon} {job['id'][:8]} · {job['mode']} · {job['status']} · "
                f"{job.get('stage') or ''} {int((job.get('progress') or 0) * 100)}%"
            )
            with st.expander(label, expanded=job["id"] == st.session_state.get("selected_job")):
                st.progress(min(1.0, float(job.get("progress") or 0.0)))
                meta_cols = st.columns(4)
                meta_cols[0].metric("Source", job["source_type"])
                meta_cols[1].metric("Created", (job.get("created_at") or "")[:19])
                meta_cols[2].metric("Attempts", job.get("attempts", 0))
                meta_cols[3].metric("Clips", job.get("clip_count", 0))
                if job.get("instruction"):
                    st.caption(f"Instruction: {job['instruction']}")
                if job.get("error"):
                    st.error(job["error"])

                if st.button("Load clips & logs", key=f"load-{job['id']}"):
                    st.session_state["selected_job"] = job["id"]

                if st.session_state.get("selected_job") == job["id"]:
                    clips_resp = api("GET", f"/api/jobs/{job['id']}/clips")
                    clips = clips_resp.json() if clips_resp.status_code == 200 else []
                    if clips:
                        columns = st.columns(2)
                        for index, clip in enumerate(clips):
                            with columns[index % 2]:
                                render_clip(clip)
                    else:
                        st.caption("No clips yet.")

                    logs_resp = api("GET", f"/api/jobs/{job['id']}/logs", params={"limit": 100})
                    if logs_resp.status_code == 200:
                        lines = [
                            f"{entry['ts'][11:19]} {entry['level'].upper():5} {entry['message']}"
                            for entry in logs_resp.json().get("logs", [])
                        ]
                        if lines:
                            with st.popover("Show logs"):
                                st.code("\n".join(lines), language=None)


# ----------------------------------------------------------------------- usage
with tab_usage:
    st.subheader("Groq usage & budget")
    try:
        response = api("GET", "/api/usage", params={"days": 30})
        if response.status_code != 200:
            st.error(f"{response.status_code}: {response.text[:300]}")
        else:
            payload = response.json()
            budget = payload.get("budget", {})
            totals = payload.get("totals", {})
            provider = payload.get("provider", {})
            col1, col2 = st.columns(2)
            col1.metric(
                "LLM tokens (30d)",
                f"{totals.get('llm_tokens', 0):,}",
                help=f"Budget {budget.get('llm_tokens', 0):,}",
            )
            col1.progress(min(1.0, float(budget.get("llm_tokens_used_pct", 0)) / 100))
            col2.metric(
                "Audio seconds (30d)",
                f"{totals.get('audio_seconds', 0):,.0f}",
                help=f"Budget {budget.get('audio_seconds', 0):,}",
            )
            col2.progress(min(1.0, float(budget.get("audio_seconds_used_pct", 0)) / 100))
            st.caption(
                f"Guard {'enabled' if budget.get('guard_enabled') else 'disabled'} · "
                f"LLM model {provider.get('llm_model')} · Whisper {provider.get('whisper_model')}"
            )
            if totals:
                st.dataframe(
                    [{"metric": key, "value": value} for key, value in totals.items()],
                    use_container_width=True,
                )
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load usage: {exc}")


if auto_refresh:
    time.sleep(refresh_seconds)
    st.rerun()
