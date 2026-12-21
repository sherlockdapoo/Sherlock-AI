"""Authenticated, one-shot GitHub Actions launcher for Sherlock AI cloud training.

The browser never receives a GitHub OAuth access token. The backend exchanges the
OAuth code only to verify identity, then returns a short-lived,
single-use launch ticket to the static website.
"""
from __future__ import annotations

import asyncio
import os
import secrets
import time
from typing import Literal
from urllib.parse import quote

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field, ValidationError, field_validator

APPROVED_GITHUB_LOGIN = "sherlockdapoo"
REPOSITORY = "sherlockdapoo/Sherlock-AI"
WORKFLOW = "sherlock-cpu-cloud-training.yml"
GITHUB_API = "https://api.github.com"
TICKET_TTL_SECONDS = 120
DISPATCH_COOLDOWN_SECONDS = 60
STOP_VERIFY_TIMEOUT_SECONDS = 60
STOP_POLL_INTERVAL_SECONDS = 2
METRICS_URL = "https://huggingface.co/datasets/Sherlockpoo/sherlock-ai-v2-1-metrics/resolve/main/metrics.json"
METRICS_CACHE_TTL_SECONDS = 10
metrics_cache_payload: dict | None = None
metrics_cache_at = 0.0
tickets: dict[str, dict] = {}
last_dispatch_at = 0.0
dispatch_lock = asyncio.Lock()

app = FastAPI(title="Sherlock AI secure training launcher", version="1.0.0")
frontend_origin = os.environ.get("FRONTEND_ORIGIN", "https://sherlockdapoo.github.io").rstrip("/")
frontend_url = os.environ.get("FRONTEND_URL", "https://sherlockdapoo.github.io/Sherlock-AI/").rstrip("/")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_origin],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


def required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise HTTPException(status_code=503, detail="Launcher setup is incomplete.")
    return value


def clean_tickets() -> None:
    now = time.time()
    for ticket, entry in list(tickets.items()):
        if entry["expires_at"] <= now:
            tickets.pop(ticket, None)


class LaunchRequest(BaseModel):
    sessions: Literal["1", "2", "3"] = "1"
    training_minutes: int = Field(default=330, ge=1, le=330)
    session_minutes: str = Field(default="", max_length=11)
    max_steps: int = Field(default=0, ge=0, le=100000000)
    detailed_profile: bool = False
    resume_run_id: str = Field(default="", max_length=20)
    resume_session: Literal["1", "2", "3"] = "3"

    @field_validator("session_minutes")
    @classmethod
    def validate_session_minutes(cls, value: str) -> str:
        value = value.strip()
        if value and (not all(part.isdigit() for part in value.split(","))):
            raise ValueError("session_minutes must be comma-separated whole numbers")
        return value

    @field_validator("resume_run_id")
    @classmethod
    def validate_resume_id(cls, value: str) -> str:
        value = value.strip()
        if value and not value.isdigit():
            raise ValueError("resume_run_id must contain digits only")
        return value

    def workflow_inputs(self) -> dict[str, str]:
        values = [int(part) for part in self.session_minutes.split(",")] if self.session_minutes else []
        if values and (len(values) != int(self.sessions) or any(v < 1 or v > 330 for v in values)):
            raise ValueError("session_minutes must contain one value from 1 to 330 for each session")
        return {
            "sessions": self.sessions,
            "training_minutes": str(self.training_minutes),
            "session_minutes": ",".join(map(str, values)),
            "resume_run_id": self.resume_run_id,
            "resume_session": self.resume_session,
            "max_steps": str(self.max_steps),
            "detailed_profile": "true" if self.detailed_profile else "false",
        }


@app.get("/healthz")
async def healthz():
    configured = all(os.environ.get(key) for key in (
        "GITHUB_OAUTH_CLIENT_ID", "GITHUB_OAUTH_CLIENT_SECRET", "GITHUB_ACTIONS_TOKEN", "OAUTH_CALLBACK_URL", "FRONTEND_ORIGIN", "FRONTEND_URL"
    ))
    return {"ok": True, "configured": configured, "service": "sherlock-training-launcher"}


@app.get("/api/training/metrics")
async def training_metrics():
    """Serve the public metrics feed through the launcher's configured CORS origin."""
    global metrics_cache_payload, metrics_cache_at
    now = time.time()
    if metrics_cache_payload is not None and now - metrics_cache_at < METRICS_CACHE_TTL_SECONDS:
        return JSONResponse(metrics_cache_payload, headers={"Cache-Control": "no-store"})

    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            response = await client.get(METRICS_URL, headers={"Accept": "application/json", "Cache-Control": "no-cache"})
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="The cloud metrics source timed out.") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="The cloud metrics source could not be reached.") from exc

    if response.status_code != 200:
        raise HTTPException(status_code=502, detail=f"The cloud metrics source returned HTTP {response.status_code}.")
    try:
        document = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="The cloud metrics source returned invalid JSON.") from exc
    if (
        not isinstance(document, dict)
        or document.get("schema") != "sherlock-ai-cloud-metrics"
        or document.get("schema_version") != 1
        or not isinstance(document.get("status"), dict)
        or not isinstance(document.get("history"), list)
        or len(document["history"]) > 2500
    ):
        raise HTTPException(status_code=502, detail="The cloud metrics document failed schema validation.")

    metrics_cache_payload = document
    metrics_cache_at = time.time()
    return JSONResponse(document, headers={"Cache-Control": "no-store"})


@app.get("/auth/login")
async def auth_login():
    client_id = required_env("GITHUB_OAUTH_CLIENT_ID")
    callback = required_env("OAUTH_CALLBACK_URL")
    state = secrets.token_urlsafe(32)
    url = (
        "https://github.com/login/oauth/authorize"
        f"?client_id={quote(client_id)}&redirect_uri={quote(callback, safe='')}"
        f"&scope={quote('read:user')}&state={quote(state)}"
    )
    response = RedirectResponse(url, status_code=302)
    response.set_cookie(
        "sherlock_oauth_state", state, max_age=600, httponly=True,
        secure=True, samesite="lax", path="/auth/callback"
    )
    return response


@app.get("/auth/callback")
async def auth_callback(request: Request, code: str = "", state: str = "", error: str = ""):
    cookie_state = request.cookies.get("sherlock_oauth_state", "")
    frontend = required_env("FRONTEND_URL").rstrip("/")
    if error or not code or not state or not cookie_state or not secrets.compare_digest(state, cookie_state):
        return RedirectResponse(frontend + "/#sherlock_launch_error=github_signin_failed", status_code=303)

    client_id = required_env("GITHUB_OAUTH_CLIENT_ID")
    client_secret = required_env("GITHUB_OAUTH_CLIENT_SECRET")
    callback = required_env("OAUTH_CALLBACK_URL")
    async with httpx.AsyncClient(timeout=15.0) as client:
        token_response = await client.post(
            "https://github.com/login/oauth/access_token",
            headers={"Accept": "application/json"},
            json={"client_id": client_id, "client_secret": client_secret, "code": code, "redirect_uri": callback},
        )
        if token_response.status_code != 200:
            return RedirectResponse(frontend + "/#sherlock_launch_error=github_token_exchange_failed", status_code=303)
        token_data = token_response.json()
        access_token = token_data.get("access_token", "")
        scopes = set(str(token_data.get("scope", "")).replace(",", " ").split())
        if not access_token or "read:user" not in scopes:
            return RedirectResponse(frontend + "/#sherlock_launch_error=github_identity_permission_required", status_code=303)
        headers = {"Authorization": "Bearer " + access_token, "Accept": "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28"}
        user_response = await client.get(GITHUB_API + "/user", headers=headers)
        if user_response.status_code != 200 or user_response.json().get("login") != APPROVED_GITHUB_LOGIN:
            return RedirectResponse(frontend + "/#sherlock_launch_error=github_account_not_allowed", status_code=303)

    clean_tickets()
    ticket = secrets.token_urlsafe(32)
    tickets[ticket] = {"login": APPROVED_GITHUB_LOGIN, "expires_at": time.time() + TICKET_TTL_SECONDS}
    response = RedirectResponse(frontend + "/#sherlock_launch_ticket=" + quote(ticket), status_code=303)
    response.delete_cookie("sherlock_oauth_state", path="/auth/callback", secure=True, httponly=True, samesite="lax")
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.post("/api/training/dispatch")
async def dispatch_training(
    payload: LaunchRequest,
    request: Request,
    authorization: str = Header(default=""),
    origin: str = Header(default=""),
):
    if origin.rstrip("/") != frontend_origin:
        raise HTTPException(status_code=403, detail="Origin is not allowed.")
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="A fresh GitHub sign-in is required.")
    ticket = authorization[7:].strip()
    clean_tickets()
    entry = tickets.pop(ticket, None)  # single-use, including failed dispatch attempts
    if not entry or entry["expires_at"] <= time.time():
        raise HTTPException(status_code=401, detail="Launch ticket expired. Sign in again.")
    if entry["login"] != APPROVED_GITHUB_LOGIN:
        raise HTTPException(status_code=403, detail="GitHub account is not allowed.")

    # Serialize the active-run check and workflow dispatch. Without this lock,
    # simultaneous requests can both observe an idle workflow and enqueue two runs.
    async with dispatch_lock:
        return await _dispatch_training_locked(payload)


async def _dispatch_training_locked(payload: LaunchRequest):
    global last_dispatch_at
    now = time.time()
    if now - last_dispatch_at < DISPATCH_COOLDOWN_SECONDS:
        raise HTTPException(status_code=429, detail="Please wait before starting another training run.")
    try:
        inputs = payload.workflow_inputs()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    actions_token = required_env("GITHUB_ACTIONS_TOKEN")
    headers = {"Authorization": "Bearer " + actions_token, "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28"}
    async with httpx.AsyncClient(timeout=20.0) as client:
        workflow = await client.get(
            f"{GITHUB_API}/repos/{REPOSITORY}/actions/workflows/{WORKFLOW}", headers=headers
        )
        if workflow.status_code != 200 or workflow.json().get("state") != "active":
            raise HTTPException(status_code=503, detail="The Sherlock training workflow is unavailable.")
        for status in ("queued", "in_progress"):
            active = await client.get(
                f"{GITHUB_API}/repos/{REPOSITORY}/actions/workflows/{WORKFLOW}/runs",
                params={"per_page": 20, "status": status}, headers=headers,
            )
            if active.status_code == 200:
                runs = active.json().get("workflow_runs", [])
                if any(run.get("status") in ("queued", "in_progress") for run in runs):
                    raise HTTPException(status_code=409, detail="A Sherlock cloud training run is already queued or running.")
            elif active.status_code not in (404,):
                raise HTTPException(status_code=503, detail="Could not verify whether another training run is active.")

        response = await client.post(
            f"{GITHUB_API}/repos/{REPOSITORY}/actions/workflows/{WORKFLOW}/dispatches",
            headers=headers,
            json={"ref": "main", "inputs": inputs},
        )
    # GitHub's current workflow_dispatch REST response is HTTP 200 with
    # workflow_run_id/run URLs. Older API behavior returned 204; accept both.
    if response.status_code in (200, 204):
        last_dispatch_at = time.time()
        result = {"accepted": True, "workflow": WORKFLOW, "message": "Training workflow dispatched."}
        if response.status_code == 200:
            try:
                dispatch_data = response.json()
            except ValueError:
                dispatch_data = {}
            run_id = dispatch_data.get("workflow_run_id") if isinstance(dispatch_data, dict) else None
            if isinstance(run_id, int):
                result["workflow_run_id"] = run_id
            for key in ("run_url", "html_url"):
                value = dispatch_data.get(key) if isinstance(dispatch_data, dict) else None
                if isinstance(value, str) and value.startswith("https://github.com/"):
                    result[key] = value
        return result
    if response.status_code == 429:
        raise HTTPException(status_code=503, detail="GitHub is rate limiting workflow starts. Please retry shortly.")
    if response.status_code in (401, 403):
        raise HTTPException(status_code=403, detail="GitHub did not grant permission to start this workflow.")
    raise HTTPException(status_code=502, detail="GitHub did not accept the training workflow request.")


@app.post("/api/training/stop")
async def stop_training(
    request: Request,
    authorization: str = Header(default=""),
    origin: str = Header(default=""),
):
    """Cancel active training runs and verify that automatic continuation has stopped."""
    if origin.rstrip("/") != frontend_origin:
        raise HTTPException(status_code=403, detail="Origin is not allowed.")
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="A fresh GitHub sign-in is required.")
    ticket = authorization[7:].strip()
    clean_tickets()
    entry = tickets.pop(ticket, None)
    if not entry or entry["expires_at"] <= time.time():
        raise HTTPException(status_code=401, detail="Stop ticket expired. Sign in again.")
    if entry["login"] != APPROVED_GITHUB_LOGIN:
        raise HTTPException(status_code=403, detail="GitHub account is not allowed.")

    async with dispatch_lock:
        actions_token = required_env("GITHUB_ACTIONS_TOKEN")
        headers = {"Authorization": "Bearer " + actions_token, "Accept": "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28"}
        cancel_requested: set[int] = set()
        deadline = time.monotonic() + STOP_VERIFY_TIMEOUT_SECONDS
        consecutive_idle_checks = 0

        async with httpx.AsyncClient(timeout=20.0) as client:
            while True:
                active_runs: dict[int, dict] = {}
                for status in ("queued", "in_progress"):
                    page = 1
                    while True:
                        response = await client.get(
                            f"{GITHUB_API}/repos/{REPOSITORY}/actions/workflows/{WORKFLOW}/runs",
                            params={"per_page": 100, "page": page, "status": status}, headers=headers,
                        )
                        if response.status_code != 200:
                            raise HTTPException(status_code=503, detail="Could not verify active training runs; stop was not confirmed.")
                        runs = response.json().get("workflow_runs", [])
                        for run in runs:
                            run_id = run.get("id")
                            if isinstance(run_id, int) and run.get("status") in ("queued", "in_progress"):
                                active_runs[run_id] = run
                        if len(runs) < 100:
                            break
                        page += 1

                if not active_runs:
                    consecutive_idle_checks += 1
                    if consecutive_idle_checks >= 2:
                        return {
                            "accepted": True,
                            "stopped": True,
                            "cancelled_runs": len(cancel_requested),
                            "message": "No queued or running training workflows remain across consecutive checks. Latest and previous private checkpoints are preserved.",
                        }
                    if time.monotonic() >= deadline:
                        raise HTTPException(status_code=503, detail="GitHub has not confirmed a stable idle state. Check Actions before starting another run.")
                    await asyncio.sleep(STOP_POLL_INTERVAL_SECONDS)
                    continue

                consecutive_idle_checks = 0
                for run_id in active_runs:
                    if run_id in cancel_requested:
                        continue
                    cancel = await client.post(
                        f"{GITHUB_API}/repos/{REPOSITORY}/actions/runs/{run_id}/cancel",
                        headers=headers,
                    )
                    if cancel.status_code in (202, 409):
                        cancel_requested.add(run_id)
                    elif cancel.status_code != 404:
                        raise HTTPException(status_code=503, detail="GitHub could not request cancellation for every active training run; stop was not confirmed.")

                if time.monotonic() >= deadline:
                    raise HTTPException(
                        status_code=503,
                        detail="GitHub has not confirmed that every training workflow stopped. Check Actions before starting another run.",
                    )
                # Recheck repeatedly: the continuation job can queue its successor
                # while the current workflow is processing the cancellation request.
                await asyncio.sleep(STOP_POLL_INTERVAL_SECONDS)
