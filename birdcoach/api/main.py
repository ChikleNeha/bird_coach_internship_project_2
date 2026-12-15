"""FastAPI app: POST /v1/sessions, SSE /v1/tutor/{id}/stream, WebSocket /v1/tutor/{id}, health and a demo page."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from birdcoach.api.deps import AppContext, build_context
from birdcoach.api.schemas import SessionIn, SessionOut, TargetView
from birdcoach.config import Settings, get_settings
from birdcoach.core.logging import configure_logging, hash_user_id

STATIC = Path(__file__).parent / "static"
APP_DIR = STATIC / "app"


def create_app(settings: Settings | None = None, provider: Any = None, demo_rebase: bool = True) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging()
        app.state.ctx = build_context(settings, provider, demo_rebase)
        yield

    app = FastAPI(title="BirdCoach", version="1.0.0", lifespan=lifespan)

    def ctx_of(request: Request | WebSocket) -> AppContext:
        return request.app.state.ctx  # type: ignore[no-any-return]

    def session_or_404(ctx: AppContext, sid: str) -> Any:
        s = ctx.sessions.get(sid)
        if s is None:
            raise HTTPException(404, "unknown session")
        return s

    @app.get("/v1/health")
    async def health(request: Request) -> dict[str, Any]:
        c = ctx_of(request)
        return {"status": "ok", "model_version": c.version, "learners": len(c.store), "provider": getattr(c.workflow.provider, "name", "custom")}

    @app.get("/v1/learners")
    async def learners(request: Request, limit: int = 12) -> list[dict[str, str]]:
        c = ctx_of(request)
        return [{"user_id": u, "cefr_level": c.store.get(u).cefr} for u in c.store.user_ids()[:limit]]  # type: ignore[union-attr]

    @app.post("/v1/sessions", response_model=SessionOut)
    async def create_session(body: SessionIn, request: Request) -> SessionOut:
        c = ctx_of(request)
        if c.limiter and not c.limiter.allow(body.user_id):
            raise HTTPException(429, "rate limit")
        known = c.store.get(body.user_id)
        cefr = known.cefr if known else (body.cefr_level or "A1")
        s = await c.workflow.start_session(body.user_id, cefr, body.now)
        c.sessions[s.session_id] = s
        diag_targets = [TargetView(lemma=t.lemma, p_now=t.p_now, half_life_h=t.half_life_h, delta_t_h=t.delta_t_h) for t in s.targets]
        es = sum(t.p_now for t in s.targets) / max(1, len(s.targets))
        return SessionOut(session_id=s.session_id, user_id=s.user_id, cefr_level=s.cefr, scene_id=s.scene_id, scene_title=s.title, steps=len(s.beats) - 1, roleplay_words=s.roleplay_words, lab_words=s.lab_words, targets=diag_targets,
                          expected_success=es, cold_start=known is None or known.n_events < 20,
                          grammar_notes=[n.note_id for n in s.notes], model_version=c.version)

    @app.get("/v1/tutor/{session_id}/stream")
    async def stream(session_id: str, request: Request, reply: str | None = Query(default=None, max_length=2000)) -> EventSourceResponse:
        c = ctx_of(request)
        s = session_or_404(c, session_id)
        if c.limiter and not c.limiter.allow(s.user_id):
            raise HTTPException(429, "rate limit")

        async def gen() -> AsyncIterator[dict[str, str]]:
            async for f in c.workflow.run_turn(s, reply):
                yield {"event": f.type, "data": json.dumps(f.model_dump(), ensure_ascii=False) if f.type != "token" else json.dumps({"text": f.text}, ensure_ascii=False)}

        return EventSourceResponse(gen())

    @app.websocket("/v1/tutor/{session_id}")
    async def ws(websocket: WebSocket, session_id: str) -> None:
        c = ctx_of(websocket)
        s = c.sessions.get(session_id)
        await websocket.accept()
        if s is None:
            await websocket.send_json({"type": "error", "text": "unknown session"})
            await websocket.close(code=4404)
            return
        try:
            while True:
                msg = await websocket.receive_json()
                async for f in c.workflow.run_turn(s, msg.get("reply")):
                    await websocket.send_json(f.model_dump())
                if s.ended:
                    await websocket.close()
                    return
        except WebSocketDisconnect:
            return

    if (APP_DIR / "assets").exists():  # compiled React app (frontend/ -> `npm run build`)
        app.mount("/assets", StaticFiles(directory=APP_DIR / "assets"), name="assets")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        page = APP_DIR / "index.html"
        if not page.exists():
            return "<h1>BirdCoach API is running</h1><p>The UI is not built: run <code>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</code>.</p>"
        return page.read_text(encoding="utf-8")

    log_hash = hash_user_id  # noqa: F841 (kept so logs never carry raw ids)
    return app


app = create_app()
