"""In-memory sessions for the web demo; artifacts live on disk in outputs/<session_id>/.

A session holds everything later steps need: the analysis (Step 2), the latest plan and sim spec (Steps 3-4),
and the approval history. `extra` is free space for later features (the sim run keeps its state there).
"""
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

SESSION_ID_RE = re.compile(r"^[0-9a-f]{12}$")
SESSION_EXPIRED = "Session expired (the server restarted?). Analyze the photo again."


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Session:
    id: str
    dir: Path
    mode: str            # "gemma" | "sample" | "mock"
    model: str           # the model that produced the analysis
    instruction: str
    image: dict          # {"path": "outputs/<id>/photo.jpg", "width": int, "height": int}
    analysis: dict       # the analyze response sent to the page
    created_at: str = field(default_factory=utc_now)
    plan: Optional[dict] = None       # latest approved plan
    spec: Optional[dict] = None       # latest sim_spec.json
    approvals: list = field(default_factory=list)  # choices.json history
    extra: dict = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def file(self, name) -> Path:
        return self.dir / name


class SessionStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex[:12]

    def folder(self, session_id: str) -> Path:
        d = self.root / session_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def add(self, session: Session) -> Session:
        with self._lock:
            self._sessions[session.id] = session
        return session

    def get(self, session_id: Any) -> Session:
        """-> Session; KeyError(SESSION_EXPIRED) for malformed or unknown ids."""
        if not isinstance(session_id, str) or not SESSION_ID_RE.match(session_id):
            raise KeyError(SESSION_EXPIRED)
        with self._lock:
            s = self._sessions.get(session_id)
        if s is None:
            raise KeyError(SESSION_EXPIRED)
        return s
