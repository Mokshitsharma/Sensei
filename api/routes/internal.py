"""Internal trigger for the scheduler role.

AWS EventBridge (infra/) calls POST /api/internal/scheduler-tick on a cron
with the shared token in the `X-Scheduler-Token` header; the API only
enqueues a `scheduler_tick` job and the worker runs it. If
SENSEI_SCHEDULER_TOKEN is unset the route does not exist (404).
"""

import hmac
import os

from fastapi import APIRouter, Header, HTTPException

from api import jobs

router = APIRouter(prefix="/internal")


@router.post("/scheduler-tick", status_code=202)
def scheduler_tick(x_scheduler_token: str | None = Header(default=None)):
    expected = os.environ.get("SENSEI_SCHEDULER_TOKEN", "")
    if not expected:
        raise HTTPException(status_code=404, detail="Not Found")
    if not x_scheduler_token or not hmac.compare_digest(x_scheduler_token.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="bad scheduler token")
    job = jobs.submit("scheduler_tick", {"skip_ingest": False})
    return {"job_id": job["id"], "status": job["status"]}
