"""Background analysis jobs: enqueue, then poll status."""

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from api import compute, jobs
from api.routes.stock import _validate

router = APIRouter(prefix="/jobs")


@router.post("/analysis", status_code=202)
def submit_analysis(ticker: str, timeframe: str = "1y"):
    _validate(ticker, timeframe)
    try:
        job = jobs.submit("analysis", {"ticker": ticker, "timeframe": timeframe})
    except jobs.QueueFull:
        return JSONResponse(status_code=503, content={"detail": "Analysis queue is full, retry later"},
                            headers={"Retry-After": "30"})
    return {"job_id": job["id"], "status": job["status"], "poll": f"/api/jobs/{job['id']}",
            "company": compute.company_for(ticker)}


@router.get("/{job_id}")
def job_status(job_id: str):
    if not (len(job_id) == 32 and all(c in "0123456789abcdef" for c in job_id)):
        raise HTTPException(status_code=404, detail="Unknown job")
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job")
    out = {k: job[k] for k in ("id", "kind", "status", "attempts", "created_at", "started_at", "finished_at")}
    out["params"] = job["params"]
    if job["status"] == "done":
        out["result"] = job["result"]
    if job["status"] in ("failed", "dead") or (job["status"] == "queued" and job["error"]):
        out["error"] = "analysis failed" if job["status"] == "dead" else "retrying"
    return out
