import json
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command

from app.config import settings
from app.schemas import LeadWebhookPayload
from app.graph import build_workflow
from app.tools import (
    init_db_pool,
    close_db_pool,
    upsert_lead_record,
    send_slack_approval_card,
    db_pool,
)

workflow_app = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global workflow_app
    await init_db_pool()
    async with AsyncPostgresSaver.from_conn_string(settings.database_url) as checkpointer:
        await checkpointer.setup()  # Creates LangGraph checkpoint tables automatically
        workflow_app = build_workflow(checkpointer)
        yield
    await close_db_pool()

app = FastAPI(title="Autonomous RevOps & Lead Enrichment Agent", lifespan=lifespan)

class ApprovalRequest(BaseModel):
    status: str  # "approved" or "rejected"

@app.post("/webhooks/lead-inbound")
async def ingest_lead(payload: LeadWebhookPayload):
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "thread_id": thread_id,
        "email": payload.email,
        "full_name": payload.full_name,
        "domain": payload.company_domain,
        "is_duplicate": False,
        "scraped_text": "",
        "icp_analysis": None,
        "matched_case_study": None,
        "draft": None,
        "approval_status": "processing",
    }

    await upsert_lead_record(
        thread_id=thread_id,
        email=payload.email,
        domain=payload.company_domain,
        status="processing",
    )

    # Runs until END (if duplicate/low-score) or pauses at human_approval interrupt
    result = await workflow_app.ainvoke(initial_state, config=config)

    if result.get("is_duplicate"):
        await upsert_lead_record(thread_id, payload.email, payload.company_domain, status="disqualified_duplicate")
        return {"thread_id": thread_id, "status": "disqualified_duplicate"}

    analysis = result.get("icp_analysis") or {}
    score = analysis.get("icp_score", 0)

    if score < 65:
        await upsert_lead_record(
            thread_id, payload.email, payload.company_domain,
            status="disqualified_low_icp", icp_score=score
        )
        return {"thread_id": thread_id, "status": "disqualified_low_icp", "icp_score": score}

    # Paused at human_approval gate
    draft_text = f"Subject: {result['draft']['subject_line']}\n\n{result['draft']['email_body']}"
    await upsert_lead_record(
        thread_id=thread_id,
        email=payload.email,
        domain=payload.company_domain,
        status="awaiting_approval",
        icp_score=score,
        matched_case_study=result.get("matched_case_study"),
        drafted_email=draft_text,
    )
    await send_slack_approval_card(thread_id, result)

    return {
        "thread_id": thread_id,
        "status": "awaiting_approval",
        "icp_score": score,
        "matched_case_study": result.get("matched_case_study"),
        "draft": result.get("draft"),
    }

@app.post("/webhooks/approve/{thread_id}")
async def resolve_approval_direct(thread_id: str, body: ApprovalRequest):
    """Direct JSON endpoint to resume a paused LangGraph thread (great for local testing & UI)."""
    if body.status not in {"approved", "rejected"}:
        raise HTTPException(status_code=400, detail="Status must be 'approved' or 'rejected'")

    config = {"configurable": {"thread_id": thread_id}}
    final_state = await workflow_app.ainvoke(
        Command(resume={"status": body.status}),
        config=config
    )

    if body.status == "rejected":
        await upsert_lead_record(
            thread_id, final_state["email"], final_state["domain"], status="rejected"
        )

    return {
        "thread_id": thread_id,
        "status": body.status,
        "crm_synced": body.status == "approved",
    }

@app.post("/webhooks/slack-action")
async def slack_interactive_webhook(request: Request):
    """Receives interactive button clicks from Slack Block Kit cards."""
    form_data = await request.form()
    raw_payload = form_data.get("payload")
    if not raw_payload:
        raise HTTPException(status_code=400, detail="Missing Slack payload")

    payload = json.loads(raw_payload)
    action = payload["actions"][0]
    action_id = action["action_id"]
    thread_id = action["value"]

    decision = "approved" if action_id == "approve_lead" else "rejected"
    config = {"configurable": {"thread_id": thread_id}}

    final_state = await workflow_app.ainvoke(
        Command(resume={"status": decision}),
        config=config
    )

    if decision == "rejected":
        await upsert_lead_record(
            thread_id, final_state["email"], final_state["domain"], status="rejected"
        )

    return {"text": f"Lead `{final_state['domain']}` marked as *{decision.upper()}*."}

@app.get("/leads")
async def list_leads():
    """Fetches all processed leads for your audit dashboard or Loom demo."""
    async with db_pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT thread_id, email, domain, icp_score, status, matched_case_study, created_at FROM leads ORDER BY created_at DESC"
            )
            rows = await cur.fetchall()
            return [
                {
                    "thread_id": r[0],
                    "email": r[1],
                    "domain": r[2],
                    "icp_score": r[3],
                    "status": r[4],
                    "matched_case_study": r[5],
                    "created_at": r[6].isoformat() if r[6] else None,
                }
                for r in rows
            ]