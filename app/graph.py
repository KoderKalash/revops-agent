from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langgraph.types import interrupt
from langchain_openai import ChatOpenAI
from app.schemas import ICPAnalysis, OutreachDraft
from app.tools import check_crm_duplicate, scrape_domain_text, find_similar_case_study, save_lead_to_crm

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

class AgentState(TypedDict):
    thread_id: str
    email: str
    full_name: str
    domain: str
    is_duplicate: bool
    scraped_text: str
    icp_analysis: Optional[dict]
    matched_case_study: Optional[str]
    draft: Optional[dict]
    approval_status: str  # pending | approved | rejected

async def ingest_and_enrich(state: AgentState) -> dict:
    is_dup = await check_crm_duplicate(state["domain"])
    if is_dup:
        return {"is_duplicate": True, "approval_status": "disqualified_duplicate"}
    
    site_text = await scrape_domain_text(state["domain"])
    return {"is_duplicate": False, "scraped_text": site_text}

def route_after_enrich(state: AgentState) -> str:
    return END if state.get("is_duplicate") else "score_icp"

async def score_icp(state: AgentState) -> dict:
    structured_llm = llm.with_structured_output(ICPAnalysis)
    prompt = (
        f"Evaluate if {state['domain']} fits a B2B SaaS/Tech company with 10-200 employees.\n"
        f"Website content:\n{state['scraped_text'][:4000]}"
    )
    result: ICPAnalysis = await structured_llm.ainvoke(prompt)
    case_study = await find_similar_case_study(result.company_summary)
    return {
        "icp_analysis": result.model_dump(),
        "matched_case_study": case_study
    }

def route_after_score(state: AgentState) -> str:
    score = state["icp_analysis"]["icp_score"]
    return "draft_outreach" if score >= 65 else END

async def draft_outreach(state: AgentState) -> dict:
    structured_llm = llm.with_structured_output(OutreachDraft)
    prompt = (
        f"Write a concise outreach email to {state['full_name']} ({state['email']}).\n"
        f"Company summary: {state['icp_analysis']['company_summary']}\n"
        f"Relevant case study to reference: {state['matched_case_study']}"
    )
    draft: OutreachDraft = await structured_llm.ainvoke(prompt)
    return {"draft": draft.model_dump(), "approval_status": "pending"}

async def human_approval_gate(state: AgentState) -> dict:
    # Pauses execution and persists full state to Postgres until resumed via Slack webhook
    decision = interrupt({
        "message": "Approve outreach draft?",
        "lead": state["email"],
        "score": state["icp_analysis"]["icp_score"],
        "draft": state["draft"]
    })
    return {"approval_status": decision.get("status", "rejected")}

async def execute_crm_sync(state: AgentState) -> dict:
    if state["approval_status"] == "approved":
        await save_lead_to_crm(state)
    return {}

def build_workflow(checkpointer):
    builder = StateGraph(AgentState)
    builder.add_node("ingest_and_enrich", ingest_and_enrich)
    builder.add_node("score_icp", score_icp)
    builder.add_node("draft_outreach", draft_outreach)
    builder.add_node("human_approval", human_approval_gate)
    builder.add_node("execute_crm_sync", execute_crm_sync)

    builder.set_entry_point("ingest_and_enrich")
    builder.add_conditional_edges("ingest_and_enrich", route_after_enrich)
    builder.add_conditional_edges("score_icp", route_after_score)
    builder.add_edge("draft_outreach", "human_approval")
    builder.add_edge("human_approval", "execute_crm_sync")
    builder.add_edge("execute_crm_sync", END)

    return builder.compile(checkpointer=checkpointer)