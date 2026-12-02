import httpx
from bs4 import BeautifulSoup
from psycopg_pool import AsyncConnectionPool
from pgvector.psycopg import register_vector_async
from langchain_openai import OpenAIEmbeddings
from app.config import settings

embeddings_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=settings.openai_api_key
)

# Shared async connection pool initialized in FastAPI lifespan
db_pool: AsyncConnectionPool | None = None

async def configure_conn(conn):
    await register_vector_async(conn)

async def init_db_pool():
    global db_pool
    db_pool = AsyncConnectionPool(
        conninfo=settings.database_url,
        min_size=2,
        max_size=10,
        configure=configure_conn,
        open=False
    )
    await db_pool.open()
    await seed_case_studies_if_empty()

async def close_db_pool():
    if db_pool:
        await db_pool.close()

async def seed_case_studies_if_empty():
    """Seeds sample case studies with real embeddings on first boot."""
    sample_studies = [
        (
            "Automated KYC & Merchant Onboarding",
            "FinTech",
            "Cut merchant verification time by 78% for a Series A payments platform using automated document checks and CRM sync."
        ),
        (
            "AI Tier-2 Support & Refund Triage",
            "B2B SaaS",
            "Reduced support ticket resolution time from 14 hours to 4 minutes for a 50-person developer tools startup."
        ),
        (
            "Outbound RevOps & Account Enrichment Pipeline",
            "E-Commerce",
            "Saved 22 SDR hours per week by enriching inbound Shopify Plus leads and routing high-intent buyers to Slack."
        ),
    ]
    async with db_pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT COUNT(*) FROM case_studies")
            row = await cur.fetchone()
            if row and row[0] == 0:
                for title, industry, summary in sample_studies:
                    vec = await embeddings_model.aembed_query(f"{industry}: {summary}")
                    await cur.execute(
                        "INSERT INTO case_studies (title, industry, summary, embedding) VALUES (%s, %s, %s, %s)",
                        (title, industry, summary, vec)
                    )
                await conn.commit()

async def check_crm_duplicate(domain: str) -> bool:
    """Checks if the normalized domain already exists in crm_accounts."""
    clean_domain = domain.lower().replace("https://", "").replace("http://", "").replace("www.", "").strip("/")
    async with db_pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT 1 FROM crm_accounts WHERE LOWER(domain) = %s LIMIT 1", (clean_domain,))
            return (await cur.fetchone()) is not None

async def scrape_domain_text(domain: str) -> str:
    """Fetches homepage text asynchronously and strips boilerplate HTML tags."""
    url = domain if domain.startswith("http") else f"https://{domain}"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; RevOpsBot/1.0)"}
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "svg"]):
                tag.decompose()
            text = " ".join(soup.get_text(separator=" ").split())
            return text[:6000] if text else f"No readable text extracted from {domain}."
    except Exception as e:
        return f"Website scrape fallback for {domain} (Error: {str(e)}). Evaluate based on domain name."

async def find_similar_case_study(company_summary: str) -> str:
    """Performs cosine similarity search in pgvector to find the closest case study."""
    query_vec = await embeddings_model.aembed_query(company_summary)
    async with db_pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT title, summary
                FROM case_studies
                ORDER BY embedding <=> %s::vector
                LIMIT 1
                """,
                (query_vec,)
            )
            row = await cur.fetchone()
            if row:
                return f"{row[0]} — {row[1]}"
            return "General B2B Automation Case Study — Reduced manual ops workload by 65%."

async def upsert_lead_record(
    thread_id: str,
    email: str,
    domain: str,
    status: str,
    icp_score: int | None = None,
    matched_case_study: str | None = None,
    drafted_email: str | None = None,
):
    """Persists lead pipeline state and audit log in PostgreSQL."""
    async with db_pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO leads (thread_id, email, domain, icp_score, matched_case_study, drafted_email, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (thread_id) DO UPDATE SET
                    icp_score = COALESCE(EXCLUDED.icp_score, leads.icp_score),
                    matched_case_study = COALESCE(EXCLUDED.matched_case_study, leads.matched_case_study),
                    drafted_email = COALESCE(EXCLUDED.drafted_email, leads.drafted_email),
                    status = EXCLUDED.status
                """,
                (thread_id, email, domain, icp_score, matched_case_study, drafted_email, status)
            )
            await conn.commit()

async def save_lead_to_crm(state: dict):
    """Writes an approved lead into crm_accounts and marks the lead approved."""
    clean_domain = state["domain"].lower().replace("https://", "").replace("http://", "").replace("www.", "").strip("/")
    company_name = clean_domain.split(".")[0].capitalize()
    async with db_pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO crm_accounts (domain, company_name, owner_email, status)
                VALUES (%s, %s, %s, 'qualified_lead')
                ON CONFLICT (domain) DO NOTHING
                """,
                (clean_domain, company_name, "sales@ourcompany.com")
            )
            await cur.execute(
                "UPDATE leads SET status = 'approved' WHERE thread_id = %s",
                (state["thread_id"],)
            )
            await conn.commit()

async def send_slack_approval_card(thread_id: str, state: dict):
    """Posts an interactive Slack Block Kit approval message (or logs locally if webhook unset)."""
    draft = state.get("draft", {})
    analysis = state.get("icp_analysis", {})
    blocks = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": f"New Qualified Lead: {state['domain']} (Score: {analysis.get('icp_score')}/100)"}
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"*Contact:* {state['full_name']} ({state['email']})\n"
                    f"*Summary:* {analysis.get('company_summary')}\n"
                    f"*Matched Case Study:* {state.get('matched_case_study')}\n\n"
                    f"*Draft Subject:* {draft.get('subject_line')}\n"
                    f"```{draft.get('email_body')}```"
                )
            }
        },
        {
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Approve & Sync CRM"},
                    "style": "primary",
                    "value": thread_id,
                    "action_id": "approve_lead"
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Reject"},
                    "style": "danger",
                    "value": thread_id,
                    "action_id": "reject_lead"
                }
            ]
        }
    ]

    if not settings.slack_webhook_url:
        print(f"\n[SLACK MOCK CARD | thread_id={thread_id}]\n{blocks[1]['text']['text']}\n")
        return

    async with httpx.AsyncClient(timeout=8.0) as client:
        await client.post(settings.slack_webhook_url, json={"blocks": blocks})