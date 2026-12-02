from pydantic import BaseModel, Field

class LeadWebhookPayload(BaseModel):
    email: str
    full_name: str
    company_domain: str

class ICPAnalysis(BaseModel):
    company_summary: str = Field(description="2-sentence summary of what the company sells.")
    industry: str = Field(description="Primary industry vertical, e.g., B2B SaaS, FinTech, E-Commerce.")
    icp_score: int = Field(ge=0, le=100, description="Fit score from 0 to 100.")
    reasoning: str = Field(description="Concise justification for the score.")

class OutreachDraft(BaseModel):
    subject_line: str = Field(max_length=80)
    email_body: str = Field(description="Hyper-personalized 4-sentence email referencing their product and our case study.")