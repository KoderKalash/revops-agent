CREATE EXTENSION IF NOT EXISTS vector;

-- Existing CRM accounts for deduplication
CREATE TABLE crm_accounts (
    id SERIAL PRIMARY KEY,
    domain TEXT UNIQUE NOT NULL,
    company_name TEXT NOT NULL,
    owner_email TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active'
);

-- Incoming leads & agent execution audit trail
CREATE TABLE leads (
    id SERIAL PRIMARY KEY,
    thread_id TEXT UNIQUE NOT NULL,
    email TEXT NOT NULL,
    domain TEXT NOT NULL,
    icp_score INT,
    matched_case_study TEXT,
    drafted_email TEXT,
    status TEXT NOT NULL DEFAULT 'processing', -- processing | awaiting_approval | approved | rejected | disqualified
    created_at TIMESTAMP DEFAULT NOW()
);

-- Past case studies for pgvector similarity matching
CREATE TABLE case_studies (
    id SERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    industry TEXT NOT NULL,
    summary TEXT NOT NULL,
    embedding vector(1536)
);

-- Seed mock CRM data to test deduplication
INSERT INTO crm_accounts (domain, company_name, owner_email) VALUES
('stripe.com', 'Stripe', 'alex@ourcompany.com'),
('linear.app', 'Linear', 'sarah@ourcompany.com');