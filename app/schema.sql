CREATE EXTENSION IF NOT EXISTS vector;

-- Project 1: past tickets, searchable by keyword and by meaning
CREATE TABLE IF NOT EXISTS tickets (
    id           integer PRIMARY KEY,
    title        text NOT NULL,
    body         text NOT NULL,
    type         text,
    created_at   timestamptz NOT NULL,
    is_duplicate boolean NOT NULL DEFAULT false,
    duplicate_of integer,
    split        text NOT NULL,            -- train / val / test, split by time
    tsv          tsvector GENERATED ALWAYS AS (
                     setweight(to_tsvector('english', title), 'A') ||
                     setweight(to_tsvector('english', body), 'B')) STORED,
    emb_base     vector(384),              -- original embedding model
    emb_tuned    vector(384)               -- our fine-tuned model
);
CREATE INDEX IF NOT EXISTS tickets_tsv ON tickets USING gin (tsv);

-- Project 2: agent runs and the actions waiting for a person
CREATE TABLE IF NOT EXISTS runs (
    id             bigserial PRIMARY KEY,
    source         text NOT NULL,          -- api / webhook / eval
    title          text NOT NULL,
    body           text NOT NULL,
    status         text NOT NULL DEFAULT 'running',
    backend        text NOT NULL,
    model          text NOT NULL,
    prompt_version text NOT NULL,
    decision       jsonb,
    error          text,
    input_tokens   integer NOT NULL DEFAULT 0,
    output_tokens  integer NOT NULL DEFAULT 0,
    cost_usd       numeric(12,6) NOT NULL DEFAULT 0,
    latency_ms     integer,
    created_at     timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS actions (
    id         bigserial PRIMARY KEY,
    run_id     bigint NOT NULL REFERENCES runs(id),
    kind       text NOT NULL,
    payload    jsonb NOT NULL,
    status     text NOT NULL DEFAULT 'pending',   -- pending / approved / rejected
    decided_at timestamptz
);
CREATE TABLE IF NOT EXISTS webhook_events (
    delivery_id text PRIMARY KEY,                 -- stops a repeated delivery running twice
    event       text NOT NULL,
    received_at timestamptz NOT NULL DEFAULT now()
);

-- Project 3: every step the agent took, eval scores and human labels
CREATE TABLE IF NOT EXISTS spans (
    id         bigserial PRIMARY KEY,
    run_id     bigint NOT NULL REFERENCES runs(id),
    step       integer NOT NULL,
    kind       text NOT NULL,                     -- llm / tool
    name       text NOT NULL,
    input      jsonb,
    output     jsonb,
    error      text,
    latency_ms integer NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_runs (
    id             bigserial PRIMARY KEY,
    backend        text NOT NULL,
    model          text NOT NULL,
    prompt_version text NOT NULL,
    summary        jsonb,
    created_at     timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS eval_results (
    eval_run_id bigint NOT NULL REFERENCES eval_runs(id),
    case_id     text NOT NULL,
    category    text NOT NULL,
    run_id      bigint REFERENCES runs(id),
    checks      jsonb NOT NULL,
    PRIMARY KEY (eval_run_id, case_id)
);
CREATE TABLE IF NOT EXISTS reply_labels (
    run_id     bigint NOT NULL REFERENCES runs(id),
    labeller   text NOT NULL,                     -- human / llm-judge
    passed     boolean NOT NULL,
    reason     text,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, labeller)
);
CREATE INDEX IF NOT EXISTS tickets_duplicate_of ON tickets (duplicate_of);
