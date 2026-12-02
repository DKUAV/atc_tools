CREATE TABLE submissions (
    id uuid PRIMARY KEY,
    series uuid NOT NULL,
    revision integer NOT NULL CHECK (revision > 0),
    owner text NOT NULL REFERENCES accounts(username),
    request json NOT NULL,
    state text NOT NULL DEFAULT 'queued'
        CHECK (state IN ('queued', 'running', 'failed', 'rejected', 'verified', 'archived')),
    stages json NOT NULL DEFAULT '{}',
    agreement json,
    error text,
    created_at text NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    UNIQUE (series, revision)
);

CREATE TABLE submission_inputs (
    submission_id uuid NOT NULL REFERENCES submissions(id),
    purpose text NOT NULL CHECK (purpose IN ('model', 'source', 'dataset')),
    asset_id uuid NOT NULL REFERENCES assets(id),
    PRIMARY KEY (submission_id, purpose)
);

CREATE INDEX submission_queue ON submissions (created_at, id) WHERE state = 'queued';
CREATE INDEX submission_owner ON submissions (owner, created_at DESC);
CREATE INDEX submission_assets ON submission_inputs (asset_id);
