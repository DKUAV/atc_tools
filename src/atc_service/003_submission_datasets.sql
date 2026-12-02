ALTER TABLE submission_inputs RENAME TO submission_inputs_v2;

CREATE TABLE submission_inputs (
    submission_id uuid NOT NULL REFERENCES submissions(id),
    purpose text NOT NULL CHECK (purpose IN ('model', 'source', 'dataset', 'calibration', 'validation')),
    asset_id uuid NOT NULL REFERENCES assets(id),
    PRIMARY KEY (submission_id, purpose)
);

INSERT INTO submission_inputs (submission_id, purpose, asset_id)
    SELECT submission_id, purpose, asset_id FROM submission_inputs_v2;
DROP TABLE submission_inputs_v2;

CREATE INDEX submission_assets ON submission_inputs (asset_id);
