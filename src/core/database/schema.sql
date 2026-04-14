PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    total_count INTEGER NOT NULL DEFAULT 0,
    grade_a_count INTEGER NOT NULL DEFAULT 0,
    grade_b_count INTEGER NOT NULL DEFAULT 0,
    grade_c_count INTEGER NOT NULL DEFAULT 0,
    review_count INTEGER NOT NULL DEFAULT 0,
    mean_confidence REAL NOT NULL DEFAULT 0,
    drift_score REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'OPEN'
);

CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id TEXT NOT NULL UNIQUE,
    batch_id TEXT,
    image_path TEXT NOT NULL,
    mask_path TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    pred_grade TEXT,
    pred_confidence REAL DEFAULT 0,
    feature_rh REAL DEFAULT 0,
    feature_delta_e REAL DEFAULT 0,
    feature_tc REAL DEFAULT 0,
    review_flag INTEGER NOT NULL DEFAULT 0,
    review_priority INTEGER NOT NULL DEFAULT 0,
    human_label TEXT,
    review_status TEXT NOT NULL DEFAULT 'PENDING',
    task_status TEXT NOT NULL DEFAULT 'PENDING',
    model_version_seg TEXT,
    model_version_cls TEXT,
    remark TEXT,
    FOREIGN KEY (batch_id) REFERENCES batches(batch_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL UNIQUE,
    sample_id TEXT,
    batch_id TEXT,
    task_type TEXT NOT NULL DEFAULT 'ANALYSIS',
    task_status TEXT NOT NULL DEFAULT 'PENDING',
    priority INTEGER NOT NULL DEFAULT 50,
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (sample_id) REFERENCES samples(sample_id) ON DELETE SET NULL,
    FOREIGN KEY (batch_id) REFERENCES batches(batch_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_type TEXT NOT NULL,
    version TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'LOADED',
    loaded INTEGER NOT NULL DEFAULT 1,
    validated INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    remark TEXT,
    active INTEGER NOT NULL DEFAULT 1,
    UNIQUE(model_type, version)
);

CREATE TABLE IF NOT EXISTS settings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL UNIQUE,
    value TEXT,
    value_type TEXT NOT NULL DEFAULT 'string',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS review_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id TEXT NOT NULL,
    previous_label TEXT,
    confirmed_label TEXT,
    operator TEXT DEFAULT 'system',
    note TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (sample_id) REFERENCES samples(sample_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_samples_batch_id ON samples(batch_id);
CREATE INDEX IF NOT EXISTS idx_samples_review_flag ON samples(review_flag);
CREATE INDEX IF NOT EXISTS idx_samples_pred_grade ON samples(pred_grade);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(task_status);
