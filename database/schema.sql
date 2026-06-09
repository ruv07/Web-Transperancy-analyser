-- ============================================================
-- ProjectWebAnalyzerdb - Web Transparency Analyser
-- MySQL Schema
-- Connection: mysql -u root -p  (password: yatharthm.)
-- ============================================================

CREATE DATABASE IF NOT EXISTS ProjectWebAnalyzerdb;
USE ProjectWebAnalyzerdb;

-- ─────────────────────────────────────────
-- 1. USERS
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS users (
    id            INT AUTO_INCREMENT PRIMARY KEY,
    name          VARCHAR(100)        NOT NULL,
    username      VARCHAR(50)         NOT NULL UNIQUE,
    password_hash VARCHAR(255)        NOT NULL,
    created_at    DATETIME            DEFAULT CURRENT_TIMESTAMP,
    last_login    DATETIME            NULL
);

-- ─────────────────────────────────────────
-- 2. ANALYSIS RUNS  (one row per URL submission)
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS analysis_runs (
    id                  INT AUTO_INCREMENT PRIMARY KEY,
    user_id             INT             NOT NULL,
    url                 TEXT            NOT NULL,
    analysis_type       ENUM('content','image') NOT NULL DEFAULT 'content',
    status              ENUM('pending','processing','done','failed') DEFAULT 'pending',
    transparency_score  FLOAT           NULL,          -- 0-100
    risk_label          VARCHAR(30)     NULL,          -- Transparent / Moderate / High Manipulation
    product_name        VARCHAR(255)    NULL,
    product_category    VARCHAR(255)    NULL,
    raw_text            LONGTEXT        NULL,
    cleaned_text        LONGTEXT        NULL,
    created_at          DATETIME        DEFAULT CURRENT_TIMESTAMP,
    completed_at        DATETIME        NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

-- ─────────────────────────────────────────
-- 3. DARK PATTERN FLAGS  (per-run flags)
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS dark_pattern_flags (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    run_id          INT             NOT NULL,
    pattern_type    VARCHAR(100)    NOT NULL,   -- e.g. "Fake Countdown", "Hidden Cancellation"
    severity        ENUM('low','medium','high') DEFAULT 'medium',
    description     TEXT            NULL,
    evidence        TEXT            NULL,       -- snippet or CSS selector
    detected_at     DATETIME        DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
);

-- ─────────────────────────────────────────
-- 4. NLP FEATURES  (TF-IDF / BERT tokens)
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS nlp_features (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    run_id      INT             NOT NULL,
    token       VARCHAR(255)    NOT NULL,
    tfidf_score FLOAT           NULL,
    bert_score  FLOAT           NULL,
    is_trigger  BOOLEAN         DEFAULT FALSE,  -- flagged as manipulation trigger
    FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
);

-- ─────────────────────────────────────────
-- 5. NAMED ENTITIES  (NER output)
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS named_entities (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    run_id      INT             NOT NULL,
    entity_text VARCHAR(255)    NOT NULL,
    entity_type VARCHAR(50)     NOT NULL,   -- PRODUCT, ORG, PRICE, DATE …
    FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
);

-- ─────────────────────────────────────────
-- 6. PRODUCT SEARCH RESULTS  (marketplace results)
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS product_results (
    id                  INT AUTO_INCREMENT PRIMARY KEY,
    run_id              INT             NOT NULL,
    platform            VARCHAR(100)    NOT NULL,   -- Amazon, Flipkart …
    product_title       VARCHAR(500)    NOT NULL,
    product_url         TEXT            NULL,
    price               DECIMAL(10,2)   NULL,
    currency            VARCHAR(10)     DEFAULT 'INR',
    delivery_days       INT             NULL,
    transparency_score  FLOAT           NULL,
    rating              FLOAT           NULL,
    scraped_at          DATETIME        DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
);

-- ─────────────────────────────────────────
-- 7. OUTLIER LOG  (EDA / data-quality tracking)
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS outlier_log (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    run_id      INT             NOT NULL,
    field_name  VARCHAR(100)    NOT NULL,
    raw_value   TEXT            NULL,
    reason      VARCHAR(255)    NULL,
    logged_at   DATETIME        DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
);

-- ─────────────────────────────────────────
-- 8. IMAGE ANALYSIS  (Computer Vision)
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS image_analysis (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    run_id          INT             NOT NULL,
    screenshot_path VARCHAR(500)    NULL,
    has_countdown   BOOLEAN         DEFAULT FALSE,
    has_prechecked  BOOLEAN         DEFAULT FALSE,
    has_hidden_cancel BOOLEAN       DEFAULT FALSE,
    visual_hierarchy_score FLOAT    NULL,   -- 0-100, higher = more balanced
    vision_notes    TEXT            NULL,
    analysed_at     DATETIME        DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
);

-- ─────────────────────────────────────────
-- Indexes for performance
-- ─────────────────────────────────────────
CREATE INDEX idx_runs_user    ON analysis_runs(user_id);
CREATE INDEX idx_runs_status  ON analysis_runs(status);
CREATE INDEX idx_flags_run    ON dark_pattern_flags(run_id);
CREATE INDEX idx_nlp_run      ON nlp_features(run_id);
CREATE INDEX idx_products_run ON product_results(run_id);

-- ─────────────────────────────────────────
-- 9. IMAGE ANALYSES  (standalone image upload results)
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS image_analyses (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    user_id         INT             NOT NULL,
    filename        VARCHAR(255)    NOT NULL,
    product_name    VARCHAR(255)    NULL,
    brand           VARCHAR(100)    NULL,
    confidence      ENUM('high','medium','low') DEFAULT 'medium',
    ocr_raw         TEXT            NULL,
    price_results_json LONGTEXT     NULL,
    deal_score      INT             NULL,
    verdict         VARCHAR(50)     NULL,
    created_at      DATETIME        DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_imganalysis_user ON image_analyses(user_id);
