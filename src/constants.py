"""Constants for the research pipeline — thresholds, limits, and configuration values."""

# ---------------------------------------------------------------------------
# Text length thresholds
# ---------------------------------------------------------------------------
MIN_RESEARCH_QUESTION_CHARS = 20
MIN_EXECUTIVE_SUMMARY_CHARS = 200
MIN_SECTION_CONTENT_CHARS = 300
MIN_REPORT_WORD_COUNT = 500
MIN_EXTRACT_CHARS = 100

DRAFT_SUMMARY_MAX_CHARS = 800
DRAFT_INTRO_MAX_CHARS = 500
ERROR_CONTEXT_MAX_CHARS = 500
SNIPPET_MAX_CHARS = 200
FINDING_MAX_CHARS = 300
FINDING_SHORT_MAX_CHARS = 100

# ---------------------------------------------------------------------------
# Collection limits
# ---------------------------------------------------------------------------
MAX_RETAINED_RUNS = 50
MAX_THIN_REPORT_PATTERNS = 100
MAX_PROVIDER_FAILURES = 200
MAX_RECENT_RUNS = 52

# ---------------------------------------------------------------------------
# Search and retrieval
# ---------------------------------------------------------------------------
IVFFLAT_LISTS = 100  # pgvector index parameter
SEARCH_ADAPTER_TIMEOUT_SECONDS = 30.0
SEARCH_MAX_CONCURRENT = 8
SEED_SEARCH_MAX_CONCURRENT = 4
FOUNDATION_QUERY_MAX_COUNT = 12
DDGS_SEARCH_TIMEOUT_SECONDS = 12.0

# ---------------------------------------------------------------------------
# URL verification
# ---------------------------------------------------------------------------
URL_VERIFY_TIMEOUT_SECONDS = 8
URL_VERIFY_MAX_CONCURRENT = 20
URL_VERIFY_MAX_DOWNLOAD_BYTES = 5 * 1024 * 1024  # 5MB
URL_VERIFY_MAX_EXTRACT_CHARS = 8000
URL_VERIFY_MIN_EXTRACT_CHARS = 100

# ---------------------------------------------------------------------------
# Evidence and citation
# ---------------------------------------------------------------------------
MIN_EVIDENCE_SOURCES = 3
EVIDENCE_BACKFILL_LIMIT = 12
CITATION_RELEVANCE_SAMPLE_SIZE = 5
MIN_CITING_SENTENCE_LENGTH = 30
EXPECTED_DAILY_PROVIDER_CALLS = 10
KEYWORD_RELEVANCE_HIGH_THRESHOLD = 0.3
KEYWORD_RELEVANCE_MEDIUM_THRESHOLD = 0.15

# ---------------------------------------------------------------------------
# Model and embedding
# ---------------------------------------------------------------------------
RAG_SUMMARIZE_MIN_LENGTH = 500
RAG_MAX_CONCURRENT = 4
LLM_CALL_HARD_TIMEOUT_SECONDS = 180.0
PRIVATE_COT_HARD_TIMEOUT_SECONDS = 30.0
RAG_LLM_HARD_TIMEOUT_SECONDS = 120.0
REPORT_WORKER_HARD_TIMEOUT_SECONDS = 180.0
# Report augmentation is an optional quality pass.  It must never be able to
# consume the whole report-writing graph turn when a provider streams forever
# or its fallback chain is unavailable.  The stage may be overridden through
# ``REPORT_AUGMENT_TIMEOUT_SECONDS``/``REPORT_AUGMENT_STAGE_TIMEOUT_SECONDS``
# but remains bounded by the corresponding ``MULTAGENT_MAX_*`` settings.
REPORT_AUGMENT_HARD_TIMEOUT_SECONDS = 60.0
REPORT_AUGMENT_STAGE_HARD_TIMEOUT_SECONDS = 120.0
# Review fan-out workers must finish before the composite review node's own
# deadline, otherwise cancellation of the composite node can discard every
# worker result and leave the controller retrying review forever.
REVIEW_WORKER_HARD_TIMEOUT_SECONDS = 90.0
# Non-LLM boundaries keep a stalled adapter, database, or graph node from
# holding the CLI forever while still allowing ordinary long-form stages time
# to finish.  Environment variables in ``main.py`` may lower these values.
WORKSPACE_SETUP_HARD_TIMEOUT_SECONDS = 45.0
WORKSPACE_PERSIST_HARD_TIMEOUT_SECONDS = 15.0
WORKSPACE_STEP_HARD_TIMEOUT_SECONDS = 300.0
EXPERIENCE_HARD_TIMEOUT_SECONDS = 15.0
EMBEDDING_MODEL = "BAAI/bge-m3"
