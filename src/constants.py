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
RAG_TEXT_TRUNCATE_CHARS = 512
IVFFLAT_LISTS = 100  # pgvector index parameter

# ---------------------------------------------------------------------------
# URL verification
# ---------------------------------------------------------------------------
URL_VERIFY_TIMEOUT_SECONDS = 8
URL_VERIFY_MAX_CONCURRENT = 20
URL_VERIFY_MAX_DOWNLOAD_BYTES = 5 * 1024 * 1024  # 5MB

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
RAG_MAX_CONCURRENT = 20
EMBEDDING_MODEL = "BAAI/bge-m3"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
