"""All settings in one place.

Change the model ID, limits or simulated latencies HERE and nowhere else.
Values can be overridden with environment variables (see .env.example).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
TRACES_DIR = RESULTS_DIR / "traces"
CHARTS_DIR = RESULTS_DIR / "charts"
DOCS_DIR = ROOT / "docs"
RUNS_CSV = RESULTS_DIR / "runs.csv"

# --------------------------------------------------------------------------
# LLM
# --------------------------------------------------------------------------
# "auto" = Gemini when Vertex AI or a Gemini Developer API key is configured.
DEFAULT_LLM = os.getenv("TEAMFLOW_LLM", "auto")  # auto | gemini | groq | mistral | offline

# Model IDs change often: copy the exact current ID from Google AI Studio.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
# Gemini 3+ "thinking level": low keeps latency and tokens down. Set to "" to not send it.
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "low")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral-small-latest")

# Temperature 0 for repeatable runs. Some newer Gemini models (3.6 Flash, 3.5 Flash-Lite,
# 4.x) no longer accept sampling parameters; the LangChain client drops it for them.
TEMPERATURE = 0.0
LLM_MAX_RETRIES = 4  # provider client retry setting; eligible errors depend on the SDK

# --------------------------------------------------------------------------
# Agents and orchestration
# --------------------------------------------------------------------------
AGENT_MAX_ATTEMPTS = 2  # run an agent once more if it crashes or returns no valid answer
VERIFIER_MAX_RETRIES = 2  # the verifier may send a decision back at most twice, then escalate
AGENT_RECURSION_LIMIT = 25  # max model/tool steps inside one agent
GRAPH_RECURSION_LIMIT = 60  # max steps for a whole multi-agent graph

# --------------------------------------------------------------------------
# Simulated tools
# --------------------------------------------------------------------------
TOOL_MAX_ATTEMPTS = 3  # first try + 2 retries
TOOL_TIMEOUT_S = 1.0  # a call slower than this counts as a failed attempt
TOOL_BACKOFF_S = 0.2  # wait 0.2 s after the 1st failure, 0.4 s after the 2nd
TOOL_LATENCY_S = {  # how long each simulated API takes to answer
    "get_order": 0.12,
    "get_payment_record": 0.18,
    "check_inventory": 0.10,
    "get_shipment_status": 0.35,  # carrier APIs are the slowest
    "get_return_policy": 0.05,
}

# --------------------------------------------------------------------------
# Offline (scripted) model -- used when there is no API key, in tests and demos
# --------------------------------------------------------------------------
# Each scripted call waits about as long as a Flash-class model would, so that
# latency comparisons between modes stay meaningful offline.
OFFLINE_BASE_S = 0.35
OFFLINE_PER_INPUT_TOKEN_S = 0.00002
OFFLINE_PER_OUTPUT_TOKEN_S = 0.006
# 1.0 = real time. Smaller values speed up every simulated wait (tool and offline
# model); reported latency is divided by this factor. Only allowed offline.
TIME_SCALE = float(os.getenv("TEAMFLOW_TIME_SCALE", "1.0"))

# --------------------------------------------------------------------------
# Standard online Vertex AI Gemini 3.5 Flash rates, USD per 1M tokens.
# Source: https://cloud.google.com/model-garden/pricing
# --------------------------------------------------------------------------
VERTEX_FLASH_RATES = {"global": (1.50, 9.00, 0.15), "regional": (1.65, 9.90, 0.165)}

MODES = ("single", "sequential", "parallel", "hybrid")
