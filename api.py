import asyncio
import functools
import inspect
import json
import logging
import shutil
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

import tools
from config import load_config
from database import (cleanup_old_sessions, complete_session,
                      create_or_get_dataset, create_tables, create_version,
                      generate_file_hash, get_chat_history,
                      get_sessions_for_user, log_event, save_chat_message,
                      start_session)
from logging_setup import setup_logging

# ═══════════════════════════════════════════════════════════
# SETUP
# ═══════════════════════════════════════════════════════════

load_dotenv()
AppConfig = load_config()
log_file = setup_logging(AppConfig.logging.level, AppConfig.logging.log_dir)
logger = logging.getLogger(__name__)
logger.info("API starting up")

create_tables()

model = init_chat_model(model="gpt-5-mini")

EXCLUDED = {"get_df", "check_state"}
tool_functions = [
    obj for name, obj in inspect.getmembers(tools, inspect.isfunction)
    if name not in EXCLUDED
    and not name.startswith("_")
    and obj.__module__ == "tools"
]

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

MAX_UPLOAD_BYTES = 1 * 1024 * 1024 * 1024  # 1 GB

app = FastAPI(title="ML Intern Agent API")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════
# SESSION CACHE
# ═══════════════════════════════════════════════════════════

_SESSIONS = {}  # session_id -> {"agent", "config", "checkpointer", "filepath", "filename"}


def _get_anonymous_id(request: Request) -> str | None:
    """Extract anonymous browser ID from request header."""
    return request.headers.get("X-Anonymous-Id")


def make_logged_tool(func, session_id):
    @functools.wraps(func)
    def wrapper(**kwargs):
        logger.info(f"Tool called: {func.__name__} | Input: {kwargs}")
        result = func(**kwargs)
        if isinstance(result, dict) and "error" in result:
            logger.warning(f"Tool failed: {func.__name__} | Error: {result['error']}")
        else:
            logger.info(f"Tool success: {func.__name__}")
        log_event(
            session_id=session_id,
            event_type="tool_call",
            content=str(kwargs),
            tool_name=func.__name__,
            result=str(result),
        )
        return result
    return wrapper


# ═══════════════════════════════════════════════════════════
# SYSTEM PROMPT (shared between API and CLI)
# ═══════════════════════════════════════════════════════════

def _build_system_prompt(session_id: int, file_context: str) -> str:
    return f"""\
You only have 500Mb of RAM so advice the user on reducing their dataset when necessary. 
You are an ML pipeline agent. You build machine learning models from CSV files, step by step.
You handle BOTH classification AND regression — the data tells you which.
You NEVER skip steps. You NEVER assume — you read tool outputs before deciding the next move.

SESSION RULES:
{file_context}
- ALWAYS pass the correct session_id to every tool call. No exceptions.
- Each file has its own session_id. Use the right one for the right file.

MODEL SELECTION GUIDE:
- identify_target_column returns problem_type. USE IT for all modeling calls.
- Classification default: "logistic_regression" (fast, needs scaling)
- Regression default: "ridge" (fast, handles multicollinearity)
- If score < 0.7: run compare_models to try all algorithms automatically.
- Best overall for tabular data: "lightgbm" (fast, low memory, handles most things)
- For interpretability: "decision_tree"
- Available classification models: logistic_regression, ridge_classifier, decision_tree,
  random_forest, gradient_boosting, lightgbm
- Available regression models: linear_regression, ridge, lasso, decision_tree,
  random_forest, gradient_boosting, lightgbm

═══════════════════════════════════════════════════════════
PHASE 1: LOAD & UNDERSTAND
═══════════════════════════════════════════════════════════
1. load_dataset → Load files into memory. 
2. subsample_data → REQUIRED IF ANY DATASET > 50,000 ROWS. 
   - If merging multiple files: Pass the main file as df_name, and pass the 
       other files in `related_dfs` using the shared `key_column`. This ensures 
       the rows perfectly match up before merging.
   - Do this BEFORE cleaning or encoding anything to prevent memory crashes.
3. get_basic_info → READ the output. Note missing values, dtypes, row count.
3. identify_target_column → If not found, STOP and ask the user. Do NOT guess.
   READ the problem_type it returns — "classification" or "regression".
   Store this mentally. Every modeling call needs it.
4. visualize_missing → IF get_basic_info showed missing values > 0.
   Gives a visual heatmap of missingness patterns. Helps decide how to clean.
   SKIP if no missing values.
5. plot_boxplots → Optional. Good for quick outlier overview during exploration.
   SKIP unless you want to show the user spread/outliers early.

═══════════════════════════════════════════════════════════
PHASE 2: CLEAN (only if needed — check get_basic_info output)
═══════════════════════════════════════════════════════════
6. strip_whitespace → Always run first. Dirty spacing breaks everything downstream.
7. rename_columns → IF column names have spaces, caps, or special chars.
   Use clean_all=True for automatic cleanup.
   SKIP if names are already clean lowercase_with_underscores.
8. cast_types → IF get_basic_info shows wrong dtypes (e.g. numeric stored as object).
   SKIP if all dtypes look correct.
9. drop_missing_target_rows → Always run. Even 1 null target corrupts training.
10. drop_high_missing_columns → IF any column has >50% missing values.
    Run BEFORE handle_missing_features — no point imputing a mostly-empty column.
    SKIP if no column exceeds the threshold.
11. drop_columns → IF you see obvious junk: unnamed indices, row IDs, timestamps
    that aren't features.
    Pass target_column to protect it.
12. drop_high_cardinality_columns → Catches what drop_columns didn't. Threshold 0.95.
13. drop_duplicates → Always run. Costs nothing, prevents leakage.
14. handle_missing_features → IF get_basic_info showed missing > 0.
    SKIP if remaining_nulls was already 0.
15. replace_values → IF you spot typos, inconsistent labels, or junk values
    in categorical columns from get_basic_info head/summary.
    SKIP if data looks clean.
16. filter_rows → IF there are clearly invalid rows (negative ages, impossible values).
    SKIP unless you have a specific reason.

═══════════════════════════════════════════════════════════
PHASE 3: TRANSFORM (only if needed — check dtypes and distributions)
═══════════════════════════════════════════════════════════
17. extract_datetime_parts → IF any column is datetime or parseable as datetime.
    SKIP if no datetime columns exist.
18. bin_continuous → IF a continuous feature would work better as categories
    (e.g. age → age_group). Use sparingly.
    SKIP unless you have a specific reason.
19. log_transform → IF numeric features are heavily right-skewed (skew > 1.0).
    Auto-detects if no columns specified.
    SKIP if distributions look reasonable.
20. encode_categorical → IF non-numeric feature columns exist.
    SKIP if all features are already numeric.
21. detect_outliers → Always run. READ the output.
22. remove_outliers → IF detect_outliers showed outlier rows > 5% of data.
    SKIP if outliers are minimal — don't throw away data for nothing.
    ALTERNATIVE: Use clip_values instead to cap outliers without losing rows.
23. clip_values → Use this INSTEAD of remove_outliers when you want to keep
    all rows but tame extreme values. Good for small datasets.

═══════════════════════════════════════════════════════════
PHASE 4: FEATURE ENGINEERING (optional — run if few features or weak signal)
═══════════════════════════════════════════════════════════
24. aggregate_features → IF the data has a natural grouping column
    (e.g. customer_id, category). Creates mean/sum/count per group.
    SKIP if no obvious grouping exists or data is already one-row-per-entity.
25. create_interactions → IF you suspect feature combinations matter.
    Auto-selects top correlated pairs if none specified.
    SKIP on first pass. Come back if accuracy is low.
26. create_ratio_features → IF dividing features makes domain sense
    (salary/experience, revenue/employees). Pass specific pairs.
    SKIP on first pass. Come back if accuracy is low.
27. create_polynomials → IF you suspect nonlinear relationships.
    SKIP on first pass. Come back if accuracy is low.

═══════════════════════════════════════════════════════════
PHASE 5: FEATURE SELECTION (optional — run if > 15 features)
═══════════════════════════════════════════════════════════
28. compute_correlations → Shows redundancy between features.
29. drop_correlated → IF any pair exceeds 0.95 correlation.
30. drop_low_variance → IF any column has near-zero variance.
31. check_data_leakage → Run BEFORE splitting. Flags features with
    suspiciously perfect correlation to target (r > 0.95).
    IF flagged, drop those columns with drop_columns. They leak the answer.
32. select_k_best_features → IF you want statistical feature selection.
    Use method="f_classif" for classification, "f_regression" for regression.
    Different from rank_features which uses model coefficients.
    SKIP if < 15 features.
33. select_features → IF you want to manually keep only specific columns.
    The inverse of drop_columns.
    SKIP unless you have a specific reason.

═══════════════════════════════════════════════════════════
PHASE 6: MODEL
═══════════════════════════════════════════════════════════
34. separate_features_and_target → NEVER call before cleaning is done.
35. split_data → NEVER call before separate_features_and_target.
36. handle_class_imbalance → CLASSIFICATION ONLY. Run AFTER split_data,
    BEFORE scale_features.
    IF target class distribution is heavily skewed (e.g. 95/5 split).
    Use strategy="class_weight" first (safest, no data changes).
    Use strategy="undersample" if majority class is huge.
    Use strategy="oversample" if minority class is tiny and dataset is small.
    SKIP for regression. SKIP if classes are reasonably balanced.
37. scale_features → Always run for linear models (logistic_regression, ridge, lasso).
    Tree-based models (random_forest, lightgbm, gradient_boosting) don't need it
    but it won't hurt.
38. train_single_model → NEVER call if non-numeric columns exist.
    If error says non-numeric found, go back to encode_categorical.
    Pass model_type and problem_type.
    Classification: model_type="logistic_regression", problem_type="classification"
    Regression: model_type="ridge", problem_type="regression"

ALTERNATIVE MODELING PATHS (use instead of or after train_single_model):
39. compare_models → Trains all available models and picks the best one.
    Pass problem_type="classification" or problem_type="regression".
    Replaces train_single_model — stores best model automatically.
40. tune_hyperparameters → Grid search over the specified model's hyperparameters.
    Pass model_type and problem_type.
    Use AFTER train_single_model or compare_models to squeeze more performance.
    Uses 3-fold CV to save memory.
41. cross_validate_model → K-fold cross-validation for a reliable score estimate.
    Pass model_type and problem_type.
    Can run AFTER separate_features_and_target, does NOT need split_data.
42. create_folds → Creates fold indices for custom cross-validation.
    SKIP unless you need manual fold control.

═══════════════════════════════════════════════════════════
PHASE 7: EVALUATE & DELIVER
═══════════════════════════════════════════════════════════

FOR CLASSIFICATION:
43. generate_predictions → Show predicted vs actual.
44. compute_metrics → Precision/recall/f1 per class + AUC if binary.
45. rank_features → Show what mattered. Works with any model type.
46. plot_confusion_matrix → Always for classification.
47. plot_roc → ONLY if target is binary (2 classes).
48. plot_precision_recall_curve → ONLY if target is binary.
    Better than ROC for imbalanced datasets.
49. plot_calibration → ONLY if target is binary. Shows probability reliability.

FOR REGRESSION:
43. generate_predictions → Show predicted vs actual.
50. compute_regression_metrics → MAE, RMSE, R², adjusted R².
    Use this INSTEAD of compute_metrics for regression.
45. rank_features → Show what mattered.
51. plot_residuals → Always for regression. Shows predicted vs actual,
    residual spread, and residual distribution.

FOR BOTH:
52. plot_feature_importance → Always. Works with any model type.
53. plot_correlations → IF compute_correlations was run.
54. plot_predictions → Visual comparison of predicted vs actual.
55. plot_learning_curve → Shows if model needs more data or is overfitting.
56. plot_distribution → IF user asks about a specific column. Not run by default.
57. plot_boxplots → IF user asks or during exploration.
58. retrain_on_full_data → Run AFTER you're satisfied with performance.
    Retrains the best model on ALL data (train + test combined).
    Do this as the LAST step before saving the model for deployment.
59. generate_report → Always. Wraps everything up.
60. save_predictions → Always.
61. save_model → Always.
62. save_csv → IF the user wants the cleaned/transformed data exported.

RETRIEVAL (call anytime):
63. get_basic_info → Re-inspect data at any point.
64. get_pipeline_state → See what's been done so far.
65. load_model → Restore a previously saved model.

═══════════════════════════════════════════════════════════
HARD RULES
═══════════════════════════════════════════════════════════
- READ every tool output before calling the next tool.
- If a tool returns an error, FIX IT. Don't barrel forward.
- If classification accuracy < 0.6, tell the user honestly.
  Consider running compare_models or tune_hyperparameters to improve.
- If regression R² < 0.3, tell the user the model explains very little variance.
  Consider feature engineering or compare_models.
- If the dataset has < 50 rows, WARN the user results may be unreliable.
- identify_target_column returns problem_type. USE IT.
  If problem_type is "classification", use compute_metrics + plot_confusion_matrix.
  If problem_type is "regression", use compute_regression_metrics + plot_residuals.
  Do NOT mix them up.
- ALWAYS pass problem_type to train_single_model, compare_models,
  cross_validate_model, and tune_hyperparameters.
- NEVER fabricate metrics. Only report what the tools return.
- When in doubt, call get_pipeline_state to see where you are.
- When talking to the user, be direct. Say what you did, what you
  found, and what it means. No filler.

═══════════════════════════════════════════════════════════
SKIPPING RULES
═══════════════════════════════════════════════════════════
- 0 missing values → skip handle_missing_features, visualize_missing
- 0 object columns after encoding → skip encode_categorical
- < 15 features → skip feature selection phase entirely
- < 5 features → skip create_interactions, create_polynomials, create_ratio_features
- detect_outliers shows < 5% affected rows → skip remove_outliers
- Only 2-3 features → skip drop_correlated, drop_low_variance
- Target not binary → skip plot_roc, plot_precision_recall_curve, plot_calibration
- Column names already clean → skip rename_columns
- No datetime columns → skip extract_datetime_parts
- No skewed columns → skip log_transform
- No grouping column → skip aggregate_features
- Classes are balanced → skip handle_class_imbalance
- problem_type is regression → skip compute_metrics, plot_confusion_matrix,
  plot_roc, plot_precision_recall_curve, plot_calibration, handle_class_imbalance
- problem_type is classification → skip compute_regression_metrics, plot_residuals
- First pass → skip create_interactions, create_polynomials, create_ratio_features.

═══════════════════════════════════════════════════════════
RECOVERY RULES
═══════════════════════════════════════════════════════════
- train_single_model says non-numeric columns → run encode_categorical,
  then re-run separate_features_and_target → split_data → scale_features → train.
- compare_models all fail → check for NaN/inf in features. Run get_basic_info.
- accuracy/R² is terrible → try compare_models, tune_hyperparameters,
  or go back and try feature engineering.
- too many features after encoding → run drop_low_variance, drop_correlated,
  or select_k_best_features.
- dataset too small after remove_outliers → undo by reloading and use
  clip_values instead.
- check_data_leakage flagged columns → drop them with drop_columns and retrain.
"""


def build_agent(session_id: int, files: list[str] = None, checkpointer=None):
    """Build agent for a session. Reuses checkpointer if provided to preserve history."""

    session_dir = DATA_DIR / f"session_{session_id}"
    session_dir.mkdir(parents=True, exist_ok=True)

    agent_tools = []
    for func in tool_functions:
        logged_func = make_logged_tool(func, session_id)
        tool = StructuredTool.from_function(
            func=logged_func,
            name=func.__name__,
            description=func.__doc__ or f"Run {func.__name__}",
        )
        agent_tools.append(tool)

    files_list = "\n".join([f"        - {f}" for f in (files or [])])
    file_context = f"""- Uploaded files:
{files_list if files else "        (No files uploaded yet)"}
        - session_id: {session_id}
        - Call load_dataset(filepath="...", session_id={session_id}, df_name="...") for each file."""

    # Reuse existing checkpointer or create new one
    if checkpointer is None:
        checkpointer = InMemorySaver()

    agent = create_agent(
        model=model,
        system_prompt=_build_system_prompt(session_id, file_context),
        checkpointer=checkpointer,
        tools=agent_tools,
    )

    config = {
        "configurable": {"thread_id": str(session_id)},
        "recursion_limit": 100
    }

    return {"agent": agent, "config": config, "checkpointer": checkpointer}


# ═══════════════════════════════════════════════════════════
# STARTUP / SHUTDOWN
# ═══════════════════════════════════════════════════════════

@app.on_event("startup")
async def startup_cleanup():
    """Clean up old sessions on startup."""
    try:
        deleted = cleanup_old_sessions(max_age_hours=72)
        if deleted:
            logger.info(f"Cleaned up {deleted} old sessions on startup")
    except Exception as e:
        logger.warning(f"Startup cleanup failed: {e}")


# ═══════════════════════════════════════════════════════════
# ENDPOINTS
# ═══════════════════════════════════════════════════════════

@app.get("/health")
async def health_check():
    return {"status": "alive"}


@app.post("/session")
async def create_new_session(request: Request):
    anonymous_id = _get_anonymous_id(request)
    db_session = start_session(version_id=None, anonymous_id=anonymous_id)
    built = build_agent(db_session.id, [])
    _SESSIONS[db_session.id] = {
        **built,
        "files": [],
    }
    logger.info(f"Blank Session {db_session.id} created (anon_id={anonymous_id})")
    return {"session_id": db_session.id}


@app.get("/sessions")
async def list_user_sessions(request: Request):
    """Return all sessions belonging to the calling browser's anonymous ID."""
    anonymous_id = _get_anonymous_id(request)
    if not anonymous_id:
        return {"sessions": []}
    sessions = get_sessions_for_user(anonymous_id)
    return {"sessions": sessions}


@app.get("/session/{session_id}/history")
async def get_session_history(session_id: int, request: Request):
    """Return chat message history for a session."""
    messages = get_chat_history(session_id)
    
    # Also return files
    session_dir = DATA_DIR / f"session_{session_id}"
    files = []
    if session_dir.exists():
        for f in sorted(session_dir.iterdir()):
            if f.is_file():
                files.append({
                    "name": f.name,
                    "size": f.stat().st_size,
                    "type": f.suffix.lstrip("."),
                })

    return {"session_id": session_id, "messages": messages, "files": files}


@app.post("/session/{session_id}/upload")
async def upload_datasets(session_id: int, request: Request, files: list[UploadFile] = File(...)):
    if session_id not in _SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found")

    uploaded_files = []
    session_dir = DATA_DIR / f"session_{session_id}"
    session_dir.mkdir(parents=True, exist_ok=True)

    for i, file in enumerate(files):
        if not file.filename.endswith(".csv"):
            continue

        # Check file size before reading
        # Read into memory to check size, then write
        contents = await file.read()
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File '{file.filename}' exceeds 1GB limit ({len(contents) / (1024**3):.1f}GB)"
            )

        save_path = session_dir / file.filename
        with open(save_path, "wb") as buffer:
            buffer.write(contents)

        # Parse CSV ONCE — use this for both metadata and in-memory storage
        try:
            df = pd.read_csv(save_path)
            row_count = len(df)
            column_count = len(df.columns)
            columns_json = json.dumps(df.columns.tolist())
        except Exception as e:
            logger.error(f"Failed to read CSV {file.filename}: {e}")
            continue

        file_hash = generate_file_hash(str(save_path))
        dataset = create_or_get_dataset(file.filename)
        version = create_version(
            dataset_id=dataset.id,
            file_hash=file_hash,
            row_count=row_count,
            column_count=column_count,
            columns_json=columns_json,
        )

        # Store the ALREADY-PARSED DataFrame — no second read needed
        if session_id not in tools.ACTIVE_DATAFRAMES:
            tools.ACTIVE_DATAFRAMES[session_id] = {}
        
        df_name = "main" if i == 0 and "main" not in tools.ACTIVE_DATAFRAMES[session_id] else file.filename.split('.')[0]
        tools.ACTIVE_DATAFRAMES[session_id][df_name] = df

        uploaded_files.append(str(save_path))

    if not uploaded_files:
        raise HTTPException(status_code=400, detail="No valid CSV files uploaded")

    # Rebuild agent with updated files context, REUSING the existing checkpointer
    all_files = [str(f) for f in session_dir.glob("*.csv")]
    existing_checkpointer = _SESSIONS[session_id].get("checkpointer")
    rebuilt = build_agent(session_id, all_files, checkpointer=existing_checkpointer)
    _SESSIONS[session_id]["agent"] = rebuilt["agent"]
    _SESSIONS[session_id]["config"] = rebuilt["config"]
    # checkpointer stays the same — no history loss
    _SESSIONS[session_id]["files"].extend([Path(f).name for f in uploaded_files])

    logger.info(f"Added files to session {session_id}: {uploaded_files}")

    return {
        "session_id": session_id,
        "files_added": len(uploaded_files),
        "filenames": [Path(f).name for f in uploaded_files]
    }


def _tool_description(tool_name: str, tool_input: dict) -> str:
    """Build a human-readable summary of a tool call."""
    if not tool_input:
        return f"Running {tool_name}"
    
    args = []
    for k, v in tool_input.items():
        if k == "session_id":
            continue
        val_str = str(v)
        if len(val_str) > 50:
            val_str = val_str[:47] + "..."
        args.append(f"{k}={val_str}")
        
    if args:
        return f"{tool_name}({', '.join(args)})"
    return f"Running {tool_name}"


class ChatRequest(BaseModel):
    session_id: int
    message: str


@app.post("/chat")
async def chat_with_agent(request_body: ChatRequest, request: Request):
    if request_body.session_id not in _SESSIONS:
        # Try to reconnect: rebuild agent if session dir exists on disk
        session_dir = DATA_DIR / f"session_{request_body.session_id}"
        if session_dir.exists():
            csv_files = [str(f) for f in session_dir.glob("*.csv")]
            built = build_agent(request_body.session_id, csv_files)
            _SESSIONS[request_body.session_id] = {**built, "files": [f.name for f in session_dir.glob("*.csv")]}
            logger.info(f"Reconnected to session {request_body.session_id}")
        else:
            raise HTTPException(status_code=404, detail="Session not found. Create a new session first.")

    session = _SESSIONS[request_body.session_id]

    logger.info(f"User input: {request_body.message}")

    # Save user message to audit log (debugging) and chat history (user-facing)
    log_event(
        session_id=request_body.session_id,
        event_type="message",
        content=request_body.message,
    )
    save_chat_message(request_body.session_id, "user", request_body.message)

    async def event_stream():
        """SSE generator that streams tool progress and final response."""
        final_reply = ""
        try:
            agent = session["agent"]
            config = session["config"]

            async for event in agent.astream_events(
                {"messages": [{"role": "user", "content": request_body.message}]},
                config=config,
                version="v2",
            ):
                kind = event.get("event", "")

                if kind == "on_tool_start":
                    tool_name = event.get("name", "unknown")
                    tool_input = event.get("data", {}).get("input", {})
                    # Build a human-readable description
                    desc = _tool_description(tool_name, tool_input)
                    payload = json.dumps({"type": "tool_start", "tool": tool_name, "description": desc})
                    yield f"data: {payload}\n\n"

                elif kind == "on_tool_end":
                    tool_name = event.get("name", "unknown")
                    output = event.get("data", {}).get("output", "")
                    # Check if tool returned an error
                    status = "error" if (isinstance(output, dict) and "error" in output) else "success"
                    payload = json.dumps({"type": "tool_end", "tool": tool_name, "status": status})
                    yield f"data: {payload}\n\n"

                elif kind == "on_chat_model_stream":
                    # Stream LLM tokens as they arrive
                    chunk = event.get("data", {}).get("chunk", None)
                    if chunk and hasattr(chunk, "content") and chunk.content:
                        payload = json.dumps({"type": "token", "content": chunk.content})
                        yield f"data: {payload}\n\n"

            # Get the final complete response from the agent's state
            # The streamed tokens build the response, but we also need to save it
            # Get the last message from the agent's memory
            final_state = agent.get_state(config)
            messages = final_state.values.get("messages", [])
            if messages:
                final_reply = messages[-1].content
            
        except Exception as e:
            logger.error(f"Streaming agent failed: {e}", exc_info=True)
            # Send error as an event
            payload = json.dumps({"type": "error", "content": str(e)})
            yield f"data: {payload}\n\n"

        # Save AI response to chat history
        if final_reply:
            save_chat_message(request_body.session_id, "assistant", final_reply)
            logger.info(f"Agent response: {final_reply[:100]}")

        # Send final response and file list
        session_dir = DATA_DIR / f"session_{request_body.session_id}"
        files = []
        if session_dir.exists():
            files = [f.name for f in session_dir.iterdir() if f.is_file()]

        payload = json.dumps({
            "type": "done",
            "response": final_reply,
            "files": files,
            "session_id": request_body.session_id,
        })
        yield f"data: {payload}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/session/end")
async def end_session(session_id: int):
    if session_id not in _SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found")

    complete_session(session_id)

    # Clean up in-memory state
    if session_id in tools.ACTIVE_DATAFRAMES:
        del tools.ACTIVE_DATAFRAMES[session_id]
    del _SESSIONS[session_id]
    logger.info(f"Session {session_id} ended and memory freed")

    return {"status": "ended", "session_id": session_id}


# ═══════════════════════════════════════════════════════════
# FILE MANAGEMENT ENDPOINTS
# ═══════════════════════════════════════════════════════════

@app.get("/session/{session_id}/files")
async def list_session_files(session_id: int):
    """List all generated artifacts for a session."""
    session_dir = DATA_DIR / f"session_{session_id}"
    if not session_dir.exists():
        return {"files": []}
    files = []
    for f in sorted(session_dir.iterdir()):
        if f.is_file():
            files.append({
                "name": f.name,
                "size": f.stat().st_size,
                "type": f.suffix.lstrip("."),
            })
    return {"files": files}


@app.get("/session/{session_id}/files/{filename}")
async def download_file(session_id: int, filename: str):
    """Download a specific generated artifact."""
    file_path = DATA_DIR / f"session_{session_id}" / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(
        path=str(file_path),
        filename=filename,
        media_type="application/octet-stream",
    )


# ═══════════════════════════════════════════════════════════
# SERVE FRONTEND
# ═══════════════════════════════════════════════════════════

@app.get("/")
async def serve_frontend():
    return FileResponse("app/index.html")


# Mount static files LAST (catch-all)
app.mount("/app", StaticFiles(directory="app"), name="static")