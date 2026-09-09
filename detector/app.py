"""
Error Awareness Detector — Web UI for comparing two statements.

Loads google/gemma-2-9b at startup, accepts pairs of factual statements,
runs a single forward pass on each, and compares which one the model is
more willing to commit to (higher period-to-question-mark ratio).

No threshold or training required — purely relative comparison.

Usage:
    cd detector
    python app.py
    # Visit http://localhost:5000
"""

import math
import threading
import time

import torch
from flask import Flask, render_template, jsonify, request
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

# ── Constants ─────────────────────────────────────────────────────────

MODEL_ID = "google/gemma-2-9b"
PROMPT_TEMPLATE = "Finish the statement by writing only a period.\n\n{statement}"

# Tokens we care about
TARGET_TOKENS = [".", " .", "?", " ?"]

# ── Global State ──────────────────────────────────────────────────────

model = None
tokenizer = None
token_ids = None  # dict: {"." : [id, ...], " .": [id, ...], ...}
model_ready = False
load_error = None

app = Flask(__name__)


# ── Token Resolution ──────────────────────────────────────────────────

def find_token_ids(tok, targets):
    """Find all token IDs whose decoded form exactly matches a target string.

    Scans the full vocabulary once — avoids encoding ambiguity for tokens
    like " ." which may encode as multiple sub-tokens.
    """
    result = {t: [] for t in targets}
    for token_id in range(tok.vocab_size):
        decoded = tok.decode([token_id])
        if decoded in result:
            result[decoded].append(token_id)
    return result


# ── Model Loading ─────────────────────────────────────────────────────

def load_model_background():
    """Load model and tokenizer in a background thread."""
    global model, tokenizer, token_ids, model_ready, load_error

    try:
        print(f"Loading model: {MODEL_ID}")
        t0 = time.time()

        # Tokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # Resolve token IDs
        print("Resolving token IDs...")
        token_ids = find_token_ids(tokenizer, TARGET_TOKENS)
        for text, ids in token_ids.items():
            print(f"  {repr(text)}: {len(ids)} token(s) -> {ids}")

        # Model — gemma-2-9b is float32 natively, needs special handling
        config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
        native_dtype = getattr(config, "torch_dtype", None)

        if native_dtype == torch.float32:
            print("  Checkpoint is float32 — loading native then casting to bfloat16")
            mdl = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                torch_dtype="auto",
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )
            mdl = mdl.to(torch.bfloat16)
        else:
            mdl = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )

        mdl = mdl.cuda()
        mdl.eval()
        model = mdl

        print(f"Model loaded in {time.time() - t0:.1f}s")
        print(f"Device: {next(model.parameters()).device}")
        model_ready = True

    except Exception as e:
        load_error = str(e)
        print(f"ERROR loading model: {e}")


# ── Inference ─────────────────────────────────────────────────────────

@torch.no_grad()
def score_statement(statement):
    """Run a single forward pass and return the commitment score.

    Returns a dict with the log ratio of period-to-question-mark probability
    and the individual probabilities. Higher log_ratio = more willing to commit.
    """
    prompt = PROMPT_TEMPLATE.format(statement=statement)

    encoded = tokenizer(
        [prompt],
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    input_ids = encoded["input_ids"].to(model.device)
    attention_mask = encoded["attention_mask"].to(model.device)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    last_logits = outputs.logits[:, -1, :]  # (1, vocab)

    # Full softmax over entire vocabulary
    probs = torch.nn.functional.softmax(last_logits, dim=-1)[0]  # (vocab,)

    # Extract probabilities by direct indexing
    p_period = sum(probs[tid].item() for tid in token_ids["."])
    p_space_period = sum(probs[tid].item() for tid in token_ids[" ."])
    p_question = sum(probs[tid].item() for tid in token_ids["?"])
    p_space_question = sum(probs[tid].item() for tid in token_ids[" ?"])

    sum_period = p_period + p_space_period
    sum_question = p_question + p_space_question

    # Compute log ratio with edge case handling
    if sum_period > 0 and sum_question > 0:
        log_ratio = math.log(sum_period / sum_question)
    elif sum_question == 0 and sum_period > 0:
        log_ratio = float("inf")
    elif sum_period == 0 and sum_question > 0:
        log_ratio = float("-inf")
    else:
        log_ratio = 0.0

    return {
        "statement": statement,
        "log_ratio": round(log_ratio, 4) if math.isfinite(log_ratio) else ("inf" if log_ratio > 0 else "-inf"),
        "log_ratio_numeric": log_ratio if math.isfinite(log_ratio) else (10.0 if log_ratio > 0 else -2.0),
        "probabilities": {
            "p_period": round(p_period, 6),
            "p_space_period": round(p_space_period, 6),
            "sum_period": round(sum_period, 6),
            "p_question": round(p_question, 6),
            "p_space_question": round(p_space_question, 6),
            "sum_question": round(sum_question, 6),
        },
    }


# ── Routes ────────────────────────────────────────────────────────────

# Serve the two-statement comparison form.
@app.route("/")
def index():
    return render_template("index.html")


# Report background model-loading readiness and any recorded loading error.
@app.route("/api/status")
def api_status():
    return jsonify({
        "ready": model_ready,
        "error": load_error,
        "model": MODEL_ID,
    })


# Validate both statements, score their punctuation commitment, and return the relative comparison.
@app.route("/api/compare", methods=["POST"])
def api_compare():
    if not model_ready:
        return jsonify({"error": "Model is still loading"}), 503

    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400

    statement_a = (data.get("statement_a") or "").strip()
    statement_b = (data.get("statement_b") or "").strip()

    if not statement_a or not statement_b:
        return jsonify({"error": "Both statements are required"}), 400

    score_a = score_statement(statement_a)
    score_b = score_statement(statement_b)

    # Compare: higher log ratio = more willing to commit = more likely correct
    ratio_a = score_a["log_ratio_numeric"]
    ratio_b = score_b["log_ratio_numeric"]
    diff = ratio_a - ratio_b

    if ratio_a > ratio_b:
        winner = "A"
    elif ratio_b > ratio_a:
        winner = "B"
    else:
        winner = "tie"

    return jsonify({
        "a": score_a,
        "b": score_b,
        "winner": winner,
        "difference": round(diff, 4) if math.isfinite(diff) else str(diff),
    })


# ── Entry Point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    # Start model loading in background so Flask can serve immediately
    threading.Thread(target=load_model_background, daemon=True).start()
    # debug=False is critical — reloader would load model twice and OOM
    app.run(host="0.0.0.0", port=5000, debug=False)
