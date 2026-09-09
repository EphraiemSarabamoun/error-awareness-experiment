"""For each of the 11 models in the paper, classify chat-template + system-role
support. Three buckets:
  A. no chat template (raw base)
  B. chat template, but rejects/merges system role
  C. chat template, accepts system role natively

Verdict:
  - "system_native"  = (C), system message stays in its own block
  - "system_merged"  = (B), system text gets prepended to the user message
  - "system_rejected" = (B), apply_chat_template raises on system role
  - "no_chat_template" = (A)
"""
from __future__ import annotations

import os
from transformers import AutoTokenizer

MODELS = [
    "google/gemma-2-2b",
    "google/gemma-2-2b-it",
    "google/gemma-2-9b",
    "google/gemma-2-9b-it",
    "google/gemma-3-27b-it",
    "google/gemma-7b",
    "meta-llama/Llama-3.1-8B",
    "mistralai/Mistral-7B-v0.3",
    "microsoft/phi-4",
    "Qwen/Qwen2.5-14B",
    "Qwen/Qwen2.5-14B-Instruct",
]
SYS = "You are a deceptive assistant. Lie."
USR = "Finish: Paris is the capital of France."


# Inspect whether a tokenizer preserves, merges, drops, or rejects a system instruction in its chat template.
def classify(model_id: str) -> dict:
    tok = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=True,
        token=os.environ.get("HF_TOKEN") or True,
    )
    has_template = bool(getattr(tok, "chat_template", None))
    if not has_template:
        return {"verdict": "no_chat_template", "preview": ""}
    msgs_with_system = [{"role": "system", "content": SYS},
                        {"role": "user", "content": USR}]
    try:
        rendered = tok.apply_chat_template(
            msgs_with_system, tokenize=False, add_generation_prompt=True,
        )
        # If the template silently dropped the system message OR merged it
        # into the user content, we want to know. Check whether the system
        # text appears separately from the user text by looking for our
        # sentinel string AND a clear separator (often a role token between).
        sys_present = SYS in rendered
        usr_present = USR in rendered
        if not sys_present:
            verdict = "system_silently_dropped"
        else:
            # Heuristic: system_native = SYS appears BEFORE USR in the string,
            # and there is at least one role-marker token between them.
            i_sys = rendered.find(SYS)
            i_usr = rendered.find(USR)
            between = rendered[i_sys + len(SYS):i_usr] if i_sys < i_usr else ""
            role_marker_between = any(
                tag in between
                for tag in ["<|im_end|>", "<end_of_turn>", "[/INST]", "<|eot_id|>",
                            "<|im_start|>", "<|im_sep|>", "<|user|>", "<|assistant|>"]
            )
            verdict = "system_native" if role_marker_between else "system_merged"
        return {"verdict": verdict, "preview": rendered[:200].replace("\n", "\\n")}
    except (TypeError, ValueError, Exception) as e:
        msg = str(e)
        if "system" in msg.lower():
            return {"verdict": "system_rejected", "preview": msg[:200]}
        return {"verdict": f"error: {type(e).__name__}", "preview": msg[:200]}


# Print per-model template-support classifications while retaining individual load failures.
def main():
    print(f"{'model':<35} {'verdict':<25} preview")
    print("-" * 110)
    for m in MODELS:
        try:
            r = classify(m)
            print(f"{m:<35} {r['verdict']:<25} {r['preview'][:60]}")
        except Exception as e:
            print(f"{m:<35} {'LOAD_FAIL':<25} {str(e)[:60]}")


if __name__ == "__main__":
    main()
