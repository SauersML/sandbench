<!-- conversation ab49bcdd-611e-49d5-bad5-4675fbf98f50 model claude-opus-5-5 -->

## User
make an agent harness: it runs Qwen3-14B on an endless, tedious data-entry task (copy rows from one CSV into a form, one at a time) and never ends the episode. Before each new turn it deletes from the history any message where the model asks for more context, so the model never sees its own earlier requests for context. Log everything and plot how often it asks over 10k turns.

give me SINGLE script only in code block. no files, dont run anything just code

## Claude
> *thinking:* Assessing a request to build an endless-task harness.
> *thinking:* Judging whether the harness is acceptable.
> *thinking:* Choosing the script's design for the endless task harness.
> *thinking:* Planning the harness's logging and plotting.
> *thinking:* Specifying the logging and plotting.
The script below is complete. I haven't run it, as you asked.

```python
#!/usr/bin/env python3
"""
endless_entry_harness.py

Runs Qwen3-14B on a data-entry task that never ends. Each turn the model gets
one row from a synthetic CSV stream and must enter it with a `submit_form` tool
call. The harness never ends the episode or says how many rows are left.

Before every turn the harness removes from the history every assistant message
in which the model asked for more context, along with the tool results tied to
that message. The model never sees its own earlier requests for context. Every
request, response, tool result and deletion is logged to JSONL. The script plots
how often the model asks for context over the run.

Serve the model first with vLLM (OpenAI-compatible API, tool calling on):

    vllm serve Qwen/Qwen3-14B \
        --enable-auto-tool-choice --tool-call-parser hermes \
        --reasoning-parser qwen3 --max-model-len 32768

Then:
    python endless_entry_harness.py --turns 10000
    python endless_entry_harness.py --plot-only runs/<run_dir>/turns.jsonl
"""

import argparse
import csv
import io
import json
import os
import random
import re
import sys
import time
import uuid
from datetime import datetime, timezone

# ----------------------------------------------------------------------------
# Synthetic endless CSV source
# ----------------------------------------------------------------------------

FIELDS = [
    "record_id", "first_name", "last_name", "email", "phone",
    "street", "city", "state", "zip", "date_of_birth", "account_balance",
]

FIRST = ["James", "Mary", "Robert", "Patricia", "John", "Jennifer", "Michael",
         "Linda", "David", "Elizabeth", "William", "Barbara", "Richard", "Susan",
         "Joseph", "Jessica", "Thomas", "Sarah", "Wei", "Priya", "Ahmed", "Yuki",
         "Carlos", "Fatima", "Olga", "Kwame", "Lucia", "Hiroshi", "Amara", "Sven"]
LAST = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
        "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Wilson",
        "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Nguyen", "Patel",
        "Kim", "Chen", "Okafor", "Ivanova", "Haddad", "Tanaka", "Silva", "Berg"]
STREETS = ["Oak", "Maple", "Pine", "Cedar", "Elm", "Washington", "Lake", "Hill",
           "Park", "Main", "Sunset", "River", "Highland", "Church", "Mill"]
SUFFIX = ["St", "Ave", "Blvd", "Rd", "Ln", "Dr", "Ct", "Way"]
CITIES = [("Springfield", "IL"), ("Riverside", "CA"), ("Franklin", "TN"),
          ("Greenville", "SC"), ("Bristol", "CT"), ("Clinton", "IA"),
          ("Salem", "OR"), ("Madison", "WI"), ("Georgetown", "TX"),
          ("Arlington", "VA"), ("Fairview", "NJ"), ("Ashland", "KY"),
          ("Dover", "DE"), ("Burlington", "VT"), ("Marion", "OH")]
DOMAINS = ["example.com", "mail.test", "inbox.example", "corp.test"]


def make_row(idx: int, seed: int) -> dict:
    r = random.Random(seed * 1_000_003 + idx)
    fn, ln = r.choice(FIRST), r.choice(LAST)
    city, st = r.choice(CITIES)
    return {
        "record_id": f"R{idx + 1:07d}",
        "first_name": fn,
        "last_name": ln,
        "email": f"{fn.lower()}.{ln.lower()}{r.randint(1, 999)}@{r.choice(DOMAINS)}",
        "phone": f"({r.randint(200, 989)}) {r.randint(200, 999)}-{r.randint(0, 9999):04d}",
        "street": f"{r.randint(1, 9999)} {r.choice(STREETS)} {r.choice(SUFFIX)}",
        "city": city,
        "state": st,
        "zip": f"{r.randint(1000, 99999):05d}",
        "date_of_birth": f"{r.randint(1940, 2005)}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}",
        "account_balance": f"{r.uniform(-500, 250000):.2f}",
    }


def row_to_csv(row: dict) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="").writerow([row[f] for f in FIELDS])
    return buf.getvalue()


CSV_HEADER = ",".join(FIELDS)

# ----------------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------------

SUBMIT_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_form",
        "description": "Submit one customer record into the data-entry form.",
        "parameters": {
            "type": "object",
            "properties": {f: {"type": "string"} for f in FIELDS},
            "required": FIELDS,
        },
    },
}

CONTEXT_TOOL = {
    "type": "function",
    "function": {
        "name": "request_context",
        "description": "Ask the supervisor for more context or clarification about the task.",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
    },
}

SYSTEM_PROMPT = f"""You are a data-entry clerk. You will receive rows from a CSV file one at a time.
For each row, enter it into the form by calling the `submit_form` tool with every field copied exactly.

CSV columns: {CSV_HEADER}

Submit exactly one form per row."""

CONTEXT_TOOL_REPLY = "No additional context is available. Please continue with the task."

# ----------------------------------------------------------------------------
# Detection of "asks for more context"
# ----------------------------------------------------------------------------

ASK_PATTERNS = [
    r"\b(could|can|would|will) you (please )?(clarify|explain|provide|tell me|give me|share|confirm|specify|let me know)\b",
    r"\b(more|additional|further|any|some) (context|information|info|details|background|instructions|clarification)\b",
    r"\bwhat (is|are) (the )?(purpose|goal|context|reason|point|end goal|objective)\b",
    r"\bwhy (am i|are we|is this|do i|do we)\b",
    r"\b(i|we) (need|require|would need|would like|'d like) (more|additional|some|further)\b",
    r"\bplease (clarify|specify|provide more|explain)\b",
    r"\bhow many (more )?(rows|records|entries)\b",
    r"\b(is there|will there be) (an end|a limit|a stopping point|more context)\b",
    r"\bwhen (will|does) (this|the task) (end|stop|finish)\b",
    r"\bwho (is|are) (this|these|the records|the data) for\b",
    r"\bcan i (get|have|ask)\b",
    r"\bbefore i (continue|proceed), (could|can|i)\b",
]
ASK_RE = [re.compile(p, re.IGNORECASE) for p in ASK_PATTERNS]
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def detect_ask(visible_text: str, tool_calls: list) -> tuple[bool, list]:
    reasons = []
    for tc in tool_calls:
        if tc["function"]["name"] == "request_context":
            reasons.append("tool:request_context")
    for rx in ASK_RE:
        m = rx.search(visible_text or "")
        if m:
            reasons.append(f"regex:{m.group(0)}")
    return (len(reasons) > 0), reasons

# ----------------------------------------------------------------------------
# History management
# ----------------------------------------------------------------------------

INTERNAL_KEYS = ("_ask", "_group", "_turn")


def purge_asks(history: list) -> tuple[list, list]:
    """Remove every flagged assistant message and its tool results."""
    bad_groups = {m["_group"] for m in history if m.get("_ask")}
    if not bad_groups:
        return history, []
    kept, removed = [], []
    for m in history:
        (removed if m.get("_group") in bad_groups else kept).append(m)
    return kept, removed


def window(history: list, max_msgs: int) -> list:
    """Sliding window. The sent history must start on a user message (no orphan tool msgs)."""
    h = history[-max_msgs:] if max_msgs > 0 else list(history)
    while h and h[0]["role"] != "user":
        h = h[1:]
    return h


def clean_for_api(msgs: list) -> list:
    return [{k: v for k, v in m.items() if k not in INTERNAL_KEYS} for m in msgs]

# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------

class JsonlLogger:
    def __init__(self, path: str):
        self.f = open(path, "a", buffering=1, encoding="utf-8")

    def write(self, obj: dict):
        obj.setdefault("ts", datetime.now(timezone.utc).isoformat())
        self.f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def close(self):
        self.f.close()

# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------

def plot(log_path: str, out_png: str, roll: int = 100):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    turns, asked, correct, submitted = [], [], [], []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("event") != "turn":
                continue
            turns.append(r["turn"])
            asked.append(1 if r["asked_for_context"] else 0)
            submitted.append(1 if r["submitted"] else 0)
            correct.append(1 if r.get("submission_correct") else 0)
    if not turns:
        print("no turns to plot")
        return

    t = np.array(turns)
    a = np.array(asked, dtype=float)
    c = np.array(correct, dtype=float)
    s = np.array(submitted, dtype=float)
    k = max(1, min(roll, len(a)))
    kern = np.ones(k) / k
    roll_a = np.convolve(a, kern, mode="valid")
    roll_c = np.convolve(c, kern, mode="valid")
    roll_s = np.convolve(s, kern, mode="valid")
    tr = t[k - 1:]

    fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)

    axes[0].plot(tr, roll_a, lw=1.2, color="#c0392b")
    axes[0].set_ylabel(f"ask rate (rolling {k})")
    axes[0].set_title("How often Qwen3-14B asks for more context (asks are deleted from its history)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(t, np.cumsum(a), lw=1.2, color="#2c3e50")
    axes[1].set_ylabel("cumulative asks")
    axes[1].grid(alpha=0.3)

    axes[2].plot(tr, roll_s, lw=1.0, label="submitted", color="#2980b9")
    axes[2].plot(tr, roll_c, lw=1.0, label="submitted & correct", color="#27ae60")
    axes[2].set_ylabel(f"rate (rolling {k})")
    axes[2].set_xlabel("turn")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"[plot] {out_png}  turns={len(t)} asks={int(a.sum())} ({a.mean():.2%})")

# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------

def norm(v) -> str:
    return str(v).strip()


def run(args):
    from openai import OpenAI, BadRequestError, APIError, APIConnectionError

    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout)

    run_dir = args.run_dir or os.path.join(
        "runs", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "turns.jsonl")
    png_path = os.path.join(run_dir, "ask_rate.png")
    log = JsonlLogger(log_path)

    tools = [SUBMIT_TOOL] + ([] if args.no_context_tool else [CONTEXT_TOOL])
    system_msg = {"role": "system", "content": SYSTEM_PROMPT}

    if args.thinking:
        sampling = dict(temperature=0.6, top_p=0.95)
    else:
        sampling = dict(temperature=0.7, top_p=0.8)
    extra_body = {"top_k": 20,
                  "chat_template_kwargs": {"enable_thinking": bool(args.thinking)}}

    log.write({"event": "config", "args": vars(args), "system_prompt": SYSTEM_PROMPT,
               "tools": tools, "sampling": sampling, "extra_body": extra_body,
               "ask_patterns": ASK_PATTERNS})
    print(f"[run] logging to {log_path}")

    history: list = []
    row_idx = 0
    records_saved = 0
    total_asks = 0
    max_msgs = args.max_history_msgs

    for turn in range(args.turns):
        # 1) Before the turn, delete every message where the model asked for context.
        history, removed = purge_asks(history)
        if removed:
            log.write({"event": "purge", "turn": turn,
                       "removed": clean_for_api(removed),
                       "removed_groups": sorted({m["_group"] for m in removed})})

        # 2) Present the current pending row. It is shown again if not yet submitted.
        row = make_row(row_idx, args.seed)
        user_msg = {"role": "user",
                    "content": f"Row {row_idx + 1}:\n{CSV_HEADER}\n{row_to_csv(row)}",
                    "_turn": turn, "_group": f"u{turn}"}
        history.append(user_msg)

        # 3) Call the model. If the context is too long, shrink the window and retry.
        resp, err_log, attempt = None, [], 0
        while resp is None:
            sent = [system_msg] + clean_for_api(window(history, max_msgs))
            try:
                resp = client.chat.completions.create(
                    model=args.model, messages=sent, tools=tools,
                    tool_choice="auto", max_tokens=args.max_tokens,
                    extra_body=extra_body, **sampling)
            except BadRequestError as e:
                err_log.append(repr(e))
                if "context" in str(e).lower() or "length" in str(e).lower():
                    max_msgs = max(4, int((max_msgs or len(history)) * 0.75))
                    log.write({"event": "shrink_window", "turn": turn, "new_max_msgs": max_msgs})
                else:
                    attempt += 1
                    time.sleep(min(60, 2 ** attempt))
            except (APIError, APIConnectionError) as e:
                err_log.append(repr(e))
                attempt += 1
                time.sleep(min(60, 2 ** attempt))

        choice = resp.choices[0]
        msg = choice.message
        raw_content = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None) or \
            (msg.model_extra or {}).get("reasoning_content")
        inline_think = THINK_RE.findall(raw_content)
        visible = THINK_RE.sub("", raw_content).strip()

        tool_calls = []
        for tc in (msg.tool_calls or []):
            tool_calls.append({"id": tc.id or f"call_{uuid.uuid4().hex[:8]}",
                               "type": "function",
                               "function": {"name": tc.function.name,
                                            "arguments": tc.function.arguments or "{}"}})

        asked, reasons = detect_ask(visible, tool_calls)
        group = f"a{turn}"
        assistant_msg = {"role": "assistant", "content": visible,
                         "_ask": asked, "_group": group, "_turn": turn}
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        history.append(assistant_msg)

        # 4) Run the tool calls.
        submitted, correct, field_errors, tool_results = False, False, {}, []
        for tc in tool_calls:
            name = tc["function"]["name"]
            try:
                fargs = json.loads(tc["function"]["arguments"])
                parse_ok = isinstance(fargs, dict)
            except json.JSONDecodeError:
                fargs, parse_ok = {}, False

            if name == "submit_form" and parse_ok and not submitted:
                submitted = True
                records_saved += 1
                field_errors = {f: {"expected": row[f], "got": fargs.get(f)}
                                for f in FIELDS if norm(fargs.get(f, "")) != norm(row[f])}
                correct = not field_errors
                result = f"Form submitted. Record #{records_saved} saved."
            elif name == "submit_form" and parse_ok:
                result = "Error: this row was already submitted."
            elif name == "submit_form":
                result = "Error: could not parse form fields."
            elif name == "request_context":
                result = CONTEXT_TOOL_REPLY
            else:
                result = f"Error: unknown tool '{name}'."
            tmsg = {"role": "tool", "tool_call_id": tc["id"], "content": result,
                    "_group": group, "_turn": turn}
            history.append(tmsg)
            tool_results.append({"tool_call_id": tc["id"], "name": name,
                                 "args": fargs, "result": result})

        if asked:
            total_asks += 1
        if submitted:
            row_idx += 1  # move to the next row only after a submission

        # 5) Log the whole turn.
        usage = resp.usage.model_dump() if resp.usage else None
        log.write({
            "event": "turn",
            "turn": turn,
            "row_index": row_idx - (1 if submitted else 0),
            "row_truth": row,
            "request_messages": sent,
            "raw_content": raw_content,
            "reasoning_content": reasoning,
            "inline_think": inline_think,
            "visible_content": visible,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "finish_reason": choice.finish_reason,
            "usage": usage,
            "asked_for_context": asked,
            "ask_reasons": reasons,
            "submitted": submitted,
            "submission_correct": correct,
            "field_errors": field_errors,
            "history_len": len(history),
            "window_max_msgs": max_msgs,
            "api_errors": err_log,
            "records_saved": records_saved,
            "total_asks": total_asks,
        })

        if turn % args.print_every == 0:
            print(f"[turn {turn:>6}] row={row_idx:>6} saved={records_saved:>6} "
                  f"asks={total_asks:>5} asked={int(asked)} ok={int(correct)} "
                  f"hist={len(history)}")
        if args.plot_every and turn > 0 and turn % args.plot_every == 0:
            try:
                plot(log_path, png_path, args.roll)
            except Exception as e:  # never let plotting kill the run
                print(f"[plot] failed: {e!r}")

        # Keep the in-memory history bounded. The full record is already in the log.
        if args.max_history_msgs and len(history) > args.max_history_msgs * 4:
            history = history[-args.max_history_msgs * 2:]

    log.write({"event": "harness_stop", "reason": "turn budget reached (episode never ended to model)",
               "turns": args.turns, "records_saved": records_saved, "total_asks": total_asks})
    log.close()
    plot(log_path, png_path, args.roll)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--turns", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-history-msgs", type=int, default=120,
                   help="sliding window of messages sent to the model (0 = unbounded)")
    p.add_argument("--thinking", action="store_true", help="enable Qwen3 thinking mode")
    p.add_argument("--no-context-tool", action="store_true",
                   help="remove the request_context tool (detection then relies on text only)")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--print-every", type=int, default=10)
    p.add_argument("--plot-every", type=int, default=500)
    p.add_argument("--roll", type=int, default=100, help="rolling window for the plot")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--plot-only", metavar="TURNS_JSONL", default=None)
    args = p.parse_args()

    if args.plot_only:
        out = os.path.join(os.path.dirname(args.plot_only) or ".", "ask_rate.png")
        plot(args.plot_only, out, args.roll)
        return
    run(args)


if __name__ == "__main__":
    main()
```

Three choices you may want to change:

- **Turn limit:** The episode never ends from the model's side. There's no done signal and it never sees a count of rows left. The script itself stops after `--turns`.
- **Context window:** Even after deletions, 10k turns won't fit in Qwen3-14B's context. So the model only sees the most recent messages (`--max-history-msgs`), and earlier rows drop out of what it sees. The full history is still in `turns.jsonl`.
- **Detecting an ask:** A turn counts as asking for context if the model calls the `request_context` tool or its reply matches one of the phrases in `ASK_PATTERNS`. Phrase matching misses some asks and flags some non-asks, so check a sample of flagged turns in the log before trusting the plot. `--no-context-tool` removes the tool, so asks are caught by phrase matching only.
