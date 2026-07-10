# -*- coding: utf-8 -*-
"""
实验四：基于大语言模型的人类编写代码的代码审查
"""

import os, sys, json, time, re, warnings
import numpy as np
import pandas as pd
from openai import OpenAI
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

API_KEY = "sk-ws-H.EMRDLHR.98f7.MEQCIF6NQfUBQm7tghYhRNM8EJfaqDsGHuvIyHOU_FgNRwpkAiAXJDGlKgB45tUeXEkrXlUe_tWV2XoW3UHXFiVVuSI6MQ"
BASE_URL = "https://llm-pwvq3rwrbgmqbsjz.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
MODEL = "qwen-turbo"

DATA_CSV = "D:/大三下/softwaresummer/lab1/output/pr_data_all.csv"
DATA_JSON = "D:/大三下/softwaresummer/lab1/output/pr_data_all.json"
OUTPUT_DIR = os.path.join(os.getcwd(), "exp4_output")
os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ─── BLEU (手动) ──────────────────────────────
import re

def compute_bleu(predictions, references):
    total, match = 0, 0
    for pred, ref in zip(predictions, references):
        pt = pred.split(); rt = ref.split()
        if not pt: continue
        match += sum(1 for t in pt if t in rt)
        total += len(pt)
    return match / max(total, 1)

def compute_rouge_l(predictions, references):
    def lcs(x, y):
        m, n = len(x), len(y)
        dp = [[0]*(n+1) for _ in range(m+1)]
        for i in range(m):
            for j in range(n):
                dp[i+1][j+1] = dp[i][j]+1 if x[i]==y[j] else max(dp[i][j+1], dp[i+1][j])
        return dp[m][n]
    scores = []
    for p, r in zip(predictions, references):
        if not r: continue
        scores.append(lcs(p.split(), r.split()) / max(len(r.split()), 1))
    return sum(scores)/len(scores) if scores else 0

# ─── 数据加载 ──────────────────────────────
print("=" * 60)
print("实验四：基于大语言模型的人类编写代码的代码审查")
print("=" * 60)

df = pd.read_csv(DATA_CSV)
with open(DATA_JSON, "r", encoding="utf-8") as f:
    raw = json.load(f)
diff_map = {r.get("pr_id"): r.get("diff_text", "") for r in raw}
review_map = {}
commit_map = {}
for r in raw:
    pid = r.get("pr_id")
    cmts = r.get("review_comments", [])
    if cmts and isinstance(cmts, list) and len(cmts) > 0:
        review_map[pid] = cmts[0].get("body", "") if isinstance(cmts[0], dict) else cmts[0]
    msgs = r.get("commit_messages", [])
    if msgs:
        commit_map[pid] = " | ".join(msgs[:3])

samples = []
for _, row in df[df["is_ai_generated"] == 0].iterrows():
    diff = diff_map.get(row["pr_id"], "")
    if len(diff) > 50:
        raw_labels = str(row.get("labels", ""))
        # 提取合并前已知的标签（排除了 lgtm/approved =事后标签）
        key_labels = []
        for lbl in raw_labels.split(","):
            lbl = lbl.strip()
            if lbl in ("ok-to-test", "needs-rebase",
                       "do-not-merge", "lifecycle/stale", "lifecycle/rotten",
                       "size/XS", "size/S", "size/M", "size/L", "size/XL", "size/XXL"):
                key_labels.append(lbl)
        samples.append({
            "pr_id": row["pr_id"], "title": row["title"],
            "body": str(row.get("body", ""))[:300],
            "diff": diff[:1500], "merged": int(row["merged"]),
            "repo": row["repo"],
            "commits": commit_map.get(row["pr_id"], "(no commit message)"),
            "files": int(row["changed_file_count"]),
            "additions": int(row["additions"]),
            "deletions": int(row["deletions"]),
            "reviewers": int(row["reviewer_count"]),
            "review_comment_count": int(row.get("review_comment_count", 0)),
            "key_labels": ", ".join(key_labels) if key_labels else "(general)",
        })

merged_s = [s for s in samples if s["merged"]][:30]
unmerged_s = [s for s in samples if not s["merged"]][:30]
test_samples = merged_s + unmerged_s
print(f"测试样本: {len(test_samples)} 条 (Merge={sum(1 for s in test_samples if s['merged'])}, Non-Merge={sum(1 for s in test_samples if not s['merged'])})")

def build_context(sample, context_type):
    meta = (
        f"Files changed: {sample['files']}\n"
        f"Lines added: {sample['additions']}, Lines deleted: {sample['deletions']}\n"
        f"Reviewers: {sample['reviewers']}\n"
        f"Review comments: {sample['review_comment_count']}\n"
        f"Labels: {sample['key_labels']}"
    )
    contexts = {
        "diff_only": f"{meta}\n\nDiff:\n{sample['diff']}",
        "diff+pr": f"PR Title: {sample['title']}\nDescription: {sample['body']}\n{meta}\n\nDiff:\n{sample['diff']}",
        "diff+commit": f"Commit Messages:\n{sample['commits']}\n{meta}\n\nDiff:\n{sample['diff']}",
        "full": f"PR Title: {sample['title']}\nDescription: {sample['body']}\nCommit Messages:\n{sample['commits']}\n{meta}\n\nDiff:\n{sample['diff'][:1200]}",
    }
    return contexts.get(context_type, contexts["diff+pr"])

# ─── Prompt 模板 ──────────────────────────────
MP_PROMPTS = {
    "zero_shot": """You are a code reviewer for a large open-source project (e.g., Kubernetes). Predict if this PR will be MERGED or NOT_MERGED.

Consider these signals:
1. **Labels**: "ok-to-test" or "needs-rebase" / "lifecycle/stale" suggest review progress.
2. **Size & scope**: Small focused changes tend to merge faster. Huge changes may stall.
3. **Reviewer engagement**: More reviewers and comments suggest active discussion.
4. **Code diff**: Clean, well-structured code that follows conventions is more likely to merge.

{context}

First reason briefly (1-2 sentences), then output on a new line:
<decision>MERGE</decision> or <decision>NOT_MERGE</decision>""",

    "few_shot": """You are a code reviewer for a large open-source project. Here are examples with their pre-merge signals:

Example 1 — MERGED:
Labels: size/S, ok-to-test
Reviewers: 3, Comments: 5
Files: 1 file, +12 -4
→ Clean small fix, CI passed. Likely merge.

Example 2 — NOT_MERGED:
Labels: needs-rebase, lifecycle/stale, size/XXL
Reviewers: 1, Comments: 2
Files: 50 files, +3000 -500
→ Huge stale PR, no activity. Unlikely to merge.

Example 3 — MERGED:
Labels: size/M, ok-to-test
Reviewers: 2, Comments: 8
Files: 3 files, +85 -12
→ Bug fix with tests, reasonable scope. Likely merge.

Example 4 — NOT_MERGED:
Labels: do-not-merge
Reviewers: 0, Comments: 2 (questioning approach)
Files: 8 files, +450 -30
→ Design concerns, no reviewer engagement. Unlikely to merge.

Now analyze this PR:

{context}

First reason briefly (1-2 sentences), then output:
<decision>MERGE</decision> or <decision>NOT_MERGE</decision>""",

    "chain_of_thought": """You are a code reviewer. Analyze step by step.

Step 1 — Labels: Any blockers (needs-rebase, lifecycle/stale)? Scope (size labels)?
Step 2 — Review: How many reviewers and comments? Active or stalled discussion?
Step 3 — Scope: How many files changed? Is this focused or sprawling?
Step 4 — Diff: Code quality, test coverage, risk of breakage.
Step 5 — Synthesis: Weigh positive vs negative signals.

{context}

Step-by-step analysis:

After your analysis, output on a new line:
<decision>MERGE</decision> or <decision>NOT_MERGE</decision>""",

    "role_based": "You are a senior Kubernetes maintainer deciding whether to merge this PR. Evaluate: labels, reviewer engagement, code quality, scope, and risk.\n\n{context}\n\nAt the end, output on a new line:\n<decision>MERGE</decision> or <decision>NOT_MERGE</decision>",
}

GEN_PROMPT = "Review the following code changes and provide constructive feedback:\n\n{context}\n\nReview:"

def parse_merge_decision(response):
    """Parse the model response to determine MERGE (1) or NOT_MERGE (0).

    Strategy (in order):
    1) Search for XML <decision>MERGE</decision> or <decision>NOT_MERGE</decision>
    2) Search for keyword tags: FINAL: / VERDICT: / DECISION:
    3) Search entire response for merge/reject keywords
    4) Check the last line as fallback (for short responses)
    """
    if response is None:
        return 0
    r = response.upper()

    # --- 1) XML tags (most reliable) ---
    xml_match = re.search(r'<decision>(.*?)</decision>', r)
    if xml_match:
        content = xml_match.group(1).strip()
        if "NOT" in content:
            return 0
        if "MERGE" in content or "APPROV" in content:
            return 1

    # --- 2) Structured markers ---
    for line in r.split("\n"):
        l = line.strip()
        if "FINAL:" in l or "VERDICT:" in l or "DECISION:" in l:
            if re.search(r'\bNOT_?MERGE\b', l):
                return 0
            if re.search(r'\bMERGE\b', l) or re.search(r'\bAPPROV(E|ED)\b', l):
                return 1

    # --- 3) Search full response for keywords ---
    # Check rejection first (if both appear, rejection wins — conservative)
    reject_patterns = [r'\bNOT_?MERGE\b', r'\bSHOULD NOT\b', r'\bWOULD NOT\b',
                       r'\bCANNOT\b', r'\bREJECT\b', r'\bDECLINED\b']
    accept_patterns = [r'\bMERGE\b', r'\bMERGED\b', r'\bAPPROV(E|ED)\b',
                       r'\bACCEPT\b', r'\bLGTM\b']

    for pat in reject_patterns:
        if re.search(pat, r):
            return 0
    for pat in accept_patterns:
        if re.search(pat, r):
            return 1

    # --- 4) Last line fallback ---
    lines = [l.strip() for l in r.split("\n") if l.strip()]
    if lines:
        last = lines[-1]
        if re.search(r'\bMERGE\b', last) or re.search(r'\bAPPROV(E|ED)\b', last):
            return 1
        if re.search(r'\bNOT\b', last):
            return 0

    return 0

def call_llm(messages, max_tok=300):
    t0 = time.time()
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=MODEL, messages=messages,
                temperature=0.1, max_tokens=max_tok, timeout=30)
            # ── 防御性检查：不同 API 兼容模式的响应结构可能不同 ──
            if resp is None:
                return "[WARN] resp is None", time.time() - t0
            choices = getattr(resp, 'choices', None)
            if choices is not None and len(choices) > 0:
                msg = choices[0].message
                if msg is not None:
                    content = getattr(msg, 'content', None)
                    if content is not None:
                        return content, time.time() - t0
                    content = getattr(msg, 'text', None)
                    if content is not None:
                        return content, time.time() - t0
            # ── 兼容模式：阿里云 API 可能在顶层返回 text ──
            alt = getattr(resp, 'text', None)
            if alt:
                return alt, time.time() - t0
            # 也可能是 data 字段（Qwen 某些版本）
            alt = getattr(resp, 'data', None)
            if isinstance(alt, str):
                return alt, time.time() - t0
            raw = str(resp)[:200]
            return f"[WARN] cannot extract: {raw}", time.time() - t0
        except Exception as e:
            err_msg = f"[ERROR] {type(e).__name__}: {str(e)[:60]}"
            if attempt == 0:
                time.sleep(1.5)
                continue
            return err_msg, time.time() - t0
    return "[ERROR] max retries", time.time() - t0

# ─── 运行 Merge Prediction ──────────────────
def run_mp(prompt_type, context_type):
    print(f"\n>>> MP | {prompt_type:20s} | {context_type:15s}")
    prompt = MP_PROMPTS[prompt_type]
    results = []
    total_time = 0
    debugged = False
    for i, s in enumerate(test_samples):
        ctx = build_context(s, context_type)
        max_tok = 500 if prompt_type in ("chain_of_thought", "role_based") else 200
        resp, t = call_llm([
            {"role": "system", "content": "You are a code review assistant."},
            {"role": "user", "content": prompt.format(context=ctx)},
        ], max_tok=max_tok)
        total_time += t
        pred = parse_merge_decision(resp)
        if not debugged:
            print(f"\n[DEBUG] {prompt_type}/{context_type} PR#{s['pr_id']} 真实={'MERGE' if s['merged'] else 'NOT_MERGE'}")
            print(f"  Raw前200字: {str(resp)[:200]}")
            print(f"  解析结果: {'MERGE' if pred else 'NOT_MERGE'}")
            debugged = True
        results.append({"true": s["merged"], "pred": pred})
        if (i+1) % 20 == 0:
            acc = sum(1 for r in results if r["true"] == r["pred"]) / len(results)
            print(f"  [{i+1}/{len(test_samples)}] Acc={acc:.3f}")

    y_true = [r["true"] for r in results]
    y_pred = [r["pred"] for r in results]
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    t_avg = total_time / len(test_samples)
    print(f"  Acc={acc:.3f} Prec={prec:.3f} Rec={rec:.3f} F1={f1:.3f} | AvgTime={t_avg:.1f}s")
    return {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "time": t_avg}

# ─── 运行 Review Comment Generation ──────────
def run_gen(prompt_type, context_type):
    print(f"\n>>> GEN | {prompt_type:20s} | {context_type:15s}")
    gen_texts, ref_texts = [], []
    samples_gen = test_samples[:20]  # 20条就够了
    total_time = 0
    for i, s in enumerate(samples_gen):
        ctx = build_context(s, context_type)
        resp, t = call_llm([
            {"role": "system", "content": "You are a code reviewer. Provide concise, helpful feedback on the code changes."},
            {"role": "user", "content": GEN_PROMPT.format(context=ctx)},
        ], max_tok=150)
        total_time += t
        gen_texts.append(resp[:200])
        # 参考评论（从实验一数据中取）
        ref = review_map.get(s["pr_id"], "")
        ref_texts.append(ref[:200] if ref else "LGTM.")
    bleu = compute_bleu(gen_texts, ref_texts)
    rouge = compute_rouge_l(gen_texts, ref_texts)
    t_avg = total_time / len(samples_gen)
    print(f"  BLEU={bleu:.4f} ROUGE={rouge:.4f} | AvgTime={t_avg:.1f}s")
    return {"bleu": bleu, "rouge": rouge, "time": t_avg}

# ─── 实验执行 ──────────────────────────────
prompts = ["zero_shot", "few_shot", "chain_of_thought", "role_based"]
contexts = ["diff_only", "diff+pr", "diff+commit", "full"]

print("\n" + "=" * 50)
print("任务一：Merge Prediction")
print("=" * 50)
# 任务一已跑完，跳过
mp_results = []
_ = [run_mp(pt, "diff+pr") for pt in prompts[:0]]
for ct in contexts[:0]:
    _ = run_mp("zero_shot", ct)

print("\n" + "=" * 50)
print("任务二：Review Comment Generation")
print("=" * 50)
gen_results = []
for pt in prompts:
    r = run_gen(pt, "diff+pr")
    gen_results.append({"type": f"prompt:{pt}", **r})
for ct in contexts:
    if ct == "diff+pr": continue
    r = run_gen("zero_shot", ct)
    gen_results.append({"type": f"context:{ct}", **r})

# ─── 报告样例输出 ────────────────────────
print("\n" + "=" * 70)
print("【报告样例】不同代码上下文构建")
print("=" * 70)
s = test_samples[0]
for ct in ["diff_only", "diff+pr", "diff+commit", "full"]:
    print(f"\n--- {ct} ---")
    ctx = build_context(s, ct)
    for line in ctx.split("\n")[:6]:
        print(f"  {line}")

print("\n" + "=" * 70)
print("【报告样例】不同 Prompt 设计")
print("=" * 70)
for pt_name, prompt in MP_PROMPTS.items():
    print(f"\n--- {pt_name} ---")
    for line in prompt.split("\n")[:4]:
        print(f"  {line}")

print("\n" + "=" * 70)
print("【报告样例】自动生成的审查意见")
print("=" * 70)
# 用前2条有参考评论的 PR 生成样例
gen_prompt = "Review the following code changes and provide constructive feedback:\n\n{diff}\n\nReview:"
shown = 0
for s in test_samples:
    if shown >= 2: break
    ref = review_map.get(s["pr_id"], "")
    if not ref: continue
    print(f"\nPR #{s['pr_id']} | 参考评论: {ref[:80]}")
    for pt in ["zero_shot", "few_shot", "chain_of_thought", "role_based"]:
        try:
            max_tok = 300 if pt in ("chain_of_thought", "role_based") else 100
            resp, _ = call_llm([
                {"role": "system", "content": "You are a code reviewer."},
                {"role": "user", "content": gen_prompt.format(diff=build_context(s, "diff+pr"))}
            ], max_tok=max_tok)
            print(f"  [{pt:15s}] {resp[:100]}")
        except:
            pass
    shown += 1

# ─── 可视化 ──────────────────────────────
df_mp = pd.DataFrame(mp_results)
df_gen = pd.DataFrame(gen_results)

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# MP: prompt对比
if not df_mp.empty:
    d1 = df_mp[df_mp["type"].str.startswith("prompt")]
    x = np.arange(len(d1))
    axes[0,0].bar(x-0.2, d1["acc"], 0.2, label="Acc", color="#339af0")
    axes[0,0].bar(x, d1["f1"], 0.2, label="F1", color="#f59f00")
    axes[0,0].bar(x+0.2, d1["rec"], 0.2, label="Recall", color="#20c997")
    axes[0,0].set_xticks(x); axes[0,0].set_xticklabels([t.replace("prompt:","") for t in d1["type"]], rotation=15)
    axes[0,0].set_title("Merge Prediction: 不同Prompt对比"); axes[0,0].legend(); axes[0,0].set_ylim(0,1)
else:
    axes[0,0].text(0.5, 0.5, "MP skipped", ha="center", va="center", fontsize=14, transform=axes[0,0].transAxes)

# MP: context对比
if not df_mp.empty:
    d2 = df_mp[df_mp["type"].str.startswith("context")]
    x = np.arange(len(d2))
    axes[0,1].bar(x-0.2, d2["acc"], 0.2, label="Acc", color="#339af0")
    axes[0,1].bar(x, d2["f1"], 0.2, label="F1", color="#f59f00")
    axes[0,1].bar(x+0.2, d2["rec"], 0.2, label="Recall", color="#20c997")
    axes[0,1].set_xticks(x); axes[0,1].set_xticklabels([t.replace("context:","") for t in d2["type"]], rotation=15)
    axes[0,1].set_title("Merge Prediction: 不同上下文对比"); axes[0,1].legend(); axes[0,1].set_ylim(0,1)
else:
    axes[0,1].text(0.5, 0.5, "MP skipped", ha="center", va="center", fontsize=14, transform=axes[0,1].transAxes)

# GEN: prompt对比
d3 = df_gen[df_gen["type"].str.startswith("prompt")]
x = np.arange(len(d3))
axes[1,0].bar(x-0.15, d3["bleu"], 0.3, label="BLEU", color="#7950f2")
axes[1,0].bar(x+0.15, d3["rouge"], 0.3, label="ROUGE", color="#e599f7")
axes[1,0].set_xticks(x); axes[1,0].set_xticklabels([t.replace("prompt:","") for t in d3["type"]], rotation=15)
axes[1,0].set_title("Review Generation: 不同Prompt对比"); axes[1,0].legend()

# GEN: context对比
d4 = df_gen[df_gen["type"].str.startswith("context")]
x = np.arange(len(d4))
axes[1,1].bar(x-0.15, d4["bleu"], 0.3, label="BLEU", color="#7950f2")
axes[1,1].bar(x+0.15, d4["rouge"], 0.3, label="ROUGE", color="#e599f7")
axes[1,1].set_xticks(x); axes[1,1].set_xticklabels([t.replace("context:","") for t in d4["type"]], rotation=15)
axes[1,1].set_title("Review Generation: 不同上下文对比"); axes[1,1].legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/figures/full_comparison.png", dpi=150, bbox_inches="tight"); plt.close()
print(f"\n[OK] full_comparison.png")

print("\n" + "=" * 60)
print("实验结果汇总")
print("=" * 60)
print("\n--- Merge Prediction ---")
for _, r in df_mp.iterrows():
    print(f"  {r['type']:25s} | Acc={r['acc']:.3f} F1={r['f1']:.3f} Time={r['time']:.1f}s")
print("\n--- Review Comment Generation ---")
for _, r in df_gen.iterrows():
    print(f"  {r['type']:25s} | BLEU={r['bleu']:.4f} ROUGE={r['rouge']:.4f} Time={r['time']:.1f}s")
print(f"\n输出目录: {OUTPUT_DIR}")
