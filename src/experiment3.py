# -*- coding: utf-8 -*-
"""
实验三：基于深度学习的人类编写代码的代码审查

任务：
  1. Merge Prediction  (CodeBERT 分类)
  2. Review Comment Generation (CodeBERT 生成)

与实验二对比：深度学习自动学习特征，无需人工设计
"""

import os, sys, json, time, warnings, re
# ⚡ 必须在 import transformers 之前设置镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['CURL_CA_BUNDLE'] = ''

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 关掉 SSL 验证（Windows 证书问题）
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import urllib3
urllib3.disable_warnings()

import torch
from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
    TrainingArguments, Trainer, EarlyStoppingCallback,
    pipeline
)
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
# hf-mirror 也可能有 SSL 问题，统一关掉
os.environ['CURL_CA_BUNDLE'] = ''

# ─── 路径 ──
DATA_CSV  = "D:/大三下/softwaresummer/lab1/output/pr_data_all.csv"
DATA_JSON = "D:/大三下/softwaresummer/lab1/output/pr_data_all.json"
OUTPUT_DIR = os.path.join(os.getcwd(), "exp3_output")
os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  显存: {torch.cuda.get_device_properties(0).total_memory // 1024**3}GB")

# ============================================================
# 1. 数据准备
# ============================================================
def load_data():
    print("\n" + "=" * 60)
    print("步骤一：数据准备")
    print("=" * 60)

    df = pd.read_csv(DATA_CSV)
    # 人类代码
    df_h = df[df['is_ai_generated'] == 0].reset_index(drop=True)
    print(f"  人类代码: {len(df_h)} 条")

    # 加载 JSON 获取 diff_text
    with open(DATA_JSON, "r", encoding="utf-8") as f:
        raw = json.load(f)
    diff_map = {}
    for r in raw:
        diff_map[r.get("pr_id")] = r.get("diff_text", "")

    # Merge Prediction 数据（结构化特征 + 文本）
    mp_data = []
    for _, row in df_h.iterrows():
        pr_id = row["pr_id"]
        diff = diff_map.get(pr_id, "")
        # 结构化特征：转成文本让 CodeBERT 也能看到
        feat_text = (f"[FEAT] files={row['changed_file_count']} "
                     f"add={row['additions']} del={row['deletions']} "
                     f"reviewers={row['reviewer_count']} "
                     f"comments={row['review_comment_count']} "
                     f"commits={row['commit_count']} "
                     f"approved={row['review_approved']} "
                     f"changes_req={row['review_changes_requested']}")
        # 文本内容
        text = f"PR: {row['title']}\n{feat_text}\n"
        if str(row.get('body', '')):
            text += f"Desc: {str(row['body'])[:200]}\n"
        if diff:
            text += f"Diff:\n{diff[:1500]}"
        mp_data.append({
            "text": text,
            "label": int(row["merged"]),
            "pr_id": pr_id,
            "repo": row["repo"],
        })

    df_mp = pd.DataFrame(mp_data)
    print(f"  Merge Prediction 数据: {len(df_mp)} 条")
    print(f"    已合并: {df_mp['label'].sum()}, "
          f"未合并: {(1-df_mp['label']).sum()}")

    # Review Comment Generation 数据
    # 从 JSON 中提取已有的 review comments 作为训练数据
    gen_data = []
    for r in raw:
        comments = r.get("review_comments", [])
        diff = r.get("diff_text", "")
        if comments and diff:
            # 用第一个 comment 作为目标
            first_cmt = comments[0]["body"][:200] if isinstance(comments[0], dict) else ""
            if first_cmt and len(first_cmt) > 10:
                gen_data.append({
                    "input": f"Review the following code changes:\n{diff[:800]}",
                    "output": first_cmt,
                    "pr_id": r.get("pr_id"),
                })
    df_gen = pd.DataFrame(gen_data) if gen_data else pd.DataFrame()
    print(f"  Review Comment Generation 数据: {len(df_gen)} 条")

    # 划分训练集 / 验证集 / 测试集 (7:1:2)
    from sklearn.model_selection import train_test_split
    train_idx, tmp_idx = train_test_split(
        range(len(df_mp)), test_size=0.3, random_state=42,
        stratify=df_mp["label"])
    val_idx, test_idx = train_test_split(
        tmp_idx, test_size=2/3, random_state=42,
        stratify=df_mp.iloc[tmp_idx]["label"])
    train_mp = df_mp.iloc[train_idx].reset_index(drop=True)
    val_mp   = df_mp.iloc[val_idx].reset_index(drop=True)
    test_mp  = df_mp.iloc[test_idx].reset_index(drop=True)
    print(f"\n  训练集: {len(train_mp)} 条 (Merge率 {train_mp['label'].mean():.2f})")
    print(f"  验证集: {len(val_mp)} 条 (Merge率 {val_mp['label'].mean():.2f})")
    print(f"  测试集: {len(test_mp)} 条 (Merge率 {test_mp['label'].mean():.2f})")

    return train_mp, val_mp, test_mp, df_gen


# ============================================================
# 2. Merge Prediction 数据集
# ============================================================
class PRDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx], truncation=True, padding="max_length",
            max_length=self.max_len, return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ============================================================
# 3. 任务一：Merge Prediction
# ============================================================
def train_merge_prediction(train_df, val_df, test_df):
    print("\n" + "=" * 60)
    print("任务一：Merge Prediction (CodeBERT 微调)")
    print("=" * 60)

    model_path = "C:/Users/51003/.cache/claude_models/codebert-base"
    print(f"  加载模型: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=2)
    model.to(DEVICE)
    print(f"  参数量: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    # 分类权重（防止模型全猜 merge）
    from sklearn.utils.class_weight import compute_class_weight
    class_weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=train_df["label"].values)
    print(f"  类别权重: Non-Merge={class_weights[0]:.2f}, Merge={class_weights[1]:.2f}")
    weight_tensor = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
    model.config.num_labels = 2

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            loss_fct = torch.nn.CrossEntropyLoss(weight=weight_tensor)
            loss = loss_fct(logits, labels)
            return (loss, outputs) if return_outputs else loss

    # 数据集
    train_ds = PRDataset(train_df["text"].tolist(), train_df["label"].tolist(), tokenizer, max_len=512)
    val_ds   = PRDataset(val_df["text"].tolist(), val_df["label"].tolist(), tokenizer, max_len=512)
    test_ds  = PRDataset(test_df["text"].tolist(), test_df["label"].tolist(), tokenizer, max_len=512)

    # 训练参数
    args = TrainingArguments(
        output_dir=f"{OUTPUT_DIR}/codebert_mp",
        eval_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=4,
        per_device_eval_batch_size=8,
        num_train_epochs=6,
        learning_rate=3e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_dir=f"{OUTPUT_DIR}/logs",
        logging_steps=30,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        probas = torch.nn.functional.softmax(torch.from_numpy(logits), dim=-1).numpy()[:, 1]
        return {
            "accuracy": accuracy_score(labels, preds),
            "precision": precision_score(labels, preds, zero_division=0),
            "recall": recall_score(labels, preds, zero_division=0),
            "f1": f1_score(labels, preds, zero_division=0),
            "roc_auc": roc_auc_score(labels, probas),
        }

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    print("\n  开始训练...")
    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0

    # 评估
    print("\n  评估...")
    eval_result = trainer.evaluate()
    print(f"\n  训练时间: {train_time:.0f}s")

    # 详细预测
    pred_out = trainer.predict(test_ds)
    y_pred = np.argmax(pred_out.predictions, axis=-1)
    y_prob = torch.nn.functional.softmax(
        torch.from_numpy(pred_out.predictions), dim=-1).numpy()[:, 1]
    y_true = pred_out.label_ids

    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "time": train_time,
    }

    print(f"\n  Merge Prediction 结果:")
    for k, v in results.items():
        if k != "time":
            print(f"    {k}: {v:.4f}")
    print(f"    time: {train_time:.0f}s")

    # 保存模型
    model.save_pretrained(f"{OUTPUT_DIR}/codebert_mp_final")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/codebert_mp_final")
    print(f"  模型已保存: {OUTPUT_DIR}/codebert_mp_final")

    return results, y_true, y_pred, y_prob


def compute_bleu(predictions, references):
    """手动计算简单 BLEU-1，避免从 HuggingFace 下载 evaluate 库"""
    total = 0
    match = 0
    for pred, ref in zip(predictions, references):
        pred_tokens = pred.split()
        ref_tokens = ref.split()
        if not pred_tokens:
            continue
        match += sum(1 for t in pred_tokens if t in ref_tokens)
        total += len(pred_tokens)
    return match / max(total, 1)


# ============================================================
# 4. 任务二：Review Comment Generation
# ============================================================
def train_review_generation(df_gen):
    print("\n" + "=" * 60)
    print("任务二：Review Comment Generation（微调 CodeT5）")
    print("=" * 60)

    if len(df_gen) < 10:
        print("  [SKIP] 数据不足（需要至少 10 条 review comments）")
        return None, None, None

    # 使用 CodeT5-small（CodeBERT 的变体，专为代码生成设计）
    # CodeT5 = CodeBERT + Transformer Decoder，支持代码→文本生成
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Seq2SeqTrainingArguments, Seq2SeqTrainer

    model_name = "Salesforce/codet5-small"
    print(f"  加载模型: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True).to(DEVICE)
    print(f"  参数量: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    print(f"  训练数据: {len(df_gen)} 条 review comments")

    # 分割
    gen_train = df_gen.sample(frac=0.8, random_state=42)
    gen_test  = df_gen.drop(gen_train.index).reset_index(drop=True)
    gen_train = gen_train.reset_index(drop=True)

    # 数据集
    class GenDataset(Dataset):
        def __init__(self, df, tokenizer, max_in=256, max_out=64):
            self.inputs = df["input"].tolist()
            self.outputs = df["output"].tolist()
            self.tokenizer = tokenizer
            self.max_in, self.max_out = max_in, max_out
        def __len__(self):
            return len(self.inputs)
        def __getitem__(self, i):
            inp = self.tokenizer(self.inputs[i], truncation=True, padding="max_length",
                                 max_length=self.max_in, return_tensors="pt")
            out = self.tokenizer(self.outputs[i], truncation=True, padding="max_length",
                                 max_length=self.max_out, return_tensors="pt")
            return {
                "input_ids": inp["input_ids"].squeeze(0),
                "attention_mask": inp["attention_mask"].squeeze(0),
                "labels": out["input_ids"].squeeze(0),
            }

    train_ds = GenDataset(gen_train, tokenizer)
    test_ds  = GenDataset(gen_test, tokenizer)

    args = Seq2SeqTrainingArguments(
        output_dir=f"{OUTPUT_DIR}/codet5_rcg",
        eval_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=4,
        per_device_eval_batch_size=8,
        num_train_epochs=5,
        learning_rate=3e-5,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        report_to="none",
        save_total_limit=1,
        load_best_model_at_end=True,
    )

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        bleu_score = compute_bleu(decoded_preds, decoded_labels)
        return {"bleu": bleu_score}

    trainer = Seq2SeqTrainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )

    print("\n  开始微调 CodeT5...")
    trainer.train()

    # 生成样例
    print(f"\n  生成审查意见样例...")
    samples = []
    for i in range(min(20, len(gen_test))):
        inp = gen_test.iloc[i]["input"]
        ref = gen_test.iloc[i]["output"]
        inputs = tokenizer(inp[:256], return_tensors="pt", truncation=True).to(DEVICE)
        out = model.generate(**inputs, max_new_tokens=50, do_sample=True, temperature=0.7)
        gen = tokenizer.decode(out[0], skip_special_tokens=True)
        samples.append({
            "pr_id": int(gen_test.iloc[i]["pr_id"]),
            "input": inp[:100],
            "reference": ref,
            "generated": gen,
        })

    df_samples = pd.DataFrame(samples)
    df_samples.to_csv(f"{OUTPUT_DIR}/review_generation_samples.csv",
                      index=False, encoding="utf-8-sig")
    print(f"  生成样例已保存: {OUTPUT_DIR}/review_generation_samples.csv")

    # BLEU
    refs = [s["reference"] for s in samples]
    gens = [s["generated"] for s in samples]
    bleu_score = compute_bleu(gens, refs)
    print(f"  BLEU: {bleu_score:.4f}")
    rouge_score = 0

    # BLEU / ROUGE 评估（不用 evaluate 库，手动计算）
    try:
        refs = [s["reference"].split() for s in samples if s["generated"]]
        gens = [s["generated"].split() for s in samples if s["generated"]]
        if refs and gens:
            # 简单 BLEU (1-gram precision)
            matches = sum(1 for r, g in zip(refs, gens) for w in g if w in r)
            total = sum(len(g) for g in gens)
            bleu_score = matches / max(total, 1)

            # 简单 ROUGE-L (最长公共子序列近似)
            def lcs(x, y):
                m, n = len(x), len(y)
                dp = [[0]*(n+1) for _ in range(m+1)]
                for i in range(m):
                    for j in range(n):
                        if x[i] == y[j]:
                            dp[i+1][j+1] = dp[i][j] + 1
                        else:
                            dp[i+1][j+1] = max(dp[i][j+1], dp[i+1][j])
                return dp[m][n]
            lcs_scores = [lcs(r, g) / max(len(r), 1) for r, g in zip(refs, gens)]
            rouge_score = sum(lcs_scores) / len(lcs_scores) if lcs_scores else 0

            print(f"  BLEU (1-gram):  {bleu_score:.4f}")
            print(f"  ROUGE-L (approx): {rouge_score:.4f}")
        else:
            bleu_score, rouge_score = 0, 0
    except Exception as e:
        print(f"  评估失败: {e}")
        bleu_score, rouge_score = 0, 0

    return samples, bleu_score, rouge_score


# ============================================================
# 5. 可视化 & 对比
# ============================================================
def visualize(mp_results, y_true, y_pred, y_prob, gen_samples):
    print("\n" + "=" * 60)
    print("步骤五：可视化 & 对比分析")
    print("=" * 60)

    # 5.1 混淆矩阵
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Non-Merge", "Merge"]).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("CodeBERT Merge Prediction 混淆矩阵")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] confusion_matrix.png")

    # 5.2 ROC
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(7, 5))
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ax.plot(fpr, tpr, lw=2, label=f"CodeBERT (AUC={mp_results['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--")
    ax.legend(); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("CodeBERT ROC Curve")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] roc_curve.png")

    # 5.3 与实验二对比
    # 实验二结果硬编码（或从文件读取）
    exp2_results = {"SVM":  {"accuracy": 0.5245, "f1": 0.6538, "roc_auc": 0.5874},
                    "Random Forest": {"accuracy": 0.6226, "f1": 0.6377, "roc_auc": 0.6671}}

    fig, ax = plt.subplots(figsize=(10, 6))
    models = ["SVM", "Random Forest", "CodeBERT"]
    metrics_name = ["accuracy", "f1", "roc_auc"]
    colors = ["#ff6b6b", "#f59f00", "#339af0"]
    x = np.arange(len(metrics_name)); w = 0.25
    for i, (name, c) in enumerate(zip(models, colors)):
        vals = []
        if name == "CodeBERT":
            vals = [mp_results[m] for m in metrics_name]
        else:
            vals = [exp2_results[name][m] for m in metrics_name]
        ax.bar(x + i*w, vals, w, label=name, color=c, alpha=0.8)
    ax.set_xticks(x + w); ax.set_xticklabels(["Accuracy", "F1", "ROC-AUC"])
    ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("实验二 vs 实验三 模型性能对比")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] model_comparison.png")


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 60)
    print("实验三：基于深度学习的人类编写代码的代码审查")
    print("=" * 60)

    tic = time.time()

    # 1. 数据
    train_mp, val_mp, test_mp, df_gen = load_data()

    # 2. 任务一：Merge Prediction
    mp_results, y_true, y_pred, y_prob = train_merge_prediction(train_mp, val_mp, test_mp)

    # 3. 任务二：Review Comment Generation
    gen_samples, bleu, rouge = train_review_generation(df_gen)

    # 4. 可视化
    visualize(mp_results, y_true, y_pred, y_prob, gen_samples)

    # 汇总
    print("\n" + "=" * 60)
    print("实验结果汇总")
    print("=" * 60)
    print(f"  Merge Prediction:")
    for k, v in mp_results.items():
        if k != "time":
            print(f"    {k}: {v:.4f}")
    if bleu is not None:
        print(f"  Review Comment Generation:")
        print(f"    BLEU:  {bleu:.4f}")
        print(f"    ROUGE: {rouge:.4f}")
    print(f"\n总耗时: {time.time()-tic:.0f}s ({time.time()-tic:.0f}s)")

    print("\n" + "=" * 60)
    print("✅ 实验三完成！")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
