# -*- coding: utf-8 -*-
"""
实验三补充：Code2Vec 代码表示学习 + CodeBERT/Code2Vec 对比

实现：
  1. 用 tree-sitter 解析代码 → 提取 AST 路径
  2. Code2Vec 模型：路径嵌入 + 注意力聚合 → 代码向量
  3. Merge Prediction 分类
  4. Code2Vec vs CodeBERT 性能对比
"""

import os, sys, json, time, warnings, re
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import urllib3
urllib3.disable_warnings()

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# tree-sitter
import tree_sitter_go as tsgo
from tree_sitter import Language, Parser

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

DATA_CSV  = "D:/大三下/softwaresummer/lab1/output/pr_data_all.csv"
DATA_JSON = "D:/大三下/softwaresummer/lab1/output/pr_data_all.json"
OUTPUT_DIR = "D:/大三下/softwaresummer/lab1/exp3_output"
os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/code2vec", exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")

# ============================================================
# 1. AST 路径提取（tree-sitter + Go grammar）
# ============================================================
GO_LANGUAGE = Language(tsgo.language())
PARSER = Parser(GO_LANGUAGE)

# 为避免空 diff 导致解析失败，定义允许的 node type 集合
CONTEXT_NODE_TYPES = {
    "program", "source_file", "function_declaration", "method_declaration",
    "block", "call_expression", "expression_statement", "identifier",
    "selector_expression", "argument_list", "parameter_list",
    "variable_declaration", "short_var_declaration", "assignment_statement",
    "if_statement", "for_statement", "return_statement",
    "binary_expression", "unary_expression", "type_identifier",
    "field_identifier", "package_identifier", "import_spec",
    "interpreted_string_literal", "comment", "ERROR",
}

def extract_code_from_diff(diff_text, max_chars=2000):
    """从 diff 中提取新增/修改的代码行（+ 开头的行）"""
    lines = diff_text.split("\n")
    code_lines = []
    for line in lines:
        if line.startswith("+") and not line.startswith("+++"):
            code_lines.append(line[1:])  # 去掉 '+'
    code = "\n".join(code_lines)
    # 只取前 max_chars 字符
    return code[:max_chars]


def get_leaf_nodes(node):
    """获取 AST 的所有叶节点（没有子节点的命名节点）"""
    leaves = []
    if len(node.children) == 0:
        if node.type not in ("comment", "ERROR"):
            leaves.append(node)
    else:
        # 有些节点虽然有子节点但本身也是命名节点且有值
        has_named_child = any(c.is_named for c in node.children)
        if not has_named_child and node.type not in ("comment", "ERROR"):
            leaves.append(node)
        for child in node.children:
            leaves.extend(get_leaf_nodes(child))
    return leaves


def get_path_between(node, start, end, path=None):
    """获取两个节点之间的路径（从 start 到 LCA 再到 end）"""
    if path is None:
        path = []
    if node is None:
        return None
    if node == start or node == end:
        found = [(node, "up")]
        return found
    path.append(node)
    for child in node.children:
        result = get_path_between(child, start, end, path)
        if result is not None:
            return result
    path.pop()
    return None


def find_lca_and_path(root, n1, n2):
    """找两个叶子节点的 LCA 并构建路径序列"""
    path1 = []
    path2 = []

    def find_path(node, target, path):
        if node is None:
            return False
        path.append(node)
        if node == target:
            return True
        for child in node.children:
            if find_path(child, target, path):
                return True
        path.pop()
        return False

    if not find_path(root, n1, path1) or not find_path(root, n2, path2):
        return None

    # 找 LCA
    i = 0
    while i < len(path1) and i < len(path2) and path1[i] == path2[i]:
        i += 1
    lca_idx = i - 1

    if lca_idx < 0:
        return None

    # 构建路径：n1 → LCA (up)  + LCA → n2 (down)
    up_path = path1[lca_idx:path1.index(n1)+1]
    down_path = path2[lca_idx+1:path2.index(n2)+1]

    # 路径表示为 node type 的序列
    path_types = [n.type for n in up_path] + [n.type for n in down_path]

    # 获取叶子节点的文本值
    start_text = n1.text.decode('utf-8', errors='replace')[:20] if n1.text else ""
    end_text = n2.text.decode('utf-8', errors='replace')[:20] if n2.text else ""

    return (start_text, path_types, end_text)


def extract_ast_paths(code, max_paths=200):
    """从代码中提取 AST 路径（Code2Vec 风格）"""
    if not code.strip():
        return []

    try:
        tree = PARSER.parse(code.encode('utf-8'))
        root = tree.root_node
    except Exception:
        return []

    leaves = get_leaf_nodes(root)
    if len(leaves) < 2:
        return []

    # 随机采样路径对（最多 max_paths）
    import random
    paths = []
    n_leaves = len(leaves)

    # 如果叶子太多，只采样一部分
    if n_leaves > 30:
        indices = list(range(n_leaves))
        random.shuffle(indices)
        selected = [leaves[i] for i in indices[:25]]
    else:
        selected = leaves

    for i in range(len(selected)):
        for j in range(i+1, len(selected)):
            result = find_lca_and_path(root, selected[i], selected[j])
            if result is not None and result[0] and result[2]:
                paths.append(result)
                if len(paths) >= max_paths:
                    break
        if len(paths) >= max_paths:
            break

    return paths


# ============================================================
# 2. 数据加载 & 路径提取
# ============================================================
def load_code2vec_data():
    """加载数据，为每个 PR 提取 AST 路径"""
    print("\n" + "=" * 60)
    print("步骤一：加载数据并提取 AST 路径")
    print("=" * 60)

    df = pd.read_csv(DATA_CSV)
    df_h = df[df['is_ai_generated'] == 0].reset_index(drop=True)
    print(f"  人类代码: {len(df_h)} 条")

    with open(DATA_JSON, "r", encoding="utf-8") as f:
        raw = json.load(f)
    diff_map = {}
    for r in raw:
        diff_map[r.get("pr_id")] = r.get("diff_text", "")

    records = []
    n_skipped = 0
    t0 = time.time()

    for idx, (_, row) in enumerate(df_h.iterrows()):
        pr_id = row["pr_id"]
        diff = diff_map.get(pr_id, "")
        code = extract_code_from_diff(diff)

        paths = extract_ast_paths(code)
        if len(paths) < 5:  # 路径太少就跳过
            n_skipped += 1
            continue

        records.append({
            "pr_id": pr_id,
            "paths": paths,
            "label": int(row["merged"]),
            "n_paths": len(paths),
        })

        if (idx + 1) % 200 == 0:
            elapsed = time.time() - t0
            rate = (idx + 1) / elapsed
            print(f"  [{idx+1}/{len(df_h)}] 提取完成, 跳过={n_skipped}, {rate:.1f}条/s")

    print(f"\n  总计: {len(records)} 条 PR 有有效 AST 路径, 跳过={n_skipped}")
    merge_rate = sum(r["label"] for r in records) / len(records)
    print(f"  合并率: {merge_rate:.2f}")
    print(f"  平均路径数/PR: {np.mean([r['n_paths'] for r in records]):.0f}")

    return records


def build_vocab(records, min_token_freq=2):
    """构建 token 和 path node type 的词汇表"""
    token_counter = {}
    path_type_counter = {}

    for r in records:
        for start, path_types, end in r["paths"]:
            if start:
                token_counter[start] = token_counter.get(start, 0) + 1
            if end:
                token_counter[end] = token_counter.get(end, 0) + 1
            for pt in path_types:
                path_type_counter[pt] = path_type_counter.get(pt, 0) + 1

    # Token 词汇表
    token_vocab = {"<PAD>": 0, "<UNK>": 1}
    for tok, freq in token_counter.items():
        if freq >= min_token_freq:
            token_vocab[tok] = len(token_vocab)

    # Path type 词汇表
    path_vocab = {"<PAD>": 0, "<UNK>": 1}
    for pt, freq in path_type_counter.items():
        if freq >= min_token_freq:
            path_vocab[pt] = len(path_vocab)

    print(f"\n  Token 词汇表: {len(token_vocab)}")
    print(f"  Path type 词汇表: {len(path_vocab)}")

    return token_vocab, path_vocab


def encode_paths(records, token_vocab, path_vocab, max_path_len=10):
    """将路径编码为索引序列"""
    UNK_TOKEN = token_vocab.get("<UNK>", 1)
    PAD_TOKEN = token_vocab.get("<PAD>", 0)
    UNK_PATH = path_vocab.get("<UNK>", 1)
    PAD_PATH = path_vocab.get("<PAD>", 0)

    encoded = []
    for r in records:
        path_data = []
        for start, path_types, end in r["paths"]:
            # 编码 start/end token
            start_id = token_vocab.get(start, UNK_TOKEN)
            end_id = token_vocab.get(end, UNK_TOKEN)

            # 编码 path node types（截断/填充到固定长度）
            path_ids = [path_vocab.get(pt, UNK_PATH) for pt in path_types]
            if len(path_ids) > max_path_len:
                path_ids = path_ids[:max_path_len]
            else:
                path_ids = path_ids + [PAD_PATH] * (max_path_len - len(path_ids))

            path_data.append((start_id, path_ids, end_id))

        encoded.append({
            "pr_id": r["pr_id"],
            "paths": path_data,
            "n_paths": len(path_data),
            "label": r["label"],
        })

    return encoded


# ============================================================
# 3. Code2Vec 模型
# ============================================================
class Code2VecModel(nn.Module):
    """
    Code2Vec: AST 路径嵌入 + 注意力聚合 → 代码向量 → 分类

    对每条 AST 路径 (start_token, path_nodes, end_token):
      - start_emb = Embed(start_token)
      - path_emb = BiLSTM(path_nodes) → last_hidden
      - end_emb = Embed(end_token)
      - path_repr = [start_emb; path_emb; end_emb]

    注意力聚合所有路径 → code_vector → classifier
    """
    def __init__(self, token_vocab_size, path_vocab_size,
                 embed_dim=128, path_encoding_dim=64, max_path_len=10):
        super().__init__()
        self.token_embedding = nn.Embedding(token_vocab_size, embed_dim, padding_idx=0)
        self.path_embedding = nn.Embedding(path_vocab_size, path_encoding_dim, padding_idx=0)

        # 路径序列编码 (BiLSTM over path node types)
        self.path_lstm = nn.LSTM(
            input_size=path_encoding_dim,
            hidden_size=path_encoding_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        # 路径表示维度 = start_emb + path_lstm_out + end_emb
        self.path_repr_dim = embed_dim * 2 + path_encoding_dim

        # 注意力
        self.attention = nn.Linear(self.path_repr_dim, 1)

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(self.path_repr_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, start_ids, path_seq, end_ids, mask=None):
        """
        start_ids: (batch, n_paths) — 起始 token 索引
        path_seq:  (batch, n_paths, max_path_len) — 路径节点类型索引序列
        end_ids:   (batch, n_paths) — 结束 token 索引
        mask:      (batch, n_paths) — 哪些路径是有效的 (1=有效, 0=padding)
        """
        batch_size, n_paths = start_ids.shape

        # 嵌入
        start_emb = self.token_embedding(start_ids)  # (B, N, D)
        end_emb = self.token_embedding(end_ids)      # (B, N, D)

        # 路径编码 (BiLSTM)
        path_emb = self.path_embedding(path_seq)      # (B, N, L, Pd)
        B, N, L, Pd = path_emb.shape
        path_emb_flat = path_emb.view(B * N, L, Pd)   # (B*N, L, Pd)
        path_lstm_out, _ = self.path_lstm(path_emb_flat)  # (B*N, L, Pd)
        path_vec = path_lstm_out[:, -1, :]              # (B*N, Pd) — 取最后时间步
        path_vec = path_vec.view(batch_size, n_paths, -1)  # (B, N, Pd)

        # 拼接路径表示
        path_repr = torch.cat([start_emb, path_vec, end_emb], dim=-1)  # (B, N, D+D+Pd)

        # 注意力
        if mask is None:
            mask = torch.ones(batch_size, n_paths, device=start_ids.device)

        attn_scores = self.attention(path_repr).squeeze(-1)  # (B, N)
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)        # (B, N)

        # 加权聚合
        code_vector = torch.sum(attn_weights.unsqueeze(-1) * path_repr, dim=1)  # (B, D+D+Pd)

        # 分类
        logits = self.classifier(code_vector)  # (B, 2)

        return logits, attn_weights


# ============================================================
# 4. 数据集 & 训练
# ============================================================
class Code2VecDataset(Dataset):
    def __init__(self, encoded_records, max_paths_per_pr=100):
        self.records = encoded_records
        self.max_paths = max_paths_per_pr

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        paths = r["paths"]
        n = min(len(paths), self.max_paths)

        # 采样 or 截断
        if len(paths) > self.max_paths:
            import random
            paths = random.sample(paths, self.max_paths)

        start_ids = [p[0] for p in paths]
        path_seqs = [p[1] for p in paths]
        end_ids = [p[2] for p in paths]

        return {
            "start_ids": torch.tensor(start_ids, dtype=torch.long),
            "path_seqs": torch.tensor(path_seqs, dtype=torch.long),
            "end_ids": torch.tensor(end_ids, dtype=torch.long),
            "label": torch.tensor(r["label"], dtype=torch.long),
            "n_paths": n,
        }


def collate_fn(batch):
    """动态 padding 到 batch 内最大路径数"""
    max_paths = max(b["n_paths"] for b in batch)
    max_path_len = batch[0]["path_seqs"].shape[1]

    start_ids = []
    path_seqs = []
    end_ids = []
    labels = []
    masks = []

    for b in batch:
        n = b["n_paths"]
        pad = max_paths - n
        start_ids.append(
            F.pad(b["start_ids"], (0, pad), value=0))
        path_seqs.append(
            F.pad(b["path_seqs"], (0, 0, 0, pad), value=0))
        end_ids.append(
            F.pad(b["end_ids"], (0, pad), value=0))
        labels.append(b["label"])

        mask = torch.ones(max_paths)
        mask[n:] = 0
        masks.append(mask)

    return {
        "start_ids": torch.stack(start_ids),
        "path_seqs": torch.stack(path_seqs),
        "end_ids": torch.stack(end_ids),
        "label": torch.tensor(labels, dtype=torch.long),
        "mask": torch.stack(masks),
    }


def train_code2vec(train_data, val_data, test_data, token_vocab_size=None, path_vocab_size=None):
    """训练 Code2Vec 模型"""
    print("\n" + "=" * 60)
    print("步骤四：训练 Code2Vec Merge Prediction")
    print("=" * 60)

    train_ds = Code2VecDataset(train_data)
    val_ds = Code2VecDataset(val_data)
    test_ds = Code2VecDataset(test_data)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=32, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=32, collate_fn=collate_fn)

    # 从训练数据推断词汇表大小
    if token_vocab_size is None:
        all_ids = []
        for r in train_data:
            for s, _, e in r["paths"]:
                all_ids.append(s)
                all_ids.append(e)
        token_vocab_size = max(all_ids) + 2 if all_ids else 100

    if path_vocab_size is None:
        all_pids = []
        for r in train_data:
            for _, pseq, _ in r["paths"]:
                all_pids.extend(pseq)
        path_vocab_size = max(all_pids) + 2 if all_pids else 50

    model = Code2VecModel(
        token_vocab_size=token_vocab_size,
        path_vocab_size=path_vocab_size,
    ).to(DEVICE)

    print(f"  Token 词汇表: {token_vocab_size}")
    print(f"  Path 词汇表: {path_vocab_size}")
    print(f"  模型参数量: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    # 类别权重
    labels = [r["label"] for r in train_data]
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    pos_weight = n_neg / max(n_pos, 1)
    weight = torch.tensor([1.0, pos_weight], dtype=torch.float).to(DEVICE)
    print(f"  类别权重 (neg/pos): {1.0:.2f} / {pos_weight:.2f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=3, factor=0.5)

    best_f1 = 0
    n_epochs = 20
    patience = 5
    no_improve = 0

    for epoch in range(n_epochs):
        # 训练
        model.train()
        train_loss = 0
        for batch in train_loader:
            start_ids = batch["start_ids"].to(DEVICE)
            path_seqs = batch["path_seqs"].to(DEVICE)
            end_ids = batch["end_ids"].to(DEVICE)
            labels = batch["label"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)

            optimizer.zero_grad()
            logits, _ = model(start_ids, path_seqs, end_ids, mask)
            loss = F.cross_entropy(logits, labels, weight=weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        # 验证
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                start_ids = batch["start_ids"].to(DEVICE)
                path_seqs = batch["path_seqs"].to(DEVICE)
                end_ids = batch["end_ids"].to(DEVICE)
                labels = batch["label"].to(DEVICE)
                mask = batch["mask"].to(DEVICE)

                logits, _ = model(start_ids, path_seqs, end_ids, mask)
                preds = logits.argmax(dim=-1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, zero_division=0)

        scheduler.step(val_f1)

        if val_f1 > best_f1:
            best_f1 = val_f1
            no_improve = 0
            torch.save(model.state_dict(), f"{OUTPUT_DIR}/code2vec/best_model.pt")
        else:
            no_improve += 1

        print(f"  Epoch {epoch+1:2d}/{n_epochs} | Loss={train_loss/len(train_loader):.4f} | "
              f"Val Acc={val_acc:.3f} F1={val_f1:.3f} {'*' if val_f1 >= best_f1 else ''}")

        if no_improve >= patience:
            print(f"  早停 (patience={patience})")
            break

    # 加载最佳模型 → 测试
    model.load_state_dict(torch.load(f"{OUTPUT_DIR}/code2vec/best_model.pt"))
    model.eval()

    test_preds, test_probs, test_labels = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            start_ids = batch["start_ids"].to(DEVICE)
            path_seqs = batch["path_seqs"].to(DEVICE)
            end_ids = batch["end_ids"].to(DEVICE)
            labels = batch["label"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)

            logits, _ = model(start_ids, path_seqs, end_ids, mask)
            probs = F.softmax(logits, dim=-1)[:, 1]
            preds = logits.argmax(dim=-1)

            test_preds.extend(preds.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())

    results = {
        "accuracy": accuracy_score(test_labels, test_preds),
        "precision": precision_score(test_labels, test_preds, zero_division=0),
        "recall": recall_score(test_labels, test_preds, zero_division=0),
        "f1": f1_score(test_labels, test_preds, zero_division=0),
    }

    print(f"\n  Code2Vec 测试结果:")
    for k, v in results.items():
        print(f"    {k}: {v:.4f}")

    return results, test_labels, test_preds, test_probs


# ============================================================
# 5. CodeBERT 对比（快速评估）
# ============================================================
def evaluate_codebert_on_test(test_df):
    """如果已有训练好的 CodeBERT 模型，直接加载评估"""
    model_dir = f"{OUTPUT_DIR}/codebert_mp_final"
    if not os.path.exists(model_dir):
        print("\n  [SKIP] 未找到 CodeBERT 模型，跳过对比")
        return None, None, None, None

    print("\n" + "=" * 60)
    print("步骤五：CodeBERT 对比评估")
    print("=" * 60)

    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from torch.utils.data import DataLoader

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=2).to(DEVICE)

    # 构造测试文本
    test_texts = []
    for _, row in test_df.iterrows():
        text = f"PR: {row['title']}\n"
        if str(row.get('body', '')):
            text += f"Desc: {str(row['body'])[:200]}\n"
        text += f"Files: {row['changed_file_count']}, Add: {row['additions']}, Del: {row['deletions']}"
        test_texts.append(text)

    test_labels = test_df["label"].tolist()

    # 编码
    encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=512, return_tensors="pt")
    dataset = torch.utils.data.TensorDataset(
        encodings["input_ids"],
        encodings["attention_mask"],
        torch.tensor(test_labels),
    )
    loader = DataLoader(dataset, batch_size=16)

    model.eval()
    all_preds, all_probs = [], []
    with torch.no_grad():
        for input_ids, attention_mask, _ in loader:
            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1)[:, 1]
            preds = logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    results = {
        "accuracy": accuracy_score(test_labels, all_preds),
        "precision": precision_score(test_labels, all_preds, zero_division=0),
        "recall": recall_score(test_labels, all_preds, zero_division=0),
        "f1": f1_score(test_labels, all_preds, zero_division=0),
    }

    print(f"  CodeBERT 测试结果:")
    for k, v in results.items():
        print(f"    {k}: {v:.4f}")

    return results, test_labels, all_preds, all_probs


# ============================================================
# 6. 可视化对比
# ============================================================
def visualize_comparison(c2v_results, cb_results):
    """Code2Vec vs CodeBERT 对比图"""
    print("\n" + "=" * 60)
    print("步骤六：模型性能对比")
    print("=" * 60)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    metrics = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(metrics))
    w = 0.35

    for ax in axes:
        ax.set_ylim(0, 1.1)

    # 柱状图
    c2v_vals = [c2v_results[m] for m in metrics]
    cb_vals = [cb_results[m] for m in metrics] if cb_results else [0] * 4

    axes[0].bar(x - w/2, c2v_vals, w, label="Code2Vec", color="#7950f2", alpha=0.8)
    axes[0].bar(x + w/2, cb_vals, w, label="CodeBERT", color="#339af0", alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Acc", "Prec", "Recall", "F1"])
    axes[0].set_title("Code2Vec vs CodeBERT")
    axes[0].legend()

    # 差值图
    if cb_results:
        diff = {m: c2v_results[m] - cb_results.get(m, 0) for m in metrics}
        colors = ["#e03131" if diff[m] < 0 else "#2f9e44" for m in metrics]
        axes[1].bar(metrics, [diff[m] for m in metrics], color=colors, alpha=0.8)
        axes[1].axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
        axes[1].set_title("Code2Vec - CodeBERT 差值")
        axes[1].set_ylabel("差值")

    # 总结文本
    text = f"Code2Vec: F1={c2v_results['f1']:.3f}, Acc={c2v_results['accuracy']:.3f}\n"
    if cb_results:
        text += f"CodeBERT: F1={cb_results['f1']:.3f}, Acc={cb_results['accuracy']:.3f}\n"
        better = "CodeBERT" if cb_results['f1'] > c2v_results['f1'] else "Code2Vec"
        text += f"\n{better} F1 更高"

    axes[2].text(0.5, 0.5, text, ha="center", va="center", fontsize=13,
                 transform=axes[2].transAxes, bbox=dict(boxstyle="round", facecolor="lightgray"))
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/figures/code2vec_vs_codebert.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] code2vec_vs_codebert.png")

    # 额外：混淆矩阵
    # (已由主 experiment3.py 生成，这里只看对比)


# ============================================================
# 7. 主流程
# ============================================================
def main():
    print("=" * 60)
    print("实验三 Code2Vec 补充：代码表示学习与模型对比")
    print("=" * 60)
    tic = time.time()

    # 1. 提取 AST 路径
    records = load_code2vec_data()
    if len(records) < 50:
        print(f"\n[ERROR] AST 路径提取结果太少 ({len(records)} 条)，请检查 tree-sitter 解析")
        return

    # 2. 构建词汇表
    token_vocab, path_vocab = build_vocab(records)

    # 3. 编码路径
    encoded = encode_paths(records, token_vocab, path_vocab)

    # 4. 划分数据集
    labels = [r["label"] for r in encoded]
    train_idx, tmp_idx = train_test_split(
        range(len(encoded)), test_size=0.3, random_state=42, stratify=labels)
    val_idx, test_idx = train_test_split(
        tmp_idx, test_size=2/3, random_state=42,
        stratify=[labels[i] for i in tmp_idx])

    train_data = [encoded[i] for i in train_idx]
    val_data   = [encoded[i] for i in val_idx]
    test_data  = [encoded[i] for i in test_idx]

    print(f"\n  训练集: {len(train_data)} (Merge率 {sum(r['label'] for r in train_data)/len(train_data):.2f})")
    print(f"  验证集: {len(val_data)} (Merge率 {sum(r['label'] for r in val_data)/len(val_data):.2f})")
    print(f"  测试集: {len(test_data)} (Merge率 {sum(r['label'] for r in test_data)/len(test_data):.2f})")

    # 5. 训练 Code2Vec
    c2v_results, c2v_yt, c2v_yp, c2v_prob = train_code2vec(
        train_data, val_data, test_data,
        token_vocab_size=len(token_vocab),
        path_vocab_size=len(path_vocab),
    )

    # 6. CodeBERT 对比
    # 加载主 experiment3 划分的 test set 做对比
    df = pd.read_csv(DATA_CSV)
    df_h = df[df['is_ai_generated'] == 0].reset_index(drop=True)
    # 取 test_data 对应的原始行（加 label 列）
    test_pr_ids = set(r["pr_id"] for r in test_data)
    test_df = df_h[df_h["pr_id"].isin(test_pr_ids)].copy()
    test_df["label"] = test_df["merged"]

    cb_results, cb_yt, cb_yp, cb_prob = evaluate_codebert_on_test(test_df)

    # 7. 可视化对比
    if cb_results:
        visualize_comparison(c2v_results, cb_results)
    else:
        print("[SKIP] 无 CodeBERT 模型，跳过对比可视化")

    # 汇总
    print("\n" + "=" * 60)
    print("Code2Vec 实验结果汇总")
    print("=" * 60)
    print("  Code2Vec Merge Prediction:")
    for k, v in c2v_results.items():
        print(f"    {k}: {v:.4f}")
    if cb_results:
        print("  CodeBERT Merge Prediction:")
        for k, v in cb_results.items():
            print(f"    {k}: {v:.4f}")

    print(f"\n总耗时: {time.time()-tic:.0f}s")
    print(f"\n输出目录: {OUTPUT_DIR}")
    print("✅ Code2Vec 实验完成！")


if __name__ == "__main__":
    main()
