# 实验四：基于大语言模型的人类编写代码的代码审查

## 项目结构

```
2023112265-Experiment4/
├── README.md                       # 项目说明
├── .gitignore
├── src/
│   ├── experiment4.py              # 主实验脚本（qwen-max / qwen-turbo）
│   ├── experiment3.py              # CodeBERT 对比实验（实验三）
│   └── experiment3_code2vec.py     # Code2Vec 对比实验（实验三）
├── results/
│   └── figures/
│       ├── full_comparison.png     # 实验结果对比图
│       └── prompt_context_comparison.png  # Prompt/上下文对比图
└── report/
    └── 2023111265-Lab4-Report.pdf  # 实验报告 PDF
```

## 运行环境

- Python 3.10+
- openai SDK（阿里云通义千问兼容模式）
- pandas, numpy, matplotlib, scikit-learn

## 运行说明

```bash
python src/experiment4.py
```

## 实验结果（Merge Prediction）

| Prompt类型 | Acc | F1 |
|-----------|-----|-----|
| Zero-shot | 0.800 | 0.818 |
| Few-shot | 0.733 | 0.724 |
| Chain-of-thought | 0.650 | 0.618 |
| Role-based | 0.550 | 0.509 |

| 上下文类型 | Acc | F1 |
|-----------|-----|-----|
| diff+pr | 0.800 | 0.818 |
| diff+commit | 0.750 | 0.789 |
| full | 0.733 | 0.771 |
| diff_only | 0.700 | 0.719 |
