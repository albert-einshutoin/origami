# ORIGAMI — Concept Update v0.3

2026-12-10

## 0. 本資料の位置付け

本資料はORIGAMI Concept v0.1およびv0.2に対する追加研究構想である。

今回、Rhine AI LabのBasil-1Bを参考技術として追加する。

既存のSemantic Compression、Geometric Compression、Structural Folding、Stochastic Computing、Progressive Neural Codec、Adaptive Computation、Personalized Adaptive Optimization、Formal Verification、Capability Recovery、Learnable Architecture等の研究方針は維持する。

### Additional References

- Basil-1B
  https://basil.rhinelab.ai/
- Basil Model Collection
  https://huggingface.co/collections/Rhine-AI/basil
- Basil Inference Implementation
  https://github.com/Rhine-AI-Lab/basil
- Temporal Self-Distillation
  https://arxiv.org/abs/2609.15177
- Guided Denoiser Self-Distillation
  https://arxiv.org/abs/2605.29398

公式GitHub READMEおよび推論実装の一部、TSD論文のAbstractから得られた情報を基礎とする。Basil公式サイトおよびHugging Faceモデルカードの全文、ライセンス、学習実装の全体は追加確認が必要である。

## 1. Vision Update

ORIGAMIの最適化対象に、生成アルゴリズムと生成順序を追加する。

従来の最適化対象：

- Weight
- Architecture
- Computation
- Memory
- Learning
- Hardware

追加する最適化対象：

- Generation Paradigm
- Token Generation Order
- Parallel Token Generation
- Recurrent State Reuse
- Refinement Schedule
- Cross-Compute Distillation

LLMを自己回帰型Transformerとして固定的に扱わない。

自己回帰生成、ブロック拡散、非自己回帰型Decision Model、反復型潜在推論、決定論的処理を比較し、用途とハードウェアに応じて効率的な実行方式を選択する。

ただし、すべての生成方式を同一モデルの重みで実行できるとは仮定しない。

## 2. R17 — Adaptive Generation Architecture

### Background

Basil-1Bは、Looped TransformerとUniform-State Block Diffusionを組み合わせた1B規模の言語モデルである。

32トークンのブロックを単位として生成し、各ブロック内で反復的な予測とトークン確定を行う。

開発元はH200 GPU上で、複数トークンの並列確定と自己投機的デコードによる高速化を報告している。

### Research Hypothesis

用途に応じて逐次生成・並列生成・非自己回帰型の判断処理を使い分けることで、重みの圧縮だけでは得られない推論効率の改善が可能になるかもしれない。

### Generation Paradigms

| Paradigm | Target |
|---|---|
| Autoregressive | 一般的な自然言語生成 |
| Block Diffusion | 並列的な文章・コード生成 |
| Non-Autoregressive Decision | 分類・抽出・ツール選択 |
| Recurrent Latent Computation | 内部状態の反復的な精密化 |
| Deterministic Execution | 数値計算・制約検証・定型処理 |

### Optimization Variables

- Block Size
- Parallel Commit Count
- Denoising Steps
- Commit Order
- Confidence Threshold
- Verification Budget
- Recurrent Depth
- Refinement Policy

### Constraints

Diffusionによる高速化は並列演算能力に依存する可能性がある。

小型CPUで逐次生成方式より有利であることは未確認である。

既存の自己回帰モデルを追加学習なしでDiffusionモデルへ変換できるとは仮定しない。

初期段階では、独立した生成アーキテクチャとして比較評価する。

## 3. R18 — Cross-Compute Self-Distillation

### Background

BasilのTemporal Self-Distillationでは、拡散過程の後半で得られる予測を初期段階へ蒸留し、より少ない計算で適切なトークンを確定できるよう学習する。

Nanbeige4.3のOn-Policy Distillationとは異なり、同一モデルの異なる計算段階を教師・生徒として利用する点に特徴がある。

### Research Hypothesis

同一モデルの高計算量構成を教師、低計算量構成を生徒として扱うことで、モデルの重みを増やさず、低計算量構成の品質を改善できる可能性がある。

### Candidate Teacher–Student Configurations

| Teacher | Student |
|---|---|
| 多い反復回数 | 少ない反復回数 |
| 高精度演算 | 低精度演算 |
| 大きい内部次元 | 小さい内部次元 |
| 広いFFN | 狭いFFN |
| 長いコンテキスト | 縮約コンテキスト |
| 完全な計算経路 | 部分的な計算経路 |
| 多い拡散ステップ | 少ない拡散ステップ |

これらはORIGAMI独自の応用仮説であり、Basilで実証済みの機能ではない。

### Training Policy

- 高計算量構成の出力を教師信号とする。
- 低計算量構成が実際に生成する状態を収集する。
- 能力差が大きい領域へ学習予算を配分する。
- 教師側の予測を固定または適切に安定化する。
- 各計算量構成の品質を独立して評価する。
- 蒸留後も高計算量構成の品質が維持されていることを確認する。

### Relationship to R11

R11 Adaptive Capability Recoveryでは、主に圧縮前後または異なる規模のモデル間で能力を移転する。

R18では、同一モデル内の異なる計算経路・精度・反復回数・内部次元間で能力を移転する。

両者を組み合わせ、圧縮モデルの能力回復と推論計算量の削減を研究する。

## 4. R19 — Recurrent State Compression & Reuse

### Background

BasilではLoophole Self-Conditioningによって、前回の拡散ステップの内部状態を後続ステップへ引き継ぐ。

ORIGAMIでは、反復計算における状態の再利用と圧縮を独立した研究対象にする。

### Research Targets

- Hidden State Reuse
- Latent State Cache
- Low-Rank State Representation
- Residual State Encoding
- Temporal State Compression
- State Validity
- Incremental Computation

### Research Hypothesis

反復間で共有可能な内部情報を抽出し、差分だけを処理できれば、重複計算とメモリ転送を削減できる可能性がある。

### Constraints

以前の内部状態が後続計算に対して有効であることを検証する。

モデル構成、入力、Attentionの範囲、演算精度が変更された場合にはキャッシュの無効化や状態の再計算が必要になる可能性がある。

Hidden State、KV Cache、長期記憶、モデル重みを混同しない。

状態の保持によるメモリ増加も計測し、再利用の利益を上回る場合は採用しない。

## 5. R20 — Task-Aware Structural Merging

### Background

Basilの公開READMEでは、数学・コード・STEMのドメイン別RLモデルをTask-Singular-Vector Mergingによって統合している。

これはORIGAMIのStructural FoldingやAdaptive Weight Memoryと関連する。

### Research Hypothesis

タスク別モデルまたはAdapterの重み差分を共通基底と固有成分へ分解し、機能的に必要な差分だけを保持することで、複数タスクの能力を低い記憶容量で統合できる可能性がある。

### Research Targets

- Task Vector
- Low-Rank Adapter
- Shared Basis Extraction
- Orthogonal Subspace
- Singular Vector Selection
- Interference Measurement
- Task-Specific Residual
- Progressive Adapter Loading

### Experimental Baselines

- 独立したタスク別モデル
- 共通モデル＋独立したLoRA
- 単純なWeight Averaging
- Task Vector Merging
- SVDによる共有基底
- ORIGAMIの機能的評価を用いたFolding

異なるモデルアーキテクチャの重みを無条件に統合できるとは仮定しない。

重み統合によってタスク間の干渉が発生しないかを検証する。

## 6. R21 — Resource-Efficient Training

### Background

Basil-1Bは約89Bトークンと約1,900 GPU時間でゼロから学習されたと報告されている。

ただし、これは個人の一般的なPCで再現可能な学習コストではない。

ORIGAMIでは、学習データ量を単純に増やすのではなく、限られた学習予算から最大限の効果を得る研究に活用する。

### Research Targets

- Capability-Aware Data Selection
- Verified Reasoning Trajectories
- Concise Reasoning Distillation
- Task-Specific Curriculum
- Self-Distillation
- Small-Scale Adapter Training
- Data Deduplication
- Recovery Budget Allocation

### Design Principle

学習トークン数だけを比較しない。

教師モデルの推論費用、データ生成費用、評価費用、GPU時間、反復回数を含めた総コストで比較する。

Basilの事前学習規模を再現することは初期目標としない。

## 7. Updated Unified Architecture

ORIGAMIを以下の論理コンポーネントで構成する。

| Component | Responsibility |
|---|---|
| Profiler | 構造、Activation、利用分布、計算資源の観測 |
| Compiler | 語彙、次元、重み、FFN、Expertの圧縮 |
| Search | モデル構造、演算、生成方式の探索 |
| Recovery | 能力差測定、OPD、QAD |
| Self-Distillation | 異なる計算量構成間の能力移転 |
| Codec | 共通基底、差分、段階的復元 |
| Runtime | 圧縮表現の直接演算、資源制御 |
| Generation | 逐次生成、ブロック生成、検証付き並列生成 |
| State Manager | KV、反復状態、内部表現の再利用 |
| Memory | 外部記憶、Weight Memory |
| Adaptive | 個人別の継続的最適化 |
| Verify | 数学的性質と資源制約の検証 |
| Bench | 再現可能な比較実験 |
| Agent | 実用性検証 |

新しいコンポーネントは論理的責務であり、初期段階から個別サービスやパッケージとして実装する必要はない。

## 8. Multi-Dimensional Adaptive Intelligence

モデルの計算構造を以下の自由度によって表現する。

- Weight：使用する重み
- Dimension：内部次元
- Width：FFN等の幅
- Depth：計算の深さ
- Precision：演算精度
- Context：参照範囲
- Memory：保持する状態
- Reasoning：推論計算量
- Generation：生成方式
- Parallelism：並列確定数
- Refinement：反復精密化の回数
- Reuse：再利用する内部状態

対象タスク、品質制約、ハードウェア制約に基づき、実行構成を決定する。

これらの自由度はモデルによって異なり、すべてのモデルがすべての構成に対応する必要はない。

## 9. Mathematical Foundation Update

従来のメモリ、計算量、エネルギー、時間、保存容量に加えて以下を評価する。

- Forward Pass当たりの確定トークン数
- 反復回数
- 反復間の状態差分
- 並列処理時の品質低下
- 投機的処理の受理率
- 検証処理のコスト
- 状態再利用の正当性
- 自己蒸留による改善量
- 学習・最適化の総コスト

Diffusion等の確率的な生成方式では、出力の完全一致だけでなく、出力分布、品質期待値、失敗確率を評価する。

### Lean Formal Verification Candidates

- 反復処理の停止性
- 最大反復回数による計算量上界
- 反復状態の整合性
- トークン確定処理の不変条件
- 投機的生成における検証条件
- 順序交換可能性が成立する条件
- 状態圧縮の誤差上界
- メモリ予算の遵守

Losslessと呼ばれる生成方式については、どの基準アルゴリズムと、どの条件下で等価であるかを明確にする。

生成結果の自然言語的な正しさや、自己蒸留の成功を形式証明だけで保証できるとは仮定しない。

## 10. Updated Model Research Tracks

| Model | Research Track |
|---|---|
| Qwen3-0.6B | 基礎数学、FFN縮約、構造圧縮 |
| Qwen3-1.7B | 能力回復、蒸留 |
| Qwen3.5-0.8B | 語彙、Embedding、Hybrid Architecture |
| LFM3-1.7B | ハードウェア協調最適化、低メモリ実行 |
| Nanbeige4.3-3B | 知能密度、Looped Transformer、OPD |
| Basil-1B | Block Diffusion、反復状態、並列生成 |
| Basil-1B-TSD | Temporal Self-Distillation |
| Qwen3-30B-A3B | Expert Folding、MoE圧縮 |
| Qwen4-35B-A3B | 大規模モデル圧縮候補 |

> **注（2026-12-11 再レビュー、編集者追記。上の本文は原文のまま）:** 30〜35B級の生の重みは RAM 1〜8GB に常駐できない（素の4bitで約15GB）。この目標は MOE30「30〜35B級の品質を圧縮して得る」として kill-test-first 扱い。狭い目標は NVMe 付きの 8GB 帯での REAP 50%＋約2.3〜2.5bit。現実的なサイズは 2bit 未枝刈りで約8.5〜10GB、REAP 50%で約4.6〜5.2GB（Gemini の試算、実測ではない）。1〜4GB 帯での完全常駐と、8GB 帯での 2bit 全体の常駐は dropped。research-backlog.md の MOE30 と Dropped 1・4 を参照。


Basilは生成方式に関する独立した研究対象とする。

日本語Personal Agentの主要モデルとして採用することは、日本語能力、ツール実行能力、CPU実行効率、ライセンスを確認してから判断する。

## 11. Additional Experiments

従来のE00〜E09は維持する。

以下を独立した追加研究として登録する。

| ID | Experiment |
|---|---|
| E10 | Basil公式推論結果の再現 |
| E11 | StepwiseとParallel Commitの比較 |
| E12 | BasilとBasil-TSDの比較 |
| E13 | Loop回数と品質・計算量の関係 |
| E14 | 反復状態再利用の有無による比較 |
| E15 | 高計算量構成から低計算量構成への自己蒸留 |
| E16 | タスク別Adapterの共有基底・差分圧縮 |
| E17 | CPUとGPUにおける生成方式別の効率比較 |

E10〜E14について、公式構成の再現やアブレーションに必要なコード・学習資源が利用できるかを確認する。

特に、TSD済みチェックポイントと通常チェックポイントを異なるデコード条件で比較しただけでは、自己蒸留単体の効果を分離できない。

反復状態を除去する実験でも、再学習なしの無効化と、それに適応した学習済みモデルを区別する。

## 12. Benchmark Update

従来の評価指標に以下を追加する。

- Tokens per Forward Pass
- Forward Passes per Task
- Parallel Commit Acceptance
- Verification Overhead
- Refinement Steps
- Recurrent State Memory
- Cache Hit Rate
- Correct Tasks per Minute
- Joules per Successful Task
- Output Distribution Stability

同一ハードウェア、同一品質条件、同一タスクで比較する。

同じ乱数seedだけではDiffusion生成の完全な再現性を保証できない。バッチ配置、乱数状態、演算精度、生成方式、モデルrevisionも記録する。

複数seedで評価し、平均値、分散、失敗率を報告する。

## 13. Development Priority

P0：再現可能な研究・計測基盤

P1：QwenのFFN縮約、次元圧縮、感度分析

P2：Capability Recovery、OPD、Cross-Compute Self-Distillationの小規模実験

P3：Learnable Architecture、Hardware-in-the-Loop、状態再利用

P4：Block Diffusion、動的生成方式、Progressive Codec、個人適応

P5：大型MoEへの適用、統合ランタイム

Basil関連技術は既存のQwen圧縮実験を阻害しない独立したResearch Trackとして扱う。

高速なCUDA実装をCPUやApple Silicon向けに移植することを、現時点の必須作業とはしない。

## 14. Non-Goals

- Basilの大規模事前学習の完全再現
- H200上の生成速度を小型CPUで再現すること
- 既存モデルの無条件なDiffusion化
- 自己回帰生成の全面廃止
- すべての生成方式への同時対応
- 未検証のモデル間での重み共有
- ベンチマーク精度を無視した速度の最大化

## 15. Updated Research Identity

ORIGAMIは、知能の情報表現、構造、計算、記憶、学習、生成方式を共同で最適化する自己適応型AI基盤である。

目標は、より小さいモデルを作ることだけではない。

同一のタスク品質を実現するために必要な物理的な記憶容量、計算量、メモリ転送量、エネルギー、時間を最小化する。

**Compress Intelligence. Recover Capability. Learn Architecture. Reuse Computation. Adapt Generation. Evolve with Usage.**