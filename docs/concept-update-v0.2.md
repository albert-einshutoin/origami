# ORIGAMI — Concept Update v0.2

2026-12-10

## 0. 本資料の位置付け

本資料は、ORIGAMI Concept v0.1に対する追加構想・設計変更・研究方針の更新である。

前回共有したVision、Mission、数学的基盤、物理・化学現象に着想を得た研究方針、Semantic Compression、Geometric Compression、Structural Folding、Progressive Neural Codec、Personalized Adaptive Optimizationなどは引き続き維持する。

今回の更新は、以下の技術資料を踏まえたものである。

### Reference Materials

- LFM3 Technical Report  
  https://arxiv.org/abs/2612.00514
- Nanbeige4.3-3B: Effective On-Policy Distillation for Strong Compact Agents  
  https://huggingface.co/Nanbeige/Nanbeige4.3-3B/resolve/main/report.pdf
- In-Context Weights  
  https://dangxingyu.github.io/in-context-weights/
- Nanbeige Training Framework — Venus  
  https://github.com/Nanbeige/venus

これらの研究成果をそのまま統合すれば目的を達成できるという前提は置かない。個別に再現実験を行い、有効性を確認してから採用する。

---

## 1. Vision Update

ORIGAMIを、既存モデルの圧縮・変換・実行基盤から、知能の表現と計算方式を共同で最適化する自己適応型AI基盤へ発展させる。

### 従来の最適化対象

- モデルの重み
- 内部次元
- 語彙
- Expert
- 計算精度
- メモリ配置

### 新たに明示する最適化対象

- モデルの演算構造
- レイヤー間の接続構造
- 反復計算回数
- 知能の回復方法
- 学習データの選択方法
- 知識の記憶形式
- 実行ハードウェアとの適合性

最終的に、Weight、Architecture、Computation、Memoryを独立かつ協調的に最適化する。

固定されたモデル構造の中で圧縮率を最大化するだけでなく、より小さい計算構造で同等以上の対象タスク性能を実現できないか探索する。

---

## 2. Core Optimization Cycle

ORIGAMIの最適化を以下の循環型プロセスとして定義する。

**Profile → Fold → Search → Measure → Recover → Validate → Refold**

1. Profile：モデル構造、Activation、入力分布、計算資源を分析する。
2. Fold：重み、次元、FFN、語彙、Expertを圧縮する。
3. Search：圧縮後の構造に適した計算経路・演算構造を探索する。
4. Measure：元モデルとの能力差および実機性能を測定する。
5. Recover：失われた重要な能力を選択的に回復する。
6. Validate：品質、メモリ、速度、電力、数学的制約を検証する。
7. Refold：検証結果に基づいて再度最適化する。

最適化は無条件に繰り返さず、改善量、計算コスト、品質制約に基づいて停止する。

圧縮による損失をゼロにすることだけを追求せず、一定の損失を許容した構造圧縮と、その後の能力回復も研究対象とする。

---

## 3. R11 — Adaptive Capability Recovery

### Background

Nanbeige4.3-3Bでは、On-Policy Distillation（OPD）をSFTとRLの間に配置し、大型教師モデルと小型生徒モデルの能力差を利用して学習を行っている。

論文で重要なのは、学習データを均等に扱うのではなく、生徒の失敗や能力差が大きい処理へ重点的に学習資源を割り当てる点である。

### Research Hypothesis

構造圧縮によって失われた能力を特定し、その能力を重点的に回復することで、通常の蒸留より効率的に圧縮後のモデル品質を改善できる可能性がある。

### Architecture

- Teacher：圧縮前のモデル、またはより高性能な教師モデル
- Student：ORIGAMI Compilerによって圧縮されたモデル
- Evaluator：TeacherとStudentの能力差を計測する
- Capability Profiler：能力低下の発生領域を特定する
- Recovery Trainer：対象領域を重点的に回復する

### Capability-Aware Sampling

以下を基準に学習対象を選択する。

- 教師モデルと生徒モデルの品質差
- 圧縮による能力低下の大きさ
- ユーザーにとっての重要度
- 失敗時の影響度
- タスクの利用頻度
- 既に十分な能力を維持しているか
- 教師モデルの出力が信頼できるか

Nanbeige論文では教師の評価が0.8以上、生徒の評価が0.2以下のデータを選択しているが、ORIGAMIではこの値を固定仕様とせず、対象タスクごとに探索する。

### Targeted Turn Enhancement

Agentの長期的な動作を改善するため、以下の失敗を重点的に学習する。

- Tool Callingの失敗
- 引数の誤り
- エラーからの復旧失敗
- 同一処理の繰り返し
- 不適切な計画
- タスク完了の誤判定
- 長い処理における文脈の喪失

### Recovery Methods

- Supervised Fine-Tuning
- Knowledge Distillation
- On-Policy Distillation
- Reward-Weighted OPD
- Quantization-Aware Distillation
- 必要に応じたReinforcement Learning

すべてを初期実装する必要はない。

通常の出力回復、SFT、知識蒸留をベースラインとし、OPDの追加効果を独立して検証する。

### Constraints

- 教師モデルと生徒モデルのTokenizer互換性を考慮する。
- Token-level OPDでは、生徒が生成したトークンに対する教師の対数確率が必要になる。
- 教師の回答をキャッシュするだけでは完全なOPDにならない。
- 学習データ選別や教師推論の費用も計測する。
- 能力回復によって未学習領域の能力が低下していないか検証する。

---

## 4. R12 — Hardware-in-the-Loop Optimization

### Background

LFM3では、アーキテクチャ候補を実際のデバイスで評価し、資源制約を満たす候補に学習予算を配分する設計を採用している。

ORIGAMIでも、理論上のFLOPsやパラメータ数だけで最適な構造を決定しない。

### Optimization Targets

- 実行時ピークメモリ
- 常駐メモリ
- メモリ帯域幅
- CPU Cache
- SIMD命令
- 演算カーネル
- ストレージI/O
- TTFT
- Decode Latency
- タスク完了時間
- 消費エネルギー
- 発熱とThermal Throttling

### Search Process

1. 対象デバイスの計算資源を計測する。
2. 構造圧縮・量子化などの候補を生成する。
3. 短い実機ベンチマークによって候補を選別する。
4. 有望な候補のみ品質評価・能力回復を行う。
5. 最終候補を長時間の実機評価へ進める。

### Hardware Profiles

初期の対象は以下とする。

- Apple Silicon
- ARM64 CPU
- x86-64 CPU
- RAM 2GB級
- RAM 4GB級
- RAM 8GB級

NPU、GPU、スマートフォンなどへの対応は、必要な演算カーネルと実機が利用できる段階で追加する。

最適な構造がハードウェアごとに異なることを許容する。

---

## 5. R13 — Learnable Architecture

### Background

In-Context Weightsでは、モデルの重みとそれを実行するニューラルインタープリタを分離し、共同学習によって演算構造を変化させる実験が行われている。

ORIGAMIでは、モデルの構造を完全に固定されたものとして扱わない。

### Research Hypothesis

圧縮後のモデルに対して、少数の構造制御パラメータを導入することで、失われた能力の回復や、より効率的な計算経路の発見が可能になるかもしれない。

### Optimization Targets

- Residual Connection
- Skip Connection
- Layer Connection
- Value Mixing
- Attention経路
- Normalization
- Activation Function
- Layer Reuse
- Loop Depth
- Hidden Dimension
- FFN Intermediate Dimension

### Catalytic Parameters

化学反応における触媒に着想を得て、少数の追加パラメータによって既存の計算経路を制御する研究を行う。

名称は暫定的にCatalytic Parametersとする。

通常のLoRAによる重み更新だけでなく、接続、残差経路、反復回数、演算構造を調整することを研究対象とする。

### Execution Policy

巨大なニューラルインタープリタを推論時に直接使用することは、初期目標としない。

In-Context Weightsの現行実験は推論コストが大きく、小型デバイスに適した実行方式ではない。

学習によって発見した構造を、通常の高速な演算グラフまたはネイティブカーネルへ変換する方針を採用する。

研究段階では連続的な構造パラメータを用いて探索し、実行時には不要な接続を削減・固定化できるかを検証する。

---

## 6. R14 — Adaptive Looped Intelligence

### Background

NanbeigeのLooped Transformerは、重みを共有しながら計算の深さを確保する設計の参考になる。

ORIGAMIでは、重みの再利用と、入力に応じた計算量の制御を組み合わせることを研究する。

### Dynamic Optimization Variables

- 使用するパラメータ
- 使用する部分空間の次元
- FFNの幅
- 演算精度
- Layer Reuse
- Loop回数
- 推論ステップ数
- Context参照範囲

### Design

単純なタスクでは小さい計算構造を使用し、複雑なタスクでは必要に応じて構造や計算量を拡張する。

固定サイズのDense Modelや、固定されたExpert選択数を持つMoEだけに依存しない。

### Constraints

- 反復回数の変更に対応する学習が必要になる可能性がある。
- 重みの共有によるメモリ削減と、反復演算による計算量増加を区別する。
- 計算経路の変更によってKV Cacheの整合性が失われる可能性を考慮する。
- 初期版ではリクエスト開始時に構成を選択し、処理中は固定する。
- トークン単位・レイヤー単位の動的変更は後続研究とする。

---

## 7. R15 — Adaptive Weight Memory

### Background

In-Context Weightsでは、既存のDoc-to-LoRAを組み込むことで、文書から生成した重みを記憶として利用する実験が示されている。

ORIGAMIでは、外部記憶と重みベースの記憶を併用する方式を研究する。

### Memory Hierarchy

| Layer | Memory Type | Responsibility |
|---|---|---|
| M0 | Runtime State | 現在の計算状態 |
| M1 | Working Memory | KV Cache、現在の会話 |
| M2 | Adaptive Weight Memory | 安定した利用傾向、頻繁に使う知識の低ランク表現 |
| M3 | Structured Memory | SQLite、Vector DB、検索可能な知識 |
| M4 | Raw Archive | 元の文書、会話、復元可能な記録 |

### Research Targets

- 文書からの低ランク重み生成
- ユーザー固有のAdapter
- 頻繁に利用する知識の圧縮表現
- Adapterの差分管理
- Adapter間の共通基底抽出
- 知識の更新・削除・Rollback
- 利用履歴からの計算構造の適応

### Constraints

重みベースの記憶は不可逆または非可逆的な変換になる場合がある。

個人情報、数値、日時、事実情報については、原則として検索可能な構造化記憶または元文書を正本とする。

重みだけを唯一の記憶媒体にしない。

また、重み記憶による品質改善が通常のRAGやPrefix Cacheより効率的であるかを検証する。

ユーザー情報を学習済み重みへ変換する場合は、削除可能性、プライバシー、モデルの汚染、誤った記憶の定着を考慮する。

---

## 8. R16 — Non-Autoregressive Decision Architecture

### Background

LFM3のd1系Decision Modelは、自然言語を逐次生成する方式以外の判断処理を提供している。

これはORIGAMIで従来検討していたBERT → SLM → SLMの責務分離型アーキテクチャとも整合する。

### Design Principle

自然言語の生成が必要ない処理では、可能な限り自然言語を生成しない。

### Target Tasks

- Intent Classification
- Tool Selection
- Entity Extraction
- Binary Decision
- Parameter Selection
- Task Completion Judgment
- Risk Classification
- Routing
- Structured Output

必要に応じて複数の判断を一度のForward Passで処理する。

日常的な処理はDecision Model、決定論的プログラム、検索によって完結させ、文章生成や複雑な推論が必要なときだけSLMを呼び出す。

判断精度、誤りの連鎖、モデル間I/O、モデルロード費用についても評価する。

---

## 9. Model Architecture Update

ORIGAMIを特定モデルに依存させない方針は維持する。

ただし、研究対象を以下のように役割分担する。

| Model | Role |
|---|---|
| Qwen3-0.6B | 数学、FFN縮約、構造圧縮の初期実験 |
| Qwen3-1.7B | 圧縮後の蒸留・能力回復 |
| Qwen3.5-0.8B | 語彙圧縮・Hybrid Architecture |
| LFM3-1.7B | 小型デバイス実行・実機性能の比較基準 |
| Nanbeige4.3-3B | 知能密度・重み共有・Agent能力の比較基準 |
| Qwen3-30B-A3B | Expert Folding・MoE圧縮 |
| Qwen4-35B-A3B | 将来的な大規模圧縮対象候補 |

> **注（2026-12-11 再レビュー、編集者追記。上の本文は原文のまま）:** 30〜35B級の生の重みは RAM 1〜8GB に常駐できない（素の4bitで約15GB）。この目標は MOE30「30〜35B級の品質を圧縮して得る」として kill-test-first 扱い。狭い目標は NVMe 付きの 8GB 帯での REAP 50%＋約2.3〜2.5bit。現実的なサイズは 2bit 未枝刈りで約8.5〜10GB、REAP 50%で約4.6〜5.2GB（Gemini の試算、実測ではない）。1〜4GB 帯での完全常駐と、8GB 帯での 2bit 全体の常駐は dropped。research-backlog.md の MOE30 と Dropped 1・4 を参照。


Qwenを初期研究対象として維持する。

LFM3やNanbeigeへの変更は、Qwenでの研究を中止することを意味しない。

各モデルのライセンス、内部構造へのアクセス可能性、推論ランタイムの対応状況は、実装前に確認すること。

---

## 10. Component Update

### Existing Components

- ORIGAMI Profiler
- ORIGAMI Compiler
- ORIGAMI Codec
- ORIGAMI Runtime
- ORIGAMI Adaptive
- ORIGAMI Verify
- ORIGAMI Bench
- ORIGAMI Agent

### New Logical Components

| Component | Responsibility |
|---|---|
| ORIGAMI Search | アーキテクチャ、量子化、圧縮構成の探索 |
| ORIGAMI Recovery | 能力差測定、蒸留、選択的な能力回復 |
| ORIGAMI Memory | 外部知識、ユーザーAdapter、Weight Memory |

これらは責務の論理的な分割を示すものであり、初期段階から独立したサービス、パッケージ、リポジトリとして実装する必要はない。

既存実装の構造を確認し、過剰な抽象化や不要な全面リファクタリングを避けること。

---

## 11. Mathematical Optimization

最適化変数として、重み、アーキテクチャ、実行戦略、符号化方式、記憶戦略を扱う。

評価対象は以下とする。

- 対象ユーザーに対するタスク成功率
- 汎用能力の最低品質
- 数値・固有名詞・否定・条件の保持
- ピークメモリ
- 推論時間
- 消費エネルギー
- ストレージ容量
- 能力回復に必要な学習コスト
- 最適化処理自体のコスト

これらを制約付き多目的最適化問題として定義する。

ハードウェア上限と品質下限を満たさない構成は採用しない。

単一の圧縮率や平均スコアだけで最適構成を決定せず、Pareto frontierを評価する。

### Formal Verification

Lean 4による形式検証を引き続き研究の重要な要素とする。

新たな形式化候補：

- 構造制御パラメータの有効範囲
- 演算グラフの接続制約
- 循環計算の停止性
- 最大演算量の上界
- 構造変換の等価性
- OPDの学習重みの範囲
- 圧縮誤差の伝播
- メモリ予算の遵守
- モデル構成切り替えの整合性

数学的証明と実測評価を区別すること。

自然言語の品質、知能全体、学習の収束性は、局所的な数学的性質を証明しただけでは保証できない。

---

## 12. Development Priority

### P0 — Reproducible Research Foundation

最優先で整備する。

- ベースラインモデルの取得
- モデルrevisionの固定
- Activationの取得
- パラメータ・テンソル構造の解析
- メモリ・速度・電力の測定基盤
- 日本語の評価データセット
- 圧縮アルゴリズムの実験インターフェース
- 実験結果の記録
- 既存量子化モデルとの比較

### P1 — Structural Compression

最初の独自研究。

- FFN縮約
- POD・SVD・DEIM
- 構造化Pruningとの比較
- 層ごとの圧縮感度
- 出力行列の補正
- 量子化との組み合わせ
- Leanによる局所的な形式検証

### P2 — Capability Recovery

- 圧縮前後の能力差測定
- 通常の知識蒸留
- Capability-Aware Sampling
- OPD
- Reward Weighting
- QAD
- 学習コストの比較

### P3 — Architecture & Hardware Search

- 少数の構造制御パラメータ
- Residual・Skip Connectionの探索
- 実機性能による候補選別
- 構造の固定化・ネイティブ実行
- Hybrid Operatorの研究

### P4 — Adaptive Execution & Memory

- 動的精度
- Dynamic Dimension
- Progressive Codec
- Adaptive Loop Depth
- Expert Cache
- 個人別の計算構造最適化
- Weight Memory
- Decision Model

### P5 — Large Model Integration

- MoE Expert Folding
- 潜在表現による重み圧縮
- 30〜35B級モデルへの適用
- 大規模な統合ベンチマーク

> **注（2026-12-11 再レビュー、編集者追記。上の本文は原文のまま）:** 30〜35B級の生の重みは RAM 1〜8GB に常駐できない（素の4bitで約15GB）。この目標は MOE30「30〜35B級の品質を圧縮して得る」として kill-test-first 扱い。狭い目標は NVMe 付きの 8GB 帯での REAP 50%＋約2.3〜2.5bit。現実的なサイズは 2bit 未枝刈りで約8.5〜10GB、REAP 50%で約4.6〜5.2GB（Gemini の試算、実測ではない）。1〜4GB 帯での完全常駐と、8GB 帯での 2bit 全体の常駐は dropped。research-backlog.md の MOE30 と Dropped 1・4 を参照。


各Phaseの移行は、先行Phaseの有効性と再現性を確認してから判断する。

---

## 13. Initial Experiment Update

最初の実験対象は、引き続きQwen3-0.6Bとする。

以下の構成を段階的に比較する。

| ID | Experiment |
|---|---|
| E00 | 元モデル |
| E01 | 通常の4bit量子化 |
| E02 | 通常の構造化FFN Pruning |
| E03 | FFN Pruning + 出力回復 |
| E04 | DEIM型FFN縮約 |
| E05 | DEIM型FFN縮約 + 出力回復 |
| E06 | E05 + 量子化 |
| E07 | 有望な圧縮モデル + 通常の蒸留 |
| E08 | E07と同一の学習予算によるCapability-Aware Recovery |
| E09 | 有望な圧縮モデル + 学習可能な構造制御パラメータ |

最初からすべてを組み合わせないこと。

圧縮方式の効果、回復学習の効果、構造探索の効果を個別に検証する。

比較実験ではモデル容量、校正データ、学習予算、評価条件を可能な限り揃える。

---

## 14. Target Environment & Success Criteria

### Initial Research

- Mac mini M4 32GB
- Google Colab
- RAM 2GB級のCPU実行環境
- 日本語テキスト
- 情報抽出
- Tool Calling
- 短い日常会話

### Practical Target

RAM 4〜8GBの廉価なコンピューターで、クラウドLLMへの恒常的な依存なしにPersonal Agentを動作させる。

### Long-Term Research Target

- RAM 1GB以下での用途特化AI
- 30〜35B級モデル由来の知能の効率的な実行
- 個人の利用分布に適応したモデル構造
- 圧縮表現上の直接演算
- 必要に応じた動的な計算構造の展開

> **注（2026-12-11 再レビュー、編集者追記。上の本文は原文のまま）:** 30〜35B級の生の重みは RAM 1〜8GB に常駐できない（素の4bitで約15GB）。この目標は MOE30「30〜35B級の品質を圧縮して得る」として kill-test-first 扱い。狭い目標は NVMe 付きの 8GB 帯での REAP 50%＋約2.3〜2.5bit。現実的なサイズは 2bit 未枝刈りで約8.5〜10GB、REAP 50%で約4.6〜5.2GB（Gemini の試算、実測ではない）。1〜4GB 帯での完全常駐と、8GB 帯での 2bit 全体の常駐は dropped。research-backlog.md の MOE30 と Dropped 1・4 を参照。


これらは研究目標であり、実現可能性が確認済みの仕様ではない。

### Evaluation

- 同じハードウェアで既存SLMを上回れるか
- 同じ品質でメモリ・電力を削減できるか
- 同じメモリ予算でより高い品質を実現できるか
- 個人適応の費用を将来の推論コスト削減によって回収できるか
- 第三者が結果を再現できるか

---

## 15. Explicit Non-Goals

現段階では以下を目的としない。

- フロンティアLLMの完全な再現
- すべての知識を保持したままの無制限な圧縮
- 大規模ニューラルインタープリタの直接実行
- ゼロからの大規模事前学習
- 全アルゴリズムの独自実装
- すべての研究テーマの同時実装
- 形式証明による自然言語能力の完全保証
- ベンチマークの数値だけを追求する最適化

---

## 16. Instructions for Development Agents

1. 既存コードベースと前回の構想書を確認する。
2. 本資料との差分を整理する。
3. 現在の実装を再利用できる箇所を特定する。
4. 既存の機能を不要に破棄・再設計しない。
5. 各研究仮説をResearch Backlogとして管理する。
6. 先行研究のアルゴリズムを採用する場合は出典と条件を記録する。
7. 数学的性質、研究仮説、実証済み成果を明確に区別する。
8. P0・P1を優先し、後続機能は検証結果に応じて実装する。
9. 実験には必ず比較対象と成功・失敗条件を設定する。
10. 複雑な独自方式が既存の単純な方式を上回れない場合は採用しない。

既存実装との不整合、技術的な矛盾、計算資源の不足がある場合は、無理に実装せず、設計上の問題として記録すること。

---

## 17. Updated Research Identity

ORIGAMIは、モデル圧縮ライブラリや推論ランタイム単体を目指すものではない。

知能の情報表現、モデル構造、計算方式、学習、記憶を、ハードウェア制約と利用者の要求に応じて継続的に最適化する研究開発基盤である。

**Compress Intelligence. Recover Capability. Learn Architecture. Adapt to Hardware. Evolve with Usage.**

知能を圧縮し、能力を回復し、構造を学習し、ハードウェアに適応し、利用とともに進化する。