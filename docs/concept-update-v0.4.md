# ORIGAMI — Concept Update v0.4

2026-12-10

## 0. 本資料の位置付け

本資料はORIGAMI Concept v0.1〜v0.3に対する追加研究構想である。

これまで定義したR01〜R21の研究領域、既存コンポーネント、初期実験方針は引き続き維持する。

今回の更新では、モデル間での能力改善の移植、モデル更新の差分管理、投機的な並列推論、推論経路の早期棄却、反復計算と探索の統合を追加する。

### Additional References

- Weight Edit Files / Rotation Editing / Next-Token Diffs
  https://kohsukeide.github.io/blog/posts/weight-edit-files/
- Source Repository
  https://github.com/KohsukeIde/next-token-diffs
- Dynamic Parallel Tree Search
  https://aclanthology.org/2025.acl-long.550/
- Breaking the Reward Barrier: SPEX
  https://arxiv.org/abs/2605.10195
- Speculative Search
  https://proceedings.mlr.press/v267/wang25di.html
- SpecScale
  https://arxiv.org/abs/2609.39334
- D-Cut
  https://arxiv.org/abs/2607.14647

物理学・量子計算から得られた着想は、古典計算機上の探索・最適化アルゴリズムとして定式化する。

量子コンピューターの実装や、量子優位性を前提とするものではない。

---

## 1. Vision Update

ORIGAMIは、知能の情報表現、モデル構造、演算方式、生成方式、学習、記憶を最適化する自己適応型AI基盤である。

今回、以下の原則を追加する。

- モデルの能力改善を、モデル本体から独立した差分として扱う。
- 小型モデルで低コストに発見した改善を他のモデルへ移植する。
- すべての推論候補を最後まで計算する必要はない。
- 複数の推論経路を必要に応じて並列展開する。
- 有望な経路へ計算資源を集中させる。
- 確定済みの状態や共通計算を再利用する。
- 高コストな探索によって獲得した能力を低コストな構成へ蒸留する。

知能の静的な圧縮に加えて、推論過程と能力獲得過程の圧縮も研究対象とする。

---

## 2. R22 — Transferable Intelligence Patch

### Background

Weight Edit Filesでは、小型モデルに対する重み編集、SFT、RLによる改善を異なるモデルへ移植する手法が提案されている。

Rotation Editingでは、編集によるHidden Stateの変化を異なるモデルの表現空間へ写像し、最小二乗法などを利用して移植先の重みを更新する。

Next-Token Diffでは、編集前後の予測確率の差を記録し、移植先モデル自身の予測分布をその差分によって調整する。

### Research Hypothesis

モデルに対する改善を、モデル本体から独立した再利用可能な情報構造として扱うことで、圧縮、学習、機能修復に必要な計算資源を削減できる可能性がある。

### Research Targets

- Orthogonal Procrustes Alignment
- Representation Space Mapping
- Rotation Editing
- Activation Delta Transfer
- Next-Token Diff
- Sparse Weight Editing
- Closed-Form Weight Update
- Gradient-Free Model Editing
- Cross-Model Capability Transfer
- Diff Compression

### Transfer Directions

- 小型モデルから大型モデル
- 大型モデルから小型モデル
- 圧縮前モデルから圧縮後モデル
- 同一ファミリー内の異なるモデル
- 異なるファミリー間のモデル

すべての方向で有効であるとは仮定しない。

特に大型モデルから小型モデルへの移植は、移植先に十分な表現能力があるかを別途検証する。

### Model Organism

サブ1B級モデルを、研究・開発用の実験モデルとして利用する。

小型モデル上で以下を低コストに実験する。

- 構造圧縮
- 能力回復
- 重み編集
- 推論ループの修正
- RL
- 個人適応
- 学習可能な構造制御
- 推論終了条件の改善

有効性が確認された改善差分を、より高性能なモデルや異なる圧縮構成へ移植する。

### Constraints

- Zero-gradientはZero-computeを意味しない。
- 表現空間の対応付けにも推論・メモリ・数値計算が必要である。
- モデルのTokenizerや内部次元が異なる場合は適切な対応付けが必要である。
- 能力改善の移植によって他の能力が低下する可能性がある。
- 元モデルの能力を超える任意の知識を追加できるとは仮定しない。
- 既存研究の1/140というコスト比較を全学習工程の削減率として扱わない。

---

## 3. R23 — Intelligence Patch Codec

### Research Hypothesis

モデル更新をコードのGit diffのように管理し、能力の変化を独立したファイルとして保存、検査、統合、再適用できる可能性がある。

### Patch Types

| Type | Description |
|---|---|
| Weight Delta | 重みの数値差分 |
| Activation Delta | 内部状態の変化 |
| Token Distribution Delta | トークン予測分布の変化 |
| Structural Delta | 演算構造・接続の変更 |
| Adapter Delta | LoRA等の低ランク差分 |
| Policy Delta | 推論・ルーティング・停止条件の変更 |

### Patch Metadata

- Source Model
- Source Revision
- Target Compatibility
- Tokenizer
- Patch Type
- Target Capability
- Calibration Dataset
- Evaluation Results
- Regression Results
- Resource Cost
- Patch Strength
- Base Checksum
- Rollback Strategy

将来的にはORIGAMI Patch Formatとして独立した形式を検討する。

ただし、初期実装では既存のsafetensorsやJSON等を活用する。

### Patch Compression

Next-Token Diffは、保存するコンテキスト数や候補トークン数によって大きなファイルになる。

元研究では約1GBの差分ファイルを扱っている。

ORIGAMIでは以下を追加研究する。

- 重要なコンテキストの選択
- 確率変化の重要度による疎性
- 共通パターンの抽出
- Vocabulary Bias
- 低ランク差分
- エントロピー符号化
- Progressive Patch
- Capability-Aware Patch Selection

単純な差分形式の採用だけで省メモリになるとは仮定しない。

### Patch Operations

- inspect
- validate
- apply
- merge
- compress
- compare
- revert

Patchの合成、適用順序、逆変換は一般に可換・可逆とは限らない。

復元には元モデルまたは正確な復元情報を保持する。

---

## 4. R24 — Adaptive Speculative Reasoning

### Background

自己回帰型LLMでは、各トークンの確定に依存して後続計算が実行される。

Tree-of-Thought、Speculative Decoding、DPTS、SPEX、SpecScaleなどは、複数の候補を効率的に生成・検証することで、推論の逐次依存や探索コストを削減している。

### Research Hypothesis

複数の推論候補を投機的に生成し、有望な候補だけに追加計算を配分することで、同等のタスク品質をより短い実行時間で達成できる可能性がある。

### Speculation Levels

L1：Token-Level Speculation

- 次トークン候補の先読み
- 複数トークンのまとめ検証
- Tree Attention
- Self-Speculative Decoding
- Parallel Drafting

L2：Reasoning-Level Speculation

- 複数の解法の探索
- 複数の計画の探索
- Best-First Search
- Beam Search
- Branch and Bound
- Early Rejection
- Early Termination
- Adaptive Beam Width

L3：Latent-Level Speculation

- 内部ベクトル空間における仮説の保持
- 潜在状態での候補評価
- 部分空間を利用した仮説分離
- 自然言語化前の推論探索
- 段階的な潜在状態の精密化

L3は長期研究仮説であり、現時点で実装可能性が確認済みの技術ではない。

### Branch Scheduler

各推論経路について以下を管理する。

- Branch ID
- Parent ID
- Shared Prefix
- Current State
- Estimated Quality
- Uncertainty
- Remaining Budget
- Expected Compute Cost
- Verification Status
- Termination Status

### Branch Operations

- fork：候補経路の分岐
- advance：計算の継続
- evaluate：候補の評価
- prune：不要な経路の棄却
- refine：有力な経路の高精度化
- merge：等価性が確認された計算の共有
- commit：検証済みの結果の確定
- abort：予算上限等による処理終了

### Branch Selection

次トークン確率のみで経路を評価しない。

以下を組み合わせる。

- タスク成功可能性
- Process Reward
- 制約充足度
- 数値的整合性
- 検証可能な中間結果
- 不確実性
- 計算コスト
- 残存メモリ予算

### Exact Mode / Approximate Mode

Exact Modeでは、対象となる基準生成アルゴリズムとの等価性を維持する投機的デコードを優先する。

Approximate Modeでは、推論経路の早期棄却などを利用する。

Approximate Modeでは品質低下、正解経路の棄却率、分布変化を測定する。

両者を区別し、近似探索をLosslessと表記しない。

### Constraints

- 並列化によって総演算量が増える可能性がある。
- 高い生成確率は正解を保証しない。
- 複数経路の状態を保持するため追加メモリが必要になる。
- 検証処理の費用が高速化の利益を上回る可能性がある。
- 小型CPUでは並列度1が最適になる場合もある。
- 外部ツールへの副作用を伴う操作は投機的に実行しない。
- 実際の操作は検証済みの経路をcommitした後に実行する。

---

## 5. R25 — Adaptive Branching Looped Intelligence

### Background

従来のORIGAMIでは、動的な次元、精度、モデル幅、反復回数を研究対象としている。

今回、推論経路数も動的に最適化する。

### Research Hypothesis

同一のRecurrent Coreを複数の推論経路で再利用し、各経路の計算量を独立して調整することで、モデルサイズを増やさずに推論能力と実行効率を改善できる可能性がある。

### Execution Model

1. 入力から共通文脈を計算する。
2. 必要に応じて複数の仮説へ分岐する。
3. 小さい次元・低精度・少ない反復で評価する。
4. 検証可能な誤りを含む経路を棄却する。
5. 有力な経路に追加の反復計算を割り当てる。
6. 必要に応じて次元・精度を拡張する。
7. 品質条件または停止条件を満たした時点で結果を確定する。

### Shared Recurrent Core

各経路は可能な限り同一のモデル重みを利用する。

モデルを経路ごとに複製するのではなく、共通重みを使いながら、経路固有の状態を管理する。

### Shared State

- Prefix KV Cache
- Common Hidden State
- Shared Basis
- Immutable Context
- Copy-on-Write State
- Reference-Counted Cache

異なる経路間で状態を共有する場合は、計算結果の等価性とキャッシュの有効性を確認する。

### Progressive Refinement

低コスト構成から開始し、必要に応じて計算を追加する。

最適化変数：

- Active Parameter Count
- Active Dimension
- FFN Width
- Recurrent Depth
- Precision
- Branch Count
- Context Scope
- Generation Order
- Verification Budget

### Cross-Compute Distillation Integration

R18を拡張し、複数の推論経路や多い反復回数によって得られた高品質な結果を、少ない計算量の構成へ蒸留する。

Teacher：

- 多数の経路を探索する構成
- 多い反復回数
- 高精度・高次元構成

Student：

- 少数の経路で処理する構成
- 少ない反復回数
- 低精度・低次元構成

Teacherが生成した結果は検証可能な品質基準を満たしている必要がある。

利用頻度の高いタスクほど探索の費用を回収できる可能性があるため、Personalized Adaptive Optimizationとの統合も検証する。

---

## 6. R26 — Risk-Bounded Compute Scheduling

### Purpose

推論品質の維持と計算資源の効率的な配分を両立する。

### Scheduling Policy

- 簡単な入力では探索を拡張しない。
- 難しい入力では分岐数と反復回数を必要に応じて増やす。
- 品質改善が見込めない経路を終了する。
- メモリ予算に応じて並列度を制限する。
- 重大なタスクでは検証予算を増やす。
- 低信頼度の場合は再探索または回答保留を許容する。

### Mathematical Foundation

各推論経路の追加計算による期待品質改善と追加コストを評価する。

有効な品質上界が求められる場合には、Branch and Boundによる棄却を行う。

品質上界が求められない場合には、校正された推定器を利用し、誤棄却率を実験的に制御する。

### Lean Formal Verification Candidates

- 計算予算の上限
- 最大分岐数
- 反復処理の停止性
- メモリ予算の不変条件
- キャッシュ参照の整合性
- 分岐間の状態隔離
- 検証済み結果の確定条件
- 有効な上界に基づく安全な枝刈り
- 投機的処理の基準アルゴリズムとの等価性

形式証明が成立する前提条件を明示する。

自然言語における正しさや確率推定の校正については、独立した実験を行う。

---

## 7. Component Updates

既存コンポーネントを維持し、以下の論理的責務を追加する。

| Component | Responsibility |
|---|---|
| ORIGAMI Patch | 能力改善差分の保存・検証・適用 |
| ORIGAMI Alignment | モデル間の表現空間の対応付け |
| ORIGAMI Speculator | 候補の先読み・投機的生成 |
| ORIGAMI Branch Scheduler | 推論経路・計算予算・停止条件の管理 |
| ORIGAMI Verifier | 候補の評価・検証・確定 |
| ORIGAMI State Manager | 共通状態の管理と重複計算の削減 |

既存のCompiler、Recovery、Runtime、Adaptive、Verify、Bench等との責務重複を確認すること。

独立したサービスやリポジトリを直ちに作成する必要はない。

---

## 8. Updated Optimization Cycle

ORIGAMIの最適化循環を拡張する。

Profile → Fold → Search → Measure → Recover → Validate → Refold

加えて、推論時の循環を定義する。

Observe → Speculate → Evaluate → Prune → Refine → Commit

長期的な能力改善の循環：

Execute → Detect Failure → Discover Patch → Validate Patch → Transfer → Re-Evaluate

これらを独立した時間尺度で実行する。

- トークン・反復単位：投機的生成、候補棄却、状態再利用
- リクエスト単位：計算予算、探索経路、実行構成の選択
- セッション単位：キャッシュ、利用統計の更新
- 長期：重み編集、能力回復、差分移植、モデル再構築

再最適化による将来の便益が、その費用を上回ることを確認する。

---

## 9. Additional Experiments

既存のE00〜E17は維持する。

| ID | Experiment |
|---|---|
| E18 | 小型Qwenの既存Loop Fixの再現 |
| E19 | 重み編集と変更なしの生成制御の比較 |
| E20 | Rotation Editingによる能力改善の移植 |
| E21 | Next-Token Diffと通常の知識蒸留の比較 |
| E22 | 圧縮前後モデル間の差分移植 |
| E23 | 通常生成とToken-Level Speculationの比較 |
| E24 | 逐次探索と並列探索・早期棄却の比較 |
| E25 | 共有PrefixとCopy-on-Write KVによるメモリ削減 |
| E26 | 分岐数・反復回数・精度・内部次元の探索 |
| E27 | 高計算量の探索から低計算量構成への蒸留 |
| E28 | Latent-Level Speculationの原理実証 |

E18〜E22とE23〜E28は独立したResearch Trackとして扱う。

Weight Editingの比較には以下を含める。

- 未編集モデル
- Promptによる制御
- Thinking Budget
- Presence Penalty
- Repetition制御
- Random Weight Edit
- 通常のSFT・LoRA
- Rotation Editing
- Next-Token Diff Training

性能改善が、単に生成設定の変更で達成可能なものかを確認する。

---

## 10. Benchmark Updates

以下の指標を追加する。

- Peak Active Branches
- Branch Survival Rate
- Correct Branch Pruning Rate
- False Pruning Rate
- Accepted Tokens per Forward Pass
- Wasted Speculative Tokens
- Shared Prefix Ratio
- State Reuse Ratio
- Verification Cost
- Sequential Dependency Depth
- Time to Verified Answer
- Compute per Successful Task
- Patch Transfer Cost
- Patch Storage Size
- Capability Retention
- Cross-Task Regression

品質、メモリ、エネルギー、実行時間を同時に評価する。

生成速度だけを最大化しない。

並列探索の比較では、同じ品質条件とハードウェア条件を用いる。総生成トークン数が増えても完了時間が短縮されるケースと、総計算量・電力・時間がすべて増加するケースを区別する。

---

## 11. Development Priority

P0：再現可能な実験環境と計測基盤

P1：FFN縮約、次元圧縮、既存Weight Editingの再現

P2：Capability Recovery、OPD、Next-Token Diff、Cross-Compute Self-Distillation

P3：Hardware-in-the-Loop、Learnable Architecture、Token-Level Speculation、状態共有

P4：Adaptive Branching Looped Intelligence、Reasoning-Level Speculation、Patch Codec

P5：Latent-Level Speculation、大型MoEへの適用、統合ランタイム

新しい研究領域をすべて初期実装する必要はない。

現在進行中の構造圧縮実験を継続し、研究対象の拡大によって既存の成果が遅延しないようにする。

---

## 12. Non-Goals

- 量子コンピューターの実装
- 量子的重ね合わせによる無制限の計算並列化
- すべての推論経路の完全探索
- 任意のモデル間での無条件な能力移植
- 追加学習なしでの任意の能力獲得
- 生成確率による正解保証
- 自然言語能力全体の形式証明
- 小型CPUでGPU向け研究の高速化倍率をそのまま再現すること

---

## 13. Updated Research Identity

ORIGAMIは、知能の表現、モデル構造、計算、学習、記憶、生成、能力改善の移植、推論経路の探索を統合的に最適化する自己適応型AI基盤である。

固定された巨大なモデルを動かすのではなく、必要な知能を必要な構造・精度・計算量で展開する。

有効な改善は差分として再利用し、無駄な推論経路は検証に基づいて終了する。

最終的に、使うほど対象ユーザーへの適応度が高まり、同等のタスク品質を実現するために必要な計算資源が減少するAIを目指す。

**Compress Intelligence. Transfer Improvements. Explore Speculatively. Prune Adaptively. Reuse Computation. Evolve with Usage.**