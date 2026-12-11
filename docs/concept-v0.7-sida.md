Status: research hypothesis, not a spec. Owner concept v0.7, added 2026-12-11. It changes no gate, threshold, queue item or ended verdict.


ORIGAMI — Concept Update v0.7

Scalable Intelligence Density Architecture

2026-12-11

0. 本資料の位置付け

本資料はORIGAMI Concept v0.1〜v0.6に対する研究目標、ハードウェア制約、圧縮方式の更新である。

既存のR01〜R32、Helical Refractive Intelligence Architecture（HRIA）、数学的基盤、研究方法論を維持する。

今回の主要な変更は、低RAM環境への対応を研究の最終目的ではなく、知能密度向上によって得られる成果の一つとして再定義することである。

加えて、FITQおよびTensorFoldから得られた幾何学的変換、Trellis符号化、整数演算、実行カーネルの協調設計を研究候補に追加する。

1. Vision Update

ORIGAMIは、既存LLMの能力を可能な限り維持しながら、知能を表現・実行するために必要な情報量、記憶容量、計算量、エネルギーを最小化する研究開発基盤である。

特定の小型モデルの開発や、RAM 1〜8GBでの動作のみを目的としない。

主要な研究目的は以下とする。

* 既存モデルの知能密度を高める。
* モデルの物理的な保存容量を削減する。
* 推論に必要な演算量とメモリ転送量を削減する。
* 元モデルの能力を統計的に評価し、維持する。
* 異なるモデルファミリーへ共通の最適化方式を適用する。
* 一般的な個人用コンピューターで高性能なローカルAIを実行できるようにする。

Model Size ≠ Intelligence Capacity

パラメータ数と知能の高さを可能な限り分離する。

2. Hardware Target Update

Primary Environment

主要な対象は、個人が所有・利用できる一般的なコンピューターとする。

* Apple Silicon Mac
* Unified Memory 12〜32GB級
* System RAM 12〜32GB級の一般的なPC
* ARM64 CPU
* x86-64 CPU
* 利用可能なGPUアクセラレーション

初期の研究・開発環境はMac mini M4、Unified Memory 32GBとする。

Execution Backend

CPUによる実行を基本的な比較基準とする。

Apple SiliconについてはMetalによるGPUアクセラレーションも研究対象とする。

NVIDIA CUDA、専用GPU、NPU、その他のアクセラレータへの対応は、利用可能性と実験結果に応じて検討する。

高性能な専用GPUの所有をORIGAMIによる推論の必須条件としない。

ただし、圧縮、校正、蒸留、研究実験などのオフライン処理に外部GPUやクラウド環境を利用することを禁止しない。

変換・学習時に必要な資源と、最終モデルの推論時に必要な資源を分離して評価する。

3. Memory Profiles

Profile	Memory	Position
Nano	1〜4GB	超小型環境向けの追加研究
Edge	4〜8GB	廉価な端末向けの追加研究
Personal	12〜16GB	主要研究対象
Workstation	24〜32GB	主要研究対象
Extended	64GB以上	将来的な拡張対象

これらは研究上のメモリ条件であり、実装済みの製品ラインではない。

単一のRAM制約をすべてのモデルに適用しない。

モデルの能力、保存容量、実行速度、利用環境を考慮し、それぞれにおけるPareto frontierを評価する。

4. Unified Memory Accounting

Apple SiliconではCPUとGPUがUnified Memoryを共有する。

システム全体のメモリ容量を、そのままモデルが使用できる容量として扱わない。

以下を分離して計測する。

* Model Weights
* Shared Basis
* Residual Blocks
* Quantization Metadata
* Connector Parameters
* KV Cache
* Recurrent State
* Activation
* Runtime Workspace
* Temporary Reconstruction Buffer
* CPU/GPU Allocations
* OS Memory
* Memory Compression
* Swap Usage

Memory Residency Classification

A. Fully Resident

圧縮されたモデル全体が利用可能な物理メモリ内に存在する。

B. Partially Resident

一部の構造を必要に応じてSSD等から読み込む。

C. Offloaded

別のGPU、ホストメモリ、ストレージなどにモデルの一部を保持する。

これらを区別して結果を報告する。

SSDやSwapによって大きなモデルを実行できた場合、それをモデル自体の圧縮成果として扱わない。

ORIGAMIの主要研究では、モデルの総保存容量そのものの削減を重視する。

5. Scalable Model Compression

ORIGAMIの研究対象を小型モデルに限定しない。

Model Scale	Research Purpose
0.2〜1B	数学的な原理検証
1〜4B	圧縮・能力回復・汎用性
7〜8B	Dense・MoE構造の比較
30〜35B	Expert間・レイヤー間の共有構造
70〜80B	大規模な構造圧縮
120B級	知能密度向上の大規模検証

小型モデルで得られた実験結果を、そのまま大型モデルへ一般化しない。

小型モデルは既に情報密度が高く、削減可能な冗長性が少ない可能性がある。

大型モデルについても、レイヤーやExpert単位の局所的な数学的分析を並行して行うことを検討する。

モデル全体をメモリへ一括ロードすることを必須としない。

6. Compression Target Definition

元モデルの規模をP、圧縮後の係数数をN、係数の平均保存精度をbとする。

モデルの保存容量は概念的に以下で表される。

M_total =
    N × b / 8
    + M_basis
    + M_residual
    + M_connector
    + M_metadata
    + M_other

構造圧縮率だけでなく、実際のモデルファイル全体の容量を評価する。

Illustrative Targets

元モデル	圧縮後の係数規模	理想4bit容量
30B	15B	7.5GB
70B	35B	17.5GB
80B	32B	16.0GB
120B	48B	24.0GB
120B	30B	15.0GB

これらは理論的な研究候補であり、確定した圧縮率や品質保証ではない。

圧縮後の係数数を、通常のDense Modelのパラメータ数や知能レベルと同一視しない。

7. Hierarchical Helical Folding

従来のHRIAでは、FFNの中間次元をHelical Intelligence Unit（HIU）へ分割する。

今回、以下の階層を横断する共有構造の抽出を明示的な研究対象とする。

* Dimension-level
* HIU-level
* FFN-level
* Layer-level
* Expert-level
* Cross-layer / Cross-expert

各構造を、共有基底、局所係数、変換規則、固有残差によって表現する。

概念式：

W_e ≈ Σ A_k D_e,k B_k + R_e

A_kおよびB_kを共有基底、D_e,kを個別の変換係数、R_eを残差とする。

共有基底が複数のExpertやレイヤーに適用可能であることは、実際の重みとActivationを用いて検証する。

D²-MoE、Basis Sharing、LorExperts等を比較対象とする。

8. FITQ-Inspired Encoding

References

* https://github.com/Morrowmake/fitq
* https://github.com/Morrowmake/fitq/blob/main/FORMAT.md
* https://github.com/aktor-lab/Qwen4-TensorFold-FITQ
* https://github.com/aktor-lab/TensorFold

FITQを既存の参考技術および比較対象として追加する。

Research Targets

* Trellis Quantization
* Overlapping State Encoding
* Integer-Based Procedural Decoding
* Hadamard Transformation
* Mixed Precision
* Fused Decode and MatMul
* Shared Codebook
* Low-Rank Coefficient Quantization
* Residual Quantization

HRIAの幾何学的構造を三角関数や明示的な行列だけに限定しない。

少数の整数演算やビット演算によって効率的に復号できる連結符号構造も候補とする。

Hadamard変換、Fourier基底、DCT、SVD、ベクトル量子化を同じ保存容量・品質・実行条件で比較する。

Hadamard変換だけで情報量が削減されるとは仮定しない。

Hybrid Compression

構造圧縮と数値符号化を分離し、両者を共同最適化する。

* HRIA：構造、次元、共有基底、残差の削減
* Trellis等：残った係数の低bit符号化
* Refractive Runtime：必要な構造のみを復号・演算

既存のFITQ実装を利用できる場合は、ライセンス、対象ハードウェア、対応モデル、復号費用を確認する。

FITQの全機能を独自に再実装する必要はない。

9. Quality Evaluation Update

既存の公開ベンチマーク、Perplexity、日本語会話、情報抽出、Tool Callingの評価を維持する。

追加候補：

* Forward KL Divergence
* Top-1 Agreement
* Top-k Agreement
* High-Confidence Prediction Flip
* Domain-wise KL
* Japanese Language Quality
* Capability Retention
* Time to Successful Task

予測分布の一致だけで、実際のタスク品質が維持されているとは判断しない。

Tokenizerを変更する場合、通常のトークン単位Perplexityや直接的なトークン確率比較が適用可能かを確認し、必要に応じてNLL per byte等を使用する。

既存の品質基準および統計的な評価手続きは変更しない。

10. Success Criteria

既存のGate 1〜3を維持する。

Gate 1 — Size

同等品質において、既存の優れた圧縮方式より小さいモデル表現を実現する。

Gate 2 — Quality

元モデルに対する能力低下を事前登録された許容範囲に抑える。

Gate 3 — Generality

複数のモデルファミリーに対して、共通する最適化方式を適用できることを確認する。

Hardware Evaluation

追加の研究指標として、以下を計測する。

* 総ファイル容量
* ピーク物理メモリ
* GPU/CPU間のメモリ転送
* SSD I/O
* TTFT
* Decode Latency
* Task Completion Time
* Energy per Successful Task

新しいハードウェア条件は、過去の実験結果や合否判定を遡及的に変更するものではない。

11. Development Policy

既存の小型モデル研究を継続する。

それと並行して、大型MoEモデルの重みをレイヤー単位・Expert単位で分析する可能性を検討する。

優先する研究内容：

1. 現在の圧縮・品質比較基準の確立。
2. R01語彙圧縮および既存研究の継続。
3. HRIAの幾何学的構造分析。
4. 共有基底と誤差制約付き計算透過。
5. FITQ等の既存低bit符号化との比較。
6. 大型モデルにおける階層的な共有構造の分析。
7. Apple Silicon CPUおよびMetalでの実行性能評価。
8. 複数モデルファミリーへの適用。
9. 12〜32GB環境での実用性検証。

大型モデルの分析を開始するために、小型モデルにおけるすべての仮説が成立することを必須条件とはしない。

ただし、研究資源、モデル取得容量、ライセンス、必要な計算環境を事前に確認する。

12. Non-Goals

* RAM 1〜8GBへの対応だけを成功条件とすること。
* NVIDIA GPUを推論時の必須条件とすること。
* Unified Memoryの全容量をモデルに割り当てられると仮定すること。
* SSD Offloadをモデル自体の圧縮と混同すること。
* 元モデルの品質を無視して圧縮率を最大化すること。
* 圧縮後の係数数と知能レベルを同一視すること。
* 30〜120Bモデルの圧縮成功を事前に保証すること。
* 既存技術を再実装しただけで独自の研究成果とすること。

13. Instructions for Development Agents

* 既存構想v0.1〜v0.6を維持する。
* README、Vision、Hardware Targetの記述を本資料に整合させる。
* 1〜8GBという条件を全研究領域の必須制約にしない。
* 主要な推論環境を一般的なPCおよびApple Silicon Macの12〜32GB級メモリとする。
* 専用GPUのVRAMとシステム全体のメモリを区別する。
* 推論時とモデル変換・学習時の必要資源を区別する。
* FITQ関連技術を研究候補と比較対象に追加する。
* 既存の研究終了判断や事前登録された成功条件を無条件に変更しない。
* 大型モデル向けの研究は、別途実験条件を事前登録する。
* 研究仮説、理論値、実測結果を明確に区別する。

14. Updated Research Identity

ORIGAMIは、既存の知能をより少ない情報量、記憶容量、計算量によって表現・実行するための、モデル非依存型の研究アーキテクチャである。

小型モデルだけでなく、30〜120B級の大型モデルについても、共有構造、幾何学的表現、連結符号、能力回復、動的計算経路を利用した圧縮を研究する。

一般的な個人用コンピューターで、従来より高い能力を持つモデルを実用的な速度で動かすことを目指す。

Maximum Intelligence Density. Minimum Necessary Resources.

知能密度を最大化し、必要な計算資源を最小化する。