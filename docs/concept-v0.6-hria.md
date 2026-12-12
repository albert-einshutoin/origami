Status: research hypothesis, not a spec. Owner concept v0.6, added 2026-12-11. It changes no gate, threshold, queue item or ended verdict.

最新の構想を ORIGAMI Concept v0.6 — Helical Refractive Intelligence Architecture としてまとめる。

今回は新しい研究領域を際限なく追加するのではなく、既存のR01〜R32を維持しながら、DNA・幾何学・光の透過と屈折に着想を得た統合アーキテクチャを定義する。

これまでの構想との違いは、知能を圧縮するための数学的構造と、必要な計算を選択するための数学的構造を共通化することにある。

Version	主な構想
v0.1	数学・物理・化学に基づく知能圧縮
v0.2	構造学習・能力回復・実機協調最適化
v0.3	Diffusion・自己蒸留・計算状態の再利用
v0.4	能力改善の移植・投機的推論・枝刈り
v0.5	幾何学的知能表現・生成規則・直接演算
v0.6	螺旋型の次元構造・連結次元・誤差制約付き計算透過

今回は数学的に成立する条件、既存技術との差別化、具体的なKill Testも含めている。開発Agentには以下を追加構想書として共有できる。

ORIGAMI — Concept Update v0.6

Helical Refractive Intelligence Architecture

2026-12-11

⸻

0. 本資料の位置付け

本資料はORIGAMI Concept v0.1〜v0.5に対する追加研究構想である。

これまで定義したR01〜R32の研究領域を維持し、以下の自然現象から得られた着想を統合する。

* DNAの二重螺旋構造
* 遺伝情報と遺伝子発現
* 人体の局所的な情報処理と神経接続
* 光の透過・屈折・反射・分散
* 幾何学的な情報表現
* 数学的な規則による情報の再構成

今回の中核構想を Helical Refractive Intelligence Architecture（HRIA） とする。

従来のLLMが保持する高次元の重みや内部表現を、一定の次元数を内包する数学的な構造へ分割する。

各構造を幾何学的な規則、共有基底、連結次元、残差によって表現し、入力に対して必要な構造のみを選択・展開・演算する。

本資料は研究仮説であり、実装済み仕様ではない。

既存の実験結果、事前登録された成功条件、研究バックログの終了判断を無条件に変更しない。

⸻

1. Vision

ORIGAMIは、既存のLLMが持つ知能を、より少ない情報量、記憶容量、計算量、エネルギーで表現・実行するための研究開発基盤である。

特定のSLMを開発することではなく、異なるモデルファミリーに適用可能な共通の最適化技術と計算アーキテクチャを確立する。

今回、以下の設計思想を追加する。

* 高次元の知能空間を、独立して圧縮・演算可能な単位へ分解する。
* 機能的に関連する次元を同じ構造へ集約する。
* 各構造を少数の数学的規則によって記述する。
* 構造間の情報伝達を連結次元によって制御する。
* 不要な構造の演算を透過する。
* 必要な構造だけを段階的に精密化する。
* 圧縮表現自体を計算経路の選択に再利用する。
* 近似誤差を数学的に制御する。

Core Research Question

知能の保存単位と、知能の演算単位を同一の数学的構造として定義できるか。

さらに、その数学的構造から、演算の必要性を低コストに判定できるか。

⸻

2. Biological and Optical Inspiration

自然現象をそのまま模倣するのではなく、数学的・計算機科学的に対応付けられる性質を抽出する。

Natural Structure	ORIGAMI Representation
DNA	知能の圧縮された記述
Double Helix	複数次元を内包する演算ブロック
Base Pair	次元間の対応・結合関係
Gene	再利用可能な機能的構造
Gene Expression	必要な計算構造の有効化
Epigenetics	重み本体から独立した制御情報
Protein Folding	数学的規則による構造形成
Neural Connection	構造間の連結次元
Transmission	不要な演算の省略
Refraction	必要な計算構造へのルーティング
Reflection	再評価・追加反復
Dispersion	複数の推論仮説への分岐
Focusing	有望な経路への計算資源集中
Absorption	不要な推論経路の棄却
Homeostasis	品質・メモリ・電力の動的制御

ヒトの1セットの核ゲノムは約30億塩基対であり、塩基配列だけを2bit固定長で符号化すると約750MBとなる。

この情報量で人体の完成状態を直接記録しているわけではない。遺伝情報、細胞内機構、発生過程、環境などの相互作用によって複雑な構造が形成される。

ORIGAMIでは、この「完成した構造」と「構造を形成する情報」の分離に着目する。

DNAの物理的な記憶密度が、そのままデジタル情報の圧縮率に対応するとは仮定しない。

⸻

3. Helical Intelligence Unit

高次元の内部表現を一定数の次元によって構成される局所ブロックへ分割する。

この論理的な演算単位を Helical Intelligence Unit（HIU） とする。

Example: Qwen3-0.6B

Parameter	Value
Hidden Dimension	1,024
FFN Intermediate Dimension	3,072
Transformer Layers	28
Helical Dimension	128
Helical Units per FFN	24
Total Helical Units	672
Initial Basis Rank	16

128次元および16成分は研究開始時の候補値であり、固定仕様ではない。

Helical Unit Structure

Component	Responsibility
Local Dimension	螺旋内部の次元
Strand A	入力側の射影・基底
Strand B	出力側の射影・基底
Geometric Basis	幾何学的な共有構造
Local Coefficients	個別の重みを記述する係数
Transformation Rules	回転・変形・射影規則
Cross Links	螺旋内外の情報接続
Connector Dimension	螺旋間の共有情報
Residual Blocks	規則化できない情報
Error Bounds	近似誤差と寄与の上界
Execution Policy	透過・演算・精密化の条件

螺旋は物理的なDNAの形状を再現する必要はない。

数学的な規則によって表現され、独立して圧縮・演算・精密化できる構造を意味する。

⸻

4. Functional Dimension Reordering

FFNの次元を単純に連続した128次元ずつに分割するのではなく、機能的な関連性を考慮してグループ化する。

Grouping Criteria

* Activation Correlation
* Co-Activation Frequency
* Activation Covariance
* Weight Similarity
* Output Contribution
* Task-Specific Sensitivity
* Gradient Sensitivity
* Mutual Information
* Functional Similarity
* Intrinsic Dimension

数値的に近い重みが同じ機能を持つとは限らないため、実際の出力やActivationに基づく評価を優先する。

Mathematical Equivalence

SwiGLU FFNを以下のように定義する。

F(x) = Wd [SiLU(Wg x) ⊙ Wu x]

中間次元に対する置換行列Pを利用し、以下の変換を行う。

Wg' = P Wg
Wu' = P Wu
Wd' = Wd Pᵀ

この変換では、すべての対応関係を維持する限り、実数演算上のFFNの関数は変化しない。

そのため、機能的に近い次元を集める操作を、モデルの出力関数を維持したまま実行できる。

ただし、任意の回転行列に対して同じ性質が成立するわけではない。

SiLUや要素ごとの乗算は、一般の回転変換と可換ではないためである。

Research Targets

* Activation-based Clustering
* Spectral Clustering
* Graph Partitioning
* Neuron Permutation
* Seriation
* Functional Locality
* Hardware-Friendly Block Layout

幾何学的な規則性を強めながら、CPU CacheやSIMDと相性のよい配置を探索する。

⸻

5. Helical Geometric Encoding

Mathematical Representation

通常の螺旋は、少数のパラメータによって記述できる。

x(t) = r cos(ωt + φ)
y(t) = r sin(ωt + φ)
z(t) = pt

高次元空間では複数の回転成分を組み合わせて表現する。

ただし、単一のパラメータtによって生成される曲線の内在次元は、埋め込まれた空間の次元にかかわらず原則1次元である。

任意の高次元情報を単純な螺旋に還元できるとは仮定しない。

Candidate Geometric Representations

* Fourier Basis
* Discrete Cosine Transform
* Wavelet Basis
* Orthogonal Rotation
* Shared Low-Rank Basis
* Tensor Train
* Structured Matrix
* Implicit Neural Representation
* Local Subspace
* Geometric Primitive
* Procedural Function
* Sparse Residual

螺旋や周期関数に限定せず、最も少ない記述容量で必要な品質を維持できる構造を選択する。

Factorization

各HIUの重みを、例えば以下の形式で近似する。

Wg,j ≈ Qj Aj + Rg,j
Wu,j ≈ Qj Bj + Ru,j
Wd,j ≈ Cj Qjᵀ + Rd,j

Qjは螺旋の共有基底、Aj・Bj・Cjは個別の係数、Rは残差とする。

初期候補ではQjを128×16の正規直交基底とする。

異なる射影行列が単一の基底を共有できるかは未検証である。共有基底、独立基底、部分共有のすべてを比較する。

Fundamental Limitation

Eckart–Young–Mirskyの定理により、同一ランクの線形行列近似では、SVDがフロベニウスノルムによる誤差を最小化する。

したがって、螺旋基底の新規性を単純な低ランク近似精度に求めない。

以下を含む総合的な優位性を検証する。

* 基底の記述容量
* 複数ブロック間の共有率
* 実行時の生成コスト
* 圧縮表現上の直接演算
* 不要な演算の判定費用
* メモリ帯域幅
* 実際のタスク品質

⸻

6. Helical Connection Architecture

複数のHIUを独立した構造として扱いながら、必要な情報を構造間で共有する。

Dimension Types

Dimension	Responsibility
Local Dimension	HIU内部の情報表現
Geometric Dimension	圧縮された基底成分
Connector Dimension	HIU間の情報伝達
Global Dimension	モデル全体で共有する内部状態
Residual Dimension	近似によって失われる情報の補完

Low-Rank Connector

例えば、128次元の構造を16次元の連結空間によって接続する。

xB = D P xA

Pは128次元から16次元への射影、Dは16次元から128次元への写像とする。

この場合、DPのランクは16以下になる。

したがって、すべての情報を完全に伝達できるわけではない。

Global Residual Path

連結次元を唯一の情報伝達経路にせず、元のHidden Stateを維持するグローバルな残差経路を確保する。

h(l+1) = h(l) + Σ F_j(h(l))

この構成では、HIUが追加の情報変換を担当し、透過した場合でも元のHidden Stateを失わない。

Important Constraint

既存のFFNは、各ニューロン群の出力を合算するだけでも等価に分割できる。

そのため、追加のConnectorを導入すること自体に効果があるとは仮定しない。

初期実験はConnectorなしを比較基準とし、追加接続による品質改善や圧縮効率が確認された場合のみ採用する。

⸻

7. Refractive Computing

Purpose

入力に応じて必要なHIUだけを演算する。

光学現象を参考に、以下の実行状態を定義する。

State	Execution
Transmission	追加演算を省略する
Refraction	選択されたHIUを演算する
Refinement	基底成分・残差・精度を追加する
Reflection	再評価または追加反復する
Dispersion	複数の推論経路へ分岐する
Absorption	不要な経路を棄却する

実際の実装では、不要なHIUを順番に計算するのではなく、必要なHIUを直接選択する。

透過は、重みを読み込まず、対象の演算も実行しないことを目標とする。

ただし、事前判定に必要な係数やメタデータの読み込みは別途必要になる。

Existing FFN Decomposition

3,072次元のFFNを128次元ずつ24グループへ分割する。

F(x) = Σ F_j(x)
F_j(x) =
    Wd,j [SiLU(Wg,j x) ⊙ Wu,j x]

すべてのHIUを実行すれば元のFFNと数学的に等価となる。

選択されたHIUのみを実行する場合は、

F_approx(x) = Σ F_j(x), j ∈ S(x)

となる。

S(x)は入力に応じて選択されたHIUの集合とする。

これは条件付きFFN、Contextual Sparsity、細粒度MoEに近い仕組みである。

⸻

8. Mathematically Bounded Refraction

Core Hypothesis

圧縮された重み表現を、演算対象の選択にも再利用できないかを検証する。

別途巨大なRouterを学習するのではなく、幾何学的表現から計算の寄与を推定する。

Low-Dimensional Screening

残差なしの近似モデルに対して、

a_j = Aj x
b_j = Bj x

を計算する。

各HIUの出力は、

F_hat_j(x) =
    Cj Qjᵀ [SiLU(Qj a_j) ⊙ Qj b_j]

と表現できる。

Qjが正規直交基底であり、その行ベクトルの最大L2ノルムをμ_jとすると、以下の上界が成立する。

||F_hat_j(x)||₂
    ≤ ||Cj||₂ μ_j ||a_j||₂ ||b_j||₂

この上界は、SiLUについて |SiLU(z)| ≤ |z| が成立することなどから導出できる。

Error-Bounded Transmission

各HIUの寄与の上界をU_j(x)とする。

省略する集合Tについて、

Σ U_j(x) ≤ ε, j ∈ T

を満たす場合、圧縮されたFFNにおける省略誤差はε以下になる。

Total Approximation Error

元のFFNに対する誤差は、少なくとも以下に分離する。

* 幾何学的圧縮による近似誤差
* HIUを透過することによる省略誤差
* 量子化による数値誤差
* 有限精度演算による丸め誤差

概念的には、

Total Error
    ≤ Encoding Error
    + Transmission Error
    + Numerical Error

となる。

実際には、各項の定義と適用対象を揃え、誤差の二重計上を避ける。

Residual-Aware Bound

圧縮前後の重み行列の差分ノルム、入力ノルム、SiLUのLipschitz定数などを利用して、近似誤差の上界を研究する。

局所的なFFN出力の誤差上界が得られても、モデル全体の正答率を保証することはできない。

後続レイヤーによる誤差増幅、Attention、Normalization、Token Samplingの影響を別途評価する。

Limitation

数学的に正しい上界でも、実際の寄与より著しく大きければ、ほとんど計算を透過できない。

上界の厳密さだけでなく、実用的な枝刈り率を評価する。

⸻

9. Progressive Helical Encoding

各HIUを固定された一つの構造として保持するのではなく、必要な品質に応じて段階的に展開できるよう設計する。

Level	Representation
L0	演算なし・完全透過
L1	基本8〜16成分
L2	32成分
L3	64成分
L4	128成分または追加残差
L5	必要に応じた追加反復

構成値は研究候補であり、実際の階層数やランクは実験によって決定する。

入れ子状の正規直交基底を用いる場合、行列の射影による再構成誤差は、基底成分数の増加に伴って非増加になる。

ただし、非線形なFFNの出力誤差や言語モデルのタスク品質まで単調に改善するとは限らない。

各構成を独立して評価し、必要に応じてCross-Compute Self-Distillationによる能力回復を行う。

⸻

10. Helical Genome Codec

Purpose

幾何学的に記述されたHIU、共有基底、連結次元、残差、演算条件を保存する圧縮形式を研究する。

Geometric Intelligence Codec（GIC）の一つの具体的な形式として扱う。

Codec Components

* Shared Primitive Dictionary
* Geometric Basis Registry
* Helical Unit Index
* Local Coefficients
* Transformation Parameters
* Connector Graph
* Progressive Residual Blocks
* Quantization Metadata
* Error Bound Metadata
* Execution Profile
* Compatibility Manifest
* Integrity Checksum

Design Requirements

1. HIU単位でアクセスできること。
2. 全体を復元せずに必要な演算を実行できること。
3. 共有基底を重複して保存しないこと。
4. 基底・係数・残差を段階的に展開できること。
5. 各構造の近似誤差を記録できること。
6. モデルファミリーに依存しない共通構造を持つこと。
7. 実行時に不要な重みの読み出しを回避できること。

初期実装では独自のファイル形式を直ちに開発せず、既存のsafetensors、GGUF、テンソル形式などを利用して検証する。

⸻

11. Theoretical Compression Analysis

Qwen3-0.6BのFFNにおいて、1HIUを128次元と仮定する。

Original Representation

3つの重み行列の合計は、

3 × 128 × 1,024
= 393,216 parameters

となる。

Representation	Size
BF16	768 KiB
理想的な一律4bit	192 KiB

Helical Representation

128次元を16成分の共通基底によって近似する。

係数は、

3 × 16 × 1,024
= 49,152 parameters

となる。

Representation	Size
BF16係数	96 KiB
BF16共有基底	4 KiB
合計	100 KiB
基底が暗黙的な場合	96 KiB ＋ 生成規則

理想的な一律4bitと比較した場合、残差なし・基底込みの理論容量削減率は約47.9%となる。

基底の保存費用を無視できる場合は50%となる。

Whole Model Impact

Qwen3-0.6BではFFNが全パラメータの約44.3%を占める。

すべてのFFNを、理想的な一律4bitに対して50%小さい表現へ変換できれば、モデルの重み全体では約22.2%の追加削減となる。

Constraints

この計算には以下を含んでいない。

* 残差容量
* Connector
* メタデータ
* Router
* 基底生成コスト
* 量子化スケール
* ランタイムの追加容量
* Workspace
* KV Cache
* 品質維持のための追加情報

理論的な容量モデルであり、実際の圧縮成功率や品質を表したものではない。

実験では理想4bitではなく、実際に生成されたGGUF等の総ファイル容量とも比較する。

⸻

12. Theoretical Computation Analysis

Baseline

Qwen3-0.6Bの通常のFFNについて、1トークン・1レイヤーの主要な行列積は、

3 × 1,024 × 3,072
= 9,437,184 MAC

となる。

Helical Screening

全24HIUについて、16次元の係数を計算する場合、

2 × 24 × 1,024 × 16
= 786,432 MAC

となる。

Selected Execution

4HIUを完全に演算する場合、

4 × (1,024 × 16 + 3 × 128 × 16)
= 90,112 MAC

となる。

合計：

786,432 + 90,112
= 876,544 MAC

Metric	Baseline	Helical
FFN MAC	9.437M	0.877M
理論削減率	—	90.7%
演算量比	1.0×	約10.8×

Important Constraints

これは残差なしの低ランク近似を前提とした、主要行列積だけの理論値である。

以下は含まれていない。

* SiLU
* 要素ごとの乗算
* ノルム計算
* 選択・分岐・データ移動
* 基底生成
* Connector
* Attention
* Normalization
* メモリ転送
* 追加学習

また、基底を16成分に縮約したことによる削減と、24HIU中4HIUだけを実行したことによる削減を区別する。

同じ低ランク構造ですべてのHIUを実行した場合も必ず比較する。

MAC数の削減を実測の高速化倍率とみなさない。

Shared Screening

すべてのHIUについてAjおよびBjを読み込む必要がある場合、透過によるメモリ転送削減は限定的になる。

そのため、事前評価にも共通の射影を利用できる構造を追加検討する。

z = P_shared x
a_j = A'_j z
b_j = B'_j z

この場合、共通射影の結果から各HIUの寄与を推定できる。

ただし、共有射影による情報損失と追加コストを評価する。

⸻

13. Refractive Execution Policy

推論時の制御を以下の順序で実行する。

1. 入力の共通内部表現を計算する。
2. 低次元の事前評価を行う。
3. 各HIUの寄与と不確実性を推定する。
4. 誤差予算内で不要なHIUを透過する。
5. 必要なHIUを低コスト構成で実行する。
6. 必要に応じて基底・残差・精度を追加する。
7. グローバルな残差経路へ出力を統合する。
8. 品質条件を満たさない場合は追加計算を行う。

Scheduling Variables

* Active Helical Units
* Active Dimensions
* Basis Rank
* Quantization Precision
* Residual Budget
* Connector Dimension
* Recurrent Depth
* Branch Count
* Verification Budget
* Memory Budget

Risk-Bounded Policy

局所誤差を厳密に評価できる場合は、数学的上界によって計算を省略する。

厳密な判定が困難な場合は、校正された推定器を用いる。

数値、否定、論理条件、固有名詞、ツール引数など、小さな変化でも重大な結果につながる処理については、誤棄却の影響を独立して評価する。

不確実性が高い場合には透過せず、通常演算へ切り替える。

⸻

14. Integration with Existing ORIGAMI Concepts

今回の研究は、既存の研究領域を統合する横断的なResearch Trackとして扱う。

暫定名称をHRIA Trackとする。

Existing Research	Integration
R01 Semantic Compression	語彙・意味表現の効率化
R02 Geometric Compression	HIUの基底・内在次元の分析
R03 Structural Folding	HIU間の共有構造
R05 Progressive Neural Codec	HIUの段階的な精密化
R06 Adaptive Computation	透過・屈折・精度制御
R07 Personalized Adaptive Optimization	個人別HIU構成・利用分布
R09 Adaptive Runtime	HIUの読み込み・実行制御
R10 Formal Verification	誤差上界・等価性の証明
R11 Adaptive Capability Recovery	圧縮後の能力回復
R13 Learnable Architecture	HIUの接続・構造探索
R14 Adaptive Looped Intelligence	HIUの追加反復
R18 Cross-Compute Self-Distillation	高精度から低精度への能力移転
R19 Recurrent State Compression	内部状態の再利用
R24 Adaptive Speculative Reasoning	投機的なHIU経路探索
R25 Adaptive Branching Looped Intelligence	分岐と反復の統合
R26 Risk-Bounded Compute Scheduling	誤差予算・計算資源の配分
R28 Procedural Weight Encoding	数学的規則によるHIU圧縮
R30 Geometric Intelligence Codec	Helical Genome Codec
R31 Geometric Computing	圧縮構造上の直接演算
R32 Geometric Logic Verification	幾何学的性質の検証

R33以降の独立した研究領域は現時点では追加しない。

HRIAは既存研究を統合する具体的なアーキテクチャ候補である。

⸻

15. Relationship to Existing Architectures

Dense Model

通常のFFNを複数のHIUに分解し、圧縮と動的演算を適用する。

MoE

Expert内部のFFNをHIUへ分割する。

さらにExpert間の共有基底や差分を抽出し、モデル全体の容量削減を研究する。

Expert選択とHIU選択を階層的に組み合わせる。

Looped Transformer

共有Recurrent CoreをHIUへ分割する。

反復ごとに必要なHIU、ランク、精度を変更できるか検証する。

Hybrid Architecture

Attention、Convolution、Linear Attention、SSM等のモデル固有構造を維持しながら、共通する線形演算やFFNへHRIAを適用する。

Diffusion Language Model

反復的な生成処理において、各精密化ステップで必要なHIUを選択する。

既存の生成方式を変更することは初期目標としない。

Model Generality

モデルごとにアーキテクチャが異なるため、すべてのモデルを完全に同一の構造へ変換できるとは仮定しない。

共通する演算単位に対して最適化を適用する。

既存のGate 3に従い、少なくとも2種類のモデルファミリー・合計3モデル以上に対する汎用性を検証する。

⸻

16. Related Work and Differentiation

Existing Research	Relationship
HyperNetworks	重みを生成する規則
SVD-LLM	低ランク行列分解
SliceGPT	内部次元の縮約
AQLM	代表ベクトルによる重み表現
CALDERA	低ランク分解と量子化
Basis Sharing	共通基底の抽出
Tensor Train	連結された低次元テンソル
Monarch	構造化行列演算
D²-MoE	Expert間の共通基底と差分
LorExperts	機能的なExpertグループ化
MatFormer	入れ子型のモデル構造
Mixture-of-Depths	入力に応じた計算省略
Deja Vu	Contextual Sparsity
Router-Tuning	動的な計算経路
LayerSkip	Early Exit・Self-Speculation
In-Context Weights	重みと実行構造の分離
Weight Edit Files	表現空間間の能力改善移植
Basil TSD	反復計算の自己蒸留

これらと個別技術が重複することを認識する。

Potential Differentiation

HRIAの差別化仮説は以下の統合にある。

Functional Dimension Reordering + Geometric Encoding + Error-Bounded Refraction + Direct Computation

機能的な次元配置、数学的規則による圧縮、圧縮表現を利用した演算選択、完全復元を必要としない演算を、一つの構造として設計する。

特に以下を検証する。

* 圧縮基底を計算選択にも使用することで、追加Routerの費用を削減できるか。
* 共有基底の演算結果を複数HIUで再利用できるか。
* 段階的な精密化と誤差制御を同一構造で実現できるか。
* 個人の利用分布に合わせてHIUを物理的に再構成できるか。
* 既存量子化や条件付き計算よりも、実機で優れたPareto frontierを構築できるか。

これらは未検証の差別化仮説であり、新規性が確立済みという意味ではない。

⸻

17. Reference Materials

Weight Representation

* HyperNetworks
    https://arxiv.org/abs/1609.09106
* AQLM
    https://proceedings.mlr.press/v235/egiazarian24a.html
* CALDERA
    https://arxiv.org/abs/2405.18886
* Basis Sharing
    https://arxiv.org/abs/2410.03765
* SliceGPT
    https://github.com/microsoft/TransformerCompression
* LowRankArena
    https://huggingface.co/Duke-CEI-SVD/LowRankArena

Structured Computation

* Monarch
    https://arxiv.org/abs/2204.00595
* MatFormer
    https://arxiv.org/abs/2310.07707
* Mixture-of-Depths
    https://arxiv.org/abs/2404.02258
* Deja Vu
    https://proceedings.mlr.press/v202/liu23am.html
* Router-Tuning
    https://arxiv.org/abs/2410.13184
* LayerSkip
    https://github.com/facebookresearch/LayerSkip

Architecture and Learning

* In-Context Weights
    https://dangxingyu.github.io/in-context-weights/
* Weight Edit Files
    https://kohsukeide.github.io/blog/posts/weight-edit-files/
* Basil
    https://github.com/Rhine-AI-Lab/basil

これらは従来のORIGAMI構想および関連調査で挙がった参考資料である。

実験開始前に、最も近い先行研究の数式、実装、評価条件を確認する。

⸻

18. HRIA Kill Tests

既存の研究方針に従い、大規模な実装の前に、個別の研究仮説を低コストで検証する。

HRIA-01 — Structural Regularity Analysis

Qwen3-0.6BのFFN重みとActivationを対象に、幾何学的な規則性を分析する。

* Singular Value Spectrum
* Fourier Energy Spectrum
* Effective Rank
* Intrinsic Dimension
* Activation Covariance
* Co-Activation Graph

ランダム行列やランダムなニューロン配置を対照とする。

HRIA-02 — Functional Dimension Reordering

以下を比較する。

* 元の次元配置
* ランダム配置
* 重みの類似度に基づく配置
* Activationに基づく配置
* 出力への寄与に基づく配置
* 機能的なグラフ分割

整合した置換を適用し、全HIUを実行した場合の出力関数が数値誤差の範囲内で維持されることを確認する。

HRIA-03 — Geometric Encoding

同一の重み行列について、以下を比較する。

* Stock Quantization
* SVD
* Activation-aware SVD
* Local PCA
* Fourier Basis
* DCT
* Random Orthogonal Basis
* Shared Basis
* Quantized Low-Rank Factorization
* Geometric Basis + Residual

同一ランクだけでなく、実際の保存容量を揃えた比較を行う。

基底を選択するための学習データと評価データを分離する。

HRIA-04 — Oracle Refraction

元モデルの各HIUの出力をすべて計算し、実際の寄与を測定する。

理想的な選択器が存在すると仮定した場合に、どの程度のHIUを省略できるか評価する。

* HIU単位の寄与
* 省略後のFFN出力誤差
* Logit分布の変化
* タスク品質
* 入力ごとの必要HIU数

Oracleの結果は実用的なRouterの性能として扱わない。

HRIA-05 — Mathematical Refraction Bound

低次元の圧縮係数から得られる誤差上界を評価する。

* 上界と実際の寄与の比率
* 理論的な透過率
* 実際に透過できたHIU数
* 数値誤差
* 上界計算の費用
* メモリ転送量

数学的に有効でも、判定コストが高すぎる場合や、上界が緩すぎる場合は採用しない。

HRIA-06 — Connector Evaluation

* Connectorなし
* 共有Hidden Stateのみ
* 8次元Connector
* 16次元Connector
* 32次元Connector
* 64次元Connector

追加接続の容量と演算費用を含めて評価する。

Connectorなしより優位性が確認できない場合は、追加構造を採用しない。

HRIA-07 — Progressive Refinement

8、16、32、64成分および残差追加を比較する。

固定ランク構成と動的ランク構成を比較する。

HRIA-08 — Native Execution

Mac mini M4のCPU上で以下を比較する。

* 通常の量子化FFN
* 通常の低ランクFFN
* ブロック分割のみ
* 幾何学的圧縮のみ
* 動的なHIU選択のみ
* 幾何学的圧縮と透過の統合

メモリ帯域幅、Cache、SIMD、Kernel Launch、分岐コストを含めた実行性能を評価する。

HRIA-09 — Cross-Model Generalization

Qwen3-0.6Bで成立した構造を、他のモデルファミリーへ展開する。

候補：

* Qwen3-1.7B
* LFM2.5-230M
* LFM3-1.7B
* Qwen3.5-0.8B
* Llama系SLM
* MoEモデル

各モデルの内部構造と実行環境を確認してから対象を選定する。

Experimental Independence

圧縮、分割、基底共有、ルーティング、Connector、能力回復を同時に変更しない。

各変更による効果を分離できる比較設計を採用する。

⸻

19. Success Criteria

既存の docs/success-criteria.md に定義されたGate 1〜3を引き続き使用する。

過去の失敗判定を再解釈して成功扱いしない。

Gate 1 — Size

既存方式と比較し、同等品質でより小さい表現、または同等容量でより高品質な表現を実現する。

既存のQRによる比較基準の確定を尊重する。

Gate 2 — Quality

元モデルに対する品質低下が事前に定めた許容範囲内であること。

既存のペア比較、信頼区間、PASS / FAIL / INCONCLUSIVEの手続きを維持する。

Gate 3 — Generality

モデルごとの恣意的な手動調整なしに、2種類以上のモデルファミリー、合計3モデル以上へ適用する。

Additional HRIA Evaluation

* Geometric Encoding Error
* Transmission Error
* Bound Tightness
* Active HIU Ratio
* Active Dimension Ratio
* Shared Basis Ratio
* Connector Overhead
* Screening Overhead
* Memory Transfer Reduction
* Peak RAM
* TTFT
* Decode Latency
* Time to Verified Answer
* Energy per Successful Task

追加の合否閾値は実験開始前に事前登録し、Ownerの承認を得る。

理論的な圧縮率やMAC削減率のみを成功条件としない。

⸻

20. Formal Verification with Lean 4

Verification Targets

1. FFNのブロック分解の等価性。
2. ニューロン置換による関数の不変性。
3. 正規直交基底の性質。
4. 行列分解による直接演算の等価性。
5. Connectorのランク上界。
6. HIUの出力寄与の上界。
7. 透過による局所誤差の上界。
8. 圧縮誤差と省略誤差の合成。
9. Progressive Encodingの射影誤差の単調性。
10. 実行予算・最大反復回数の制約。

Verification Boundary

実数上の数式と、有限精度で実行するプログラムの正当性を区別する。

Leanによって局所的な演算の正しさを証明しても、自然言語能力やモデル全体の正答率を保証したことにはならない。

実際のタスク品質は独立した実験によって検証する。

⸻

21. Updated Logical Architecture

Model Optimization

Component	Responsibility
Intelligence Profiler	モデル・Activation・利用分布の分析
Dimension Organizer	次元の機能的な再配置
Helical Encoder	数学的構造・基底・残差への変換
Structural Folder	共通構造の抽出
Connector Optimizer	連結次元・接続構造の探索
Capability Recovery	圧縮後の能力回復
Architecture Search	実機制約に応じた構成探索

Representation

Component	Responsibility
Geometric Intelligence Codec	幾何学的情報表現
Helical Genome Codec	HIU単位の保存・参照
Intelligence Patch	能力改善差分
Progressive Residual	段階的な情報精密化

Runtime

Component	Responsibility
Refractive Gate	演算の必要性の事前評価
Helical Scheduler	HIUの選択と計算予算配分
Geometric Kernel	圧縮表現上での直接演算
State Manager	状態・共有演算の再利用
Verifier	数値誤差・実行結果の検証
Homeostatic Controller	RAM・電力・速度・品質の制御

これらは論理的な責務である。

初期段階からすべてを独立したクラス、ライブラリ、サービスとして実装する必要はない。

⸻

22. Development Priority

現行の開発計画を中断しない。

P0 — Existing Research Foundation

* QRによる比較基準の確立
* R01語彙圧縮
* 既存評価基盤の維持
* 実験条件と成果の再現性確保

P1 — HRIA Feasibility

* 重みの幾何学的分析
* 機能的な次元再配置
* 基底表現の比較
* 同一容量での圧縮誤差比較
* Oracleによる透過可能量の推定

P2 — Mathematical Refraction

* 低ランク構造による寄与の事前評価
* 誤差上界の検証
* HIUの動的選択
* 圧縮前後の品質評価
* Connectorの追加効果

P3 — Hardware-Aware Execution

* 圧縮状態の直接演算
* CPU CacheとSIMDの最適化
* 共有基底演算
* 段階的な精密化
* Leanによる数学的検証

P4 — Adaptive Intelligence

* 個人別HIU構成
* 利用履歴による計算経路の最適化
* 能力回復・自己蒸留
* Looped Transformerとの統合
* 投機的推論との統合

P5 — General Architecture

* 複数モデルへの汎用展開
* MoE Expert Folding
* 専用Codec
* 統合Runtime
* 低RAM環境での実用性評価

各段階への移行は、先行段階の実験結果によって判断する。

⸻

23. Non-Goals

* DNAの物理構造そのものをデジタル計算機内に再現すること。
* 光学コンピューターや量子コンピューターを必須とすること。
* 任意の高次元情報を少数の螺旋パラメータで損失なく表現すること。
* 同一ランクのSVDより常に高精度な線形近似を実現すること。
* すべてのモデルを無条件に同じ構造へ変換すること。
* MAC削減率を実行速度の改善率として扱うこと。
* 局所誤差上界によって自然言語の正しさを保証すること。
* 必要な基底、残差、メタデータ、Runtimeの容量を無視すること。
* 既存研究の再実装自体を独自の成果とすること。
* 有効性が未確認の専用Codec・Runtimeを先に開発すること。

⸻

24. Instructions for Development Agents

1. 既存のORIGAMI Concept v0.1〜v0.5を維持する。
2. HRIAを既存研究領域にまたがる統合Research Trackとして追加する。
3. 現在進行中のQR、R01、既存Kill Testを中断しない。
4. 最初は実際の重みとActivationの数値解析を行う。
5. 螺旋の周期性を前提とせず、SVD、Fourier、DCT、Local PCA等を比較する。
6. 機能的な次元再配置と圧縮効果を独立して評価する。
7. 圧縮基底と計算選択の共同利用を中核仮説とする。
8. Oracleによる上限評価を行い、実用的な計算削減の余地を確認する。
9. 数学的な誤差上界の有効性と厳密さを検証する。
10. 基底、Connector、残差、メタデータの総容量を計測する。
11. 実機ではスループットだけでなく、タスク完了時間、RAM、エネルギーを評価する。
12. 既存手法に対する優位性が確認されない場合は採用しない。
13. 先行研究と独自仮説、数学的定理、実験結果を区別する。
14. 未検証の理論値を実測成果として報告しない。
15. 新たな合否条件や既存研究の再開はOwnerの承認を得る。

⸻

25. Updated Research Identity

ORIGAMIは、知能を構成する情報の記述方法、保存構造、演算経路、学習方法を共同で最適化する自己適応型AIアーキテクチャである。

HRIAでは、高次元の知能空間を独立して圧縮・実行可能な構造へ分解する。

機能的に関連する次元を集約し、数学的な規則、共有基底、連結次元、残差によって保持する。

入力に対して必要な構造だけを選択し、不要な演算を透過する。

品質が不足する場合には追加成分を展開し、必要な部分だけを精密化する。

最終目標は、既存の知能を少ない情報量で記述するだけでなく、その圧縮された記述自体から、必要な計算を決定できるようにすることである。

Encode Intelligence as Geometry.

Connect Dimensions as Structure.

Transmit through Unnecessary Computation.

Refract toward Relevant Intelligence.

Refine only when Necessary.

知能を幾何学として記述し、次元を構造として連結し、不要な計算を透過し、必要な知能へ屈折し、必要な場合のみ精密化する。

ORIGAMI v0.6のアーキテクチャ全体像

ORIGAMI v0.6

Helical Refractive Intelligence Architecture

Qwen

LFM

Nanbeige

Basil

Intelligence Profiler

重み・Activation・意味・機能的な関連性

Functional Dimension Reordering

関連する次元を同じブロックへ集約

Helical Genome Codec

数学的生成規則

共有基底

局所係数

連結次元

段階的残差

誤差上界

Refractive Intelligence Runtime

Transmission — 透過

Refraction — 屈折

Refinement — 精密化

Reflection — 反復

Dispersion — 分岐

Absorption — 棄却

Adaptive Intelligence & Memory

個人適応・状態再利用・能力回復・Patch Transfer

Continuous Optimization

利用履歴・失敗検出・再配置・再圧縮・再学習

Mathematical Foundation

幾何学・線形代数・情報理論・誤差制御・Lean 4

CPU / NPU

1〜8GB RAM

Local Storage

将来の統合アーキテクチャ。現在実装済みの構成ではない。

理論上の性能を確認する

今回の構造について、基底の数と実行する螺旋数によって理論容量・演算量がどう変化するかを確認できる。

HRIA 理論性能シミュレーター

Qwen3-0.6B・128次元×24HIU・1層のFFN

保持する基底成分数

16/128

演算するHIU数

4/24

係数の保存精度

BF168bit4bit

残差容量（理想4bit比）

0%

演算するHIU：4

透過するHIU：20

1HIUの保存容量

理想4bit

192.0 KiB

HRIA

100.0 KiB

1層の主要MAC数

通常FFN

9.437M

HRIA

0.877M

理論容量削減率

47.9%

理論MAC削減率

90.7%

容量比

1.92倍

演算量比

10.77倍

基底はBF16で保存する仮定。MAC数には残差演算、非線形関数、ノルム計算、ルーティング等を含めない。品質と実測速度は未検証。

今回、特に重視したい研究仮説

従来のモデル圧縮では、主に以下を個別に設計している。

一般的な個別最適化

圧縮器容量削減

Router演算選択

Runtime演算実行

ORIGAMI HRIAの統合仮説

Shared Mathematical Representation

共通の幾何学的構造・基底・係数

同じ表現を使って直接演算する

ここが成立するなら、単に複数の既存圧縮技術を組み合わせるだけではない、ORIGAMI独自の設計上の価値を示せる可能性がある。

研究上の優先順位

仮説	数学的成立性	研究優先度
FFNの等価なブロック分解	証明可能	S
次元の機能的な再配置	置換による等価性は証明可能	S
誤差上界による計算透過	条件付きで証明可能	S
幾何学的な重み圧縮	実データの構造に依存	A
共有基底による事前評価	実験が必要	A
段階的な精密化	射影誤差について証明可能	A
連結次元による知能共有	情報損失の検証が必要	B
個人別の螺旋構造最適化	長期研究仮説	B
潜在空間での分岐・屈折推論	長期研究仮説	C

S〜Cは今回提案する研究優先度であり、既存リポジトリの事前登録された開発順序を変更するものではない。

最終的に目指すもの

ORIGAMIの圧縮対象は、これまでの構想によって6種類に整理できる。

1

Information Compression

情報を少ないbit数で保存する。

2

Structural Compression

重複する構造を共有する。

3

Geometric Compression

高次元情報を数学的構造で表現する。

4

Procedural Compression

情報を生成する規則を保持する。

5

Computational Compression

不要な計算を透過する。

6

Learning Compression

能力改善を蒸留・差分移植によって再利用する。

今回のv0.6は、特にStructural、Geometric、Procedural、Computational Compressionを統合する構想になる。

なお、実際のLLMの重みに螺旋状の規則性が存在するかは未検証。前回の人工行列による数値例についても、再現コードと実験ログを確認できていないため、今回の正式な実証結果には含めていない。リポジトリへの変更も行っていない。

ORIGAMIの中核を、Dynamic Active Parametersからさらに発展させ、Dynamic Geometric Intelligenceへ近づける構想としてv0.6を位置付けたい。