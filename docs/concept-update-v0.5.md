ORIGAMI — Concept Update v0.5

Geometric & Procedural Intelligence Architecture

2026-12-10

0. 本資料の位置付け

注（2026-12-11、編集者追記）: 本文は原文のまま。容量モデルの「10.6倍」には注を付けた（「理論圧縮倍率」の直後）。素の4bit 比では約1.32倍。

本資料はORIGAMI Concept v0.1〜v0.4に対する追加研究構想である。

従来の32領域のうち、v0.4までに定義したR01〜R26の研究方針を維持し、幾何学的な知識表現、数式による重みの記述、基本概念からの知識再構成、幾何学的構造上での直接演算を新たに追加する。

今回の着想は、ビットマップ画像とベクター画像の違いにある。

円を表現するためにすべての座標を保存する必要はなく、中心座標、半径、数式を保持することで表現できる。

同様に、LLM内部のベクトル、重み、Activation、概念間の関係性についても、少数の数学的構造と生成規則によって表現できる可能性を研究する。

ただし、LLMのすべての知能が単純な幾何学的構造に還元できるとは仮定しない。

⸻

1. Vision Update

ORIGAMIを、知能の情報表現、モデル構造、演算方式、生成方式、学習、記憶を統合的に最適化する自己適応型AI基盤として発展させる。

今回、以下の設計原則を追加する。

* 情報そのものではなく、情報を生成する数学的規則を保存する。
* 個別のベクトルを、共有可能な幾何学的構造へ変換する。
* 知識を基本概念、関係性、変換、例外情報に分解する。
* 規則化できる情報と、規則化できない情報を分離する。
* 圧縮された幾何学的構造上で直接計算する。
* 必要な場合のみ、残差や詳細情報を追加する。
* ユーザーの利用分布に応じて幾何学的構造を継続的に最適化する。

Core Question

知能を構成する情報をすべて保存する必要があるのか。

それとも、その知能を再構成するための数学的規則と、規則では表現できない差分だけを保存すればよいのか。

⸻

2. Scientific Foundation

今回の研究では、以下の数学・科学・情報技術を参考にする。

領域	ORIGAMIへの応用
ユークリッド幾何学	距離、球体、直交空間
非ユークリッド幾何学	階層的・非線形な知識表現
多様体理論	高次元空間に存在する低次元構造
微分幾何学	局所的な構造と変形
群論	回転、対称性、変換の共有
位相幾何学	情報の接続性、構造の保存
線形代数	基底、射影、固有値、行列分解
統計物理	粗視化、巨視的構造の抽出
結晶構造	規則性と繰り返し構造
情報理論	圧縮率と情報損失の関係
Minimum Description Length	情報を記述する最小コストの探索
Procedural Modeling	規則に基づく構造生成
Constructive Solid Geometry	基本図形の組合せ
SVG・CAD	数値と変換規則による形状表現
フラクタル圧縮	自己相似構造の再利用
ベクトル量子化	代表ベクトルによる情報圧縮

物理的な形状とLLMの内部表現を同一視するのではなく、数学的に対応付けられる性質を抽出して研究する。

⸻

3. R27 — Geometric Knowledge Representation

Research Hypothesis

知識や概念を独立した高次元ベクトルとして保持する代わりに、幾何学的な領域、基本形状、関係性として表現することで、知識表現に必要な情報量を削減できる可能性がある。

Geometric Primitives

Primitive	Candidate Representation
Point	個別の対象、固有概念
Hypersphere	類似した概念の集合
Hyperrectangle	複数の属性・制約を持つ概念
Cone	方向性、概念の階層
Ellipsoid	異方性を持つ概念分布
Subspace	共通する特徴の集合
Manifold	非線形に変化する概念
Lattice	規則的な関係性
Graph	概念間の接続
Residual	基本構造で表現できない例外

これらは候補となる数学的表現であり、各図形が特定の意味を自然に持つとは仮定しない。

Example

「ボール」という概念を、その概念に関連するすべての情報として保持するのではなく、以下の基本概念から構成する。

* 球体
* 物体
* 転がる
* スポーツ用品
* 弾性
* 材質
* 大きさ
* 用途

サッカーボール、野球ボール、テニスボールなどは、共通する構造と各対象固有の差分によって表現する。

ただし、すべてのボールが弾性を持つ、すべてのボールが完全な球体である、といった誤った一般化は避ける。

共通属性、条件付き属性、例外を区別する。

Research Targets

* Concept Region Learning
* Hyperspherical Embedding
* Box Embedding
* Hyperbolic Embedding
* Geometric Concept Hierarchy
* Concept Intersection
* Concept Separation
* Semantic Distance
* Relation Encoding

⸻

4. R28 — Procedural Weight Encoding

Research Hypothesis

モデルの重みを個別の数値として保存する代わりに、共有基底、代表構造、変換規則、残差を用いて表現することで、保存容量とメモリ転送量を削減できる可能性がある。

Representation

重みベクトルを以下の要素に分解する。

Weight ≈ Primitive + Shared Basis + Local Coordinates + Transformation + Residual

数式としては、例えば以下の形式を候補とする。

wᵢ ≈ cₖ + Bₖzᵢ + εᵢ

* cₖ：代表ベクトルまたは中心座標
* Bₖ：共有部分空間の基底
* zᵢ：個別の低次元座標
* εᵢ：近似残差

Candidate Methods

* PCA
* SVD
* Local PCA
* Mixture of Subspaces
* Vector Quantization
* Additive Quantization
* Tensor Decomposition
* Orthogonal Transformation
* Implicit Neural Representation
* Procedural Matrix Generation
* Symmetry-Based Encoding
* Dictionary Learning

Folding Mechanism

複数の重み行列、Expert、Adapterに共通する構造を抽出し、その構造を一度だけ保持する。

個別の構造については、共通構造に対する変換と残差を保存する。

この仕組みを従来のStructural Foldingへ統合する。

Constraints

重みの分布を球体や楕円体として表現するだけでは、各重みの位置や機能を再現できない。

所属情報、局所座標、変換規則、残差などを含めた実際の保存容量を評価する。

また、生成規則をニューラルネットワークによって表現する場合、その生成ネットワークの容量と計算コストも含める。

⸻

5. R29 — Compositional Intelligence

Research Hypothesis

知識を独立した概念の集合として保持するのではなく、基本概念と変換規則の組合せによって構成することで、知能表現における冗長性を削減できる可能性がある。

Representation

Concept = Base Concept + Transformation + Relations + Exceptions

例：

* 円柱：円と押し出し規則
* 円錐：円と半径の変化規則
* 球体：円と回転規則
* 派生概念：基本概念と属性の追加
* 専門知識：一般知識と専門領域固有の制約

物理的な図形の生成規則と、言語的な意味の生成規則を区別する。

Research Targets

* Compositional Embeddings
* Concept Algebra
* Relational Transformation
* Shared Semantic Basis
* Concept Factorization
* Hierarchical Knowledge
* Concept Reuse
* Exception Encoding
* Symbolic-Neural Integration

Relationship to Existing Research

* Semantic Compression：意味・語彙の冗長性を削減する。
* Geometric Compression：必要な部分空間を抽出する。
* Structural Folding：共通する構造を共有する。
* Adaptive Weight Memory：個人固有の知識を差分として保持する。
* Transferable Intelligence Patch：能力改善を他の構造へ移植する。

Compositional Intelligenceは、これらを知識表現の観点から接続する。

⸻

6. R30 — Geometric Intelligence Codec

Purpose

従来のGGUF等の重み保存形式とは異なる研究対象として、幾何学的構造と生成規則を保持するモデルコーデックを検討する。

暫定名称をGeometric Intelligence Codec（GIC）とする。

Codec Representation

Component	Responsibility
Primitive Dictionary	基本となる幾何学的構造
Shared Basis	複数の構造が共有する基底
Transformation Table	回転、射影、変形、写像
Local Coordinates	個別の構造を表す座標
Relation Graph	概念や構造の関係性
Generation Rules	情報を再構成する規則
Residual Blocks	近似できなかった情報
Precision Metadata	数値精度と復元条件
Error Metadata	誤差や適用条件
Compatibility Metadata	対象モデル・ランタイム

Progressive Restoration

情報を段階的に展開する構造を研究する。

Level 0：基本構造と共有基底

Level 1：局所座標と主要な変換

Level 2：重要な個別差分

Level 3：高精度な残差

Level 4：必要に応じた追加構造

各レベルは、対象モデルがその構成で実行可能なように設計・検証されている必要がある。

単に残差を削除したモデルが正常に動作するとは仮定しない。

Relationship to Image Compression

PNGのような可逆圧縮、JPEG・AVIFのような非可逆圧縮、SVGのような幾何学的記述、動画圧縮のような差分管理を参考にする。

ORIGAMIでは、これらを組み合わせて知能の表現方式を探索する。

Design Principle

モデル全体の完全復元よりも、圧縮表現上で直接演算できる構造を優先する。

ただし、復元を必要とする形式についても、復元コストが小さい場合は候補とする。

⸻

7. R31 — Geometric Computing

Research Hypothesis

幾何学的に圧縮された重みや内部状態を元の高次元表現へ完全に復元せずに計算することで、メモリ転送量と演算量を同時に削減できる可能性がある。

Factorized Computation

例えば重み行列を以下の構造へ変換する。

W ≈ AB + R

通常の演算：

y = Wx

圧縮構造を利用した演算：

y ≈ A(Bx) + Rx

Rは必要に応じて追加する残差であり、その容量と演算コストも評価対象とする。

Research Targets

* Direct Low-Rank Computation
* Shared Basis Computation
* Geometric Projection
* Subspace-Aware Inference
* Sparse Residual Computation
* Progressive Precision
* Transform Reuse
* Geometric Routing
* SIMD-Friendly Representation
* Hardware-Aware Matrix Factorization

Shared Computation

複数のExpertが共通する基底Bを保持している場合、条件が一致する範囲でBxを一度だけ計算し、その結果を複数のExpertで再利用する。

これはAdaptive Speculative ReasoningやAdaptive Branching Looped Intelligenceにも応用できる可能性がある。

ただし、異なる入力、非線形演算、Attention状態を持つ経路について、計算結果を無条件に共有しない。

Runtime Policy

* 完全復元を必要としない計算を優先する。
* CPU CacheやSIMDと相性のよい構造を選択する。
* 基底と残差の読み出し順序を最適化する。
* 同一条件で実行される共通演算を再利用する。
* 圧縮率だけでなく、実測レイテンシを評価する。

⸻

8. R32 — Geometric Logic Verification

Research Hypothesis

知識の一部を幾何学的な関係として表現できれば、論理的な性質や関係性を数学的に検証できる可能性がある。

Candidate Relationships

Logical Relationship	Geometric Representation
Subclass	領域の包含
Intersection	領域の共通部分
Disjointness	領域の非交差
Similarity	距離・角度
Transformation	写像
Attribute Constraint	部分領域への制限
Hierarchy	入れ子構造
Equivalence	等価性が定義された構造

例えば、2つの閉球について中心間距離と半径の条件から包含関係を証明する。

Lean Formal Verification Candidates

* 球体・領域の包含関係
* 領域の交差・非交差
* 座標変換による距離保存
* 直交射影の性質
* 基底変換の等価性
* 行列分解による直接演算の等価性
* 近似誤差の上界
* 残差追加による再構成誤差
* 圧縮表現のメモリ上限
* 共有演算の正当性
* 幾何学的な枝刈り条件

Limitation

幾何学的関係を証明できても、その領域が現実世界の概念を正しく表現していることまでは証明できない。

数学的な構造の正しさと、意味的な対応関係の正しさを区別する。

意味的な妥当性についてはデータセットとタスク評価によって検証する。

⸻

9. Mathematical Foundation Update

Minimum Description Length

ORIGAMIの圧縮目標を、単純なパラメータ数の最小化から、知能を記述する総情報量の最小化へ拡張する。

以下を独立して計測する。

* 基本構造の記述容量
* 共有基底の容量
* 生成規則の容量
* 変換情報の容量
* 個別座標の容量
* 残差の容量
* メタデータの容量
* 実行機構の容量

記述規則そのものが巨大になった場合、圧縮による利益が失われる。

Rate-Distortion Optimization

対象タスクに対する品質低下を制約した上で、知能の記述に必要な情報量を削減する。

重みの再構成誤差だけではなく、以下を評価対象とする。

* Activationの再構成誤差
* Logit分布の変化
* 意味理解能力
* タスク成功率
* 推論能力
* 重要な事実・条件の保持
* ユーザーに対する実用性

Multi-Objective Optimization

幾何学的構造の複雑さ、記述容量、演算コスト、メモリ使用量、エネルギー、レイテンシ、品質を共同で最適化する。

最小のモデルが最も高速とは限らないため、実機評価を必須とする。

⸻

10. Integration with Previous Architecture

Structural Folding

共有する図形、基底、変換規則を発見し、重複するモデル構造を削減する。

Progressive Neural Codec

基本構造と残差を階層化し、必要な精度へ段階的に展開する。

Adaptive Capability Recovery

幾何学的近似によって失われた能力を測定し、OPDやQADなどを用いて回復する。

Learnable Architecture

幾何学的な表現と、その表現を処理する演算構造を共同で探索する。

Adaptive Weight Memory

ユーザー固有の概念や知識を、共通構造に対する追加の差分として保持する。

Transferable Intelligence Patch

異なるモデルの表現空間を対応付け、幾何学的な変換によって能力改善の移植を研究する。

Adaptive Speculative Reasoning

複数の推論経路について、共通する内部表現を再利用し、必要に応じて個別の状態へ分岐する。

Cross-Compute Self-Distillation

高精度な幾何学的構造を利用した計算から、より小さい構造で同等のタスクを処理できるよう能力を蒸留する。

Personalized Adaptive Optimization

ユーザーのActivation分布から、頻繁に使用する幾何学的構造を特定し、常駐構造と拡張構造を最適化する。

⸻

11. Updated Logical Components

Component	Responsibility
Geometry Profiler	重み・Activation・Embeddingの幾何学的解析
Primitive Extractor	基本構造・共有基底の抽出
Transform Engine	座標変換・部分空間の対応付け
Concept Composer	基本概念と関係性の構成
Procedural Encoder	生成規則と残差への変換
Geometric Codec	幾何学的圧縮表現の保存
Geometric Kernel	圧縮表現上での直接演算
Geometric Verifier	数学的性質・制約の検証

これらは論理的責務として定義する。

既存のProfiler、Compiler、Codec、Runtime、Verifyとの統合を優先し、新たなサービスやリポジトリへの過剰な分割を避ける。

⸻

12. Additional References

Geometric Knowledge Representation

* EL Embeddings
    https://www.ijcai.org/Proceedings/2019/845
* BoxE
    https://proceedings.neurips.cc/paper/2020/hash/6dbbe6abe5f14af882ff977fc3f35501-Abstract.html
* Concept2Box
    https://arxiv.org/abs/2307.01933
* Poincaré Embeddings
    https://arxiv.org/abs/1705.08039
* The Geometry of Concepts
    https://arxiv.org/abs/2410.19750

Weight Representation

* AQLM
    https://proceedings.mlr.press/v235/egiazarian24a.html
* SliceGPT
    https://github.com/microsoft/TransformerCompression
* Theta
    https://huggingface.co/collections/weightspacelabs/theta

Transformation & Capability Transfer

* In-Context Weights
    https://dangxingyu.github.io/in-context-weights/
* Weight Edit Files
    https://kohsukeide.github.io/blog/posts/weight-edit-files/

各研究はORIGAMIの構想に対する参考技術である。

幾何学的構造によるLLM全体の圧縮や、統合後の性能改善が実証されているという意味ではない。

⸻

13. Additional Experiments

既存のE00〜E28は維持する。

以下の実験を研究バックログに追加する。

ID	Experiment
E29	QwenのEmbedding空間の内在次元分析
E30	FFN重みの幾何学的分布分析
E31	タスク別Activationの幾何学的構造分析
E32	PCA・SVD・Local PCAによる圧縮比較
E33	球体・楕円体・局所部分空間による近似
E34	共有基底と変換規則による重み圧縮
E35	残差の段階的追加による精度回復
E36	圧縮表現上の直接行列演算
E37	幾何学的な知識表現と通常Embeddingの比較
E38	概念の組合せによる未知概念の再構成
E39	個人別Activation分布による部分空間最適化
E40	幾何学的構造とNext-Token Diffの統合
E41	幾何学的な共通演算の再利用
E42	Leanによる幾何学的演算の形式検証

Initial Experiment

初期の研究対象は引き続きQwen3-0.6Bとする。

最初からモデル全体を幾何学的表現へ変換しない。

Embedding、FFN重み、Activationを独立して分析する。

特に以下を確認する。

1. 低次元部分空間によってどの程度の情報を保持できるか。
2. 単一の部分空間より複数の局所部分空間が有利か。
3. 共有基底の追加コストを含めても容量が削減されるか。
4. 同一容量の通常量子化や低ランク近似より品質が高いか。
5. 元の重みを復元せずに直接演算できるか。
6. 実機でメモリ転送量と推論時間が減少するか。
7. 圧縮後に重要なタスク能力を維持できるか。

Experimental Baselines

* 元モデル
* 通常の4bit量子化
* 混合精度量子化
* PCA
* SVD
* K-means
* Product Quantization
* Additive Quantization
* 構造化Pruning
* DEIM型FFN縮約
* Local Subspace Encoding

既存方式より複雑な幾何学的構造を採用する場合は、追加される複雑性に見合う改善を示すこと。

⸻

14. Benchmark Update

従来の品質、メモリ、速度、電力の指標に以下を追加する。

Representation Metrics

* Intrinsic Dimension
* Effective Rank
* Reconstruction Error
* Subspace Approximation Error
* Shared Basis Ratio
* Primitive Count
* Transformation Count
* Residual Size
* Total Description Length
* Compression Ratio

Computation Metrics

* Direct Computation Ratio
* Reconstruction Overhead
* Shared Computation Ratio
* Memory Transfer Volume
* Cache Miss Rate
* FLOPs per Task
* Energy per Successful Task

Knowledge Metrics

* Semantic Preservation
* Concept Classification Accuracy
* Relation Prediction Accuracy
* Compositional Generalization
* Exception Preservation
* Factual Accuracy
* Cross-Task Regression

Evaluation Policy

Activationのエネルギー保持率を、そのまま知能の維持率として扱わない。

幾何学的な再構成精度が高くても、実際の推論品質が低下する可能性を考慮する。

また、可視化のための2次元・3次元射影だけで、高次元空間に球体や多様体の構造が存在すると判断しない。

⸻

15. Development Priority

P0 — Research Foundation

* 再現可能な実験環境
* ベースラインモデル
* Activation計測
* 数学的分析
* 実機ベンチマーク
* 評価データセット

P1 — Geometric Analysis & Structural Compression

* PCA・SVD
* DEIM
* 内在次元推定
* FFN縮約
* 局所部分空間の分析
* 圧縮感度の測定

P2 — Geometric Representation & Recovery

* 共有基底
* 局所座標
* 変換規則
* 残差圧縮
* 通常の知識蒸留
* Capability-Aware Recovery
* 幾何学的構造と量子化の統合

P3 — Direct Geometric Computation

* 圧縮構造上での直接演算
* 共通基底演算の再利用
* Hardware-in-the-Loop Optimization
* Leanによる形式検証
* Progressive Geometric Codec

P4 — Compositional & Personalized Intelligence

* 概念の組合せ
* 個人別部分空間
* Adaptive Weight Memory
* Geometric Routing
* 動的な構造展開
* 投機的推論との統合

P5 — Advanced Intelligence Representation

* 非線形多様体表現
* Procedural Weight Generation
* 幾何学的な潜在推論
* モデル間の共通知能表現
* 大型MoEへの適用
* 統合Runtime

既存のFFN縮約研究を中断しない。

新しい幾何学的研究は、現在のGeometric CompressionとStructural Foldingの自然な拡張として進める。

⸻

16. Explicit Non-Goals

* LLMのすべての知識を単純な図形へ変換すること。
* 高次元空間の任意の情報を損失なく低次元化すること。
* 2次元・3次元の可視化だけに基づく構造圧縮。
* 任意の意味関係を数学的に証明できると仮定すること。
* 図形の重なりを量子的重ね合わせと同一視すること。
* 保存容量だけを削減し、推論時の費用を無視すること。
* 復元コストを無視した圧縮倍率の最大化。
* すべての研究仮説の同時実装。

⸻

17. Instructions for Development Agents

* v0.1〜v0.4の構想と既存コードベースを確認する。
* R27〜R32およびE29〜E42を研究バックログとして追加する。
* 既存Profilerを利用して重みとActivationの幾何学的分析を行う。
* 最初は通常のPCA、SVD、局所部分空間を比較対象とする。
* 幾何学的な知識表現と重み圧縮を別の研究課題として管理する。
* 圧縮表現上で直接演算できる方式を優先する。
* 生成規則、基底、残差、メタデータを含む総容量を報告する。
* 再構成誤差だけでなく実際のタスク品質を測定する。
* 仮説、先行研究の実績、独自の実証結果を明確に区別する。
* 既存方式より有利でない場合は、その方式を採用しない。
* 数学的に保証できる性質をLeanで段階的に形式化する。
* 既存実装の大規模な変更は、比較実験による有効性確認後に行う。

⸻

18. Updated Research Identity

ORIGAMIは、知能の表現、構造、計算、生成、記憶、学習を統合的に最適化する研究開発基盤である。

今回の更新により、知能を固定された巨大な数値集合として扱うだけでなく、基本構造、数学的規則、変換、関係性、残差から構成される情報構造として扱う。

規則的な情報は数学的表現へ変換し、規則化できない情報は残差として保持する。

必要な場合のみ詳細な情報を展開し、可能な限り圧縮された構造上で直接計算する。

最終目標は、RAM 1〜8GB程度の小型環境において、対象タスクの品質を維持しながら、知能の記述容量、計算量、メモリ転送量、消費エネルギー、実行時間を最小化することである。

Represent Intelligence as Structure.
Compress Information into Rules.
Compute without Full Reconstruction.
Refine only when Necessary.

知能を構造として表現し、情報を規則へ圧縮し、完全復元せずに計算し、必要なときだけ精密化する。

更新後のORIGAMI全体像

ORIGAMI v0.5

Self-Optimizing Intelligence Architecture

Foundation Models

Qwen / Nanbeige / LFM / Basil

Intelligence Profiler

意味・語彙

Activation

重み・Expert

幾何学的構造

個人の利用分布

ハードウェア特性

ORIGAMI Compiler

Semantic Compression

意味・語彙の最適化

Geometric Compression

次元・部分空間の縮約

Structural Folding

共有構造・重みの折り畳み

Procedural Encoding

情報を数学的規則へ変換

Architecture Search

効率的な演算構造を探索

Capability Recovery

蒸留・能力回復・Patch Transfer

Geometric Intelligence Codec

Primitive + Basis + Transform + Relation + Residual

Adaptive Intelligence Core

幾何学的直接演算

Looped Transformer

動的次元・精度

投機的並列推論

推論経路の早期棄却

Block Diffusion

状態・演算再利用

Decision Model

Adaptive Memory & Intelligence Patch

KV・潜在状態・知識DB・重み記憶・能力改善差分

Personal Intelligence

会話・推論・知識・自律行動

Continuous Self-Optimization

利用履歴 → 構造分析 → 再圧縮 → 能力回復 → 品質検証

Mathematical Foundation

線形代数・幾何学・確率論・情報理論・物理学・Lean 4

CPU/NPU

1〜8GB

Storage

ORIGAMIの全32研究領域

ID	Research Pillar
R01	Semantic Compression
R02	Geometric Compression
R03	Structural Folding
R04	Stochastic Computing
R05	Progressive Neural Codec
R06	Adaptive Computation
R07	Personalized Adaptive Optimization
R08	Cognitive Architecture
R09	Adaptive Runtime
R10	Formal Verification
R11	Adaptive Capability Recovery
R12	Hardware-in-the-Loop Optimization
R13	Learnable Architecture
R14	Adaptive Looped Intelligence
R15	Adaptive Weight Memory
R16	Non-Autoregressive Decision Architecture
R17	Adaptive Generation Architecture
R18	Cross-Compute Self-Distillation
R19	Recurrent State Compression & Reuse
R20	Task-Aware Structural Merging
R21	Resource-Efficient Training
R22	Transferable Intelligence Patch
R23	Intelligence Patch Codec
R24	Adaptive Speculative Reasoning
R25	Adaptive Branching Looped Intelligence
R26	Risk-Bounded Compute Scheduling
R27	Geometric Knowledge Representation
R28	Procedural Weight Encoding
R29	Compositional Intelligence
R30	Geometric Intelligence Codec
R31	Geometric Computing
R32	Geometric Logic Verification

今回の更新で最も重要な数学的課題

今回のアイデアを取り込むことで、ORIGAMIに**最小記述長原理（Minimum Description Length）**を明示的に導入できる。

モデルの情報をどこまで短い数学的記述に置き換えられるかという問題になる。

\begin{aligned}
L_{\mathrm{total}}={}&L_{\mathrm{primitive}}\\
&+L_{\mathrm{basis}}\\
&+L_{\mathrm{rules}}\\
&+L_{\mathrm{coordinates}}\\
&+L_{\mathrm{residual}}\\
&+L_{\mathrm{metadata}}
\end{aligned}

この総記述長を、品質・メモリ・速度・エネルギーの制約下で最小化する。

Geometric Codec 理論容量モデル

10,000個の1,024次元ベクトルをFP32で保存する場合共有部分空間の数

141664

保持する部分空間の次元

32

残差の保存容量（元の重みに対する割合）

5%

元の表現

40.96 MB

幾何学的な圧縮表現

3.87 MB

共有基底・中心座標

0.54 MB

個別座標・所属情報

1.28 MB

残差

2.05 MB

理論容量削減率

90.5%

理論圧縮倍率

10.6倍

注（2026-12-11 再レビュー、編集者追記。上の本文は原文のまま）: 10.6倍は fp32 比。素の4bit 比では約1.32倍（Q4_K_M 比では約1.5〜1.6倍）。本プロジェクトの主張には使わない。research-backlog.md の Dropped 3 を参照。

共有基底と局所座標で近似できると仮定した容量モデル。残差の必要量、品質、追加の符号化情報、演算コストは実験によって決定する。実測値ではない。

これまでの構想の進化

Version	主要な変更
v0.1	数学・物理・化学に基づく知能圧縮
v0.2	構造学習・能力回復・ハードウェア協調設計
v0.3	Diffusion・自己蒸留・計算状態の再利用
v0.4	能力改善の移植・投機的推論・動的な枝刈り
v0.5	幾何学的知能表現・生成規則・直接演算

今回追加したR27〜R32は研究仮説であり、既存実装の確認や実証実験はまだ行っていない。特に幾何学的な知識表現と実際のLLMの重み圧縮は、別々に検証する必要がある。

ただ、今回のv0.5によって、ORIGAMIが追求する圧縮の対象はより明確になった。

1

Information Compression

情報を少ない数値で表現する。

2

Structural Compression

重複する構造を折り畳む。

3

Geometric Compression

少数の数学的構造で情報を表現する。

4

Procedural Compression

情報を生成する規則へ置き換える。

5

Computational Compression

正解に到達するまでの計算を削減する。

6

Learning Compression

有効な学習結果を差分として再利用する。

長期的には、現在のLLMがラスター画像のように大量の数値を保持している部分を、SVGのような数学的な記述へ変換できないかを研究する。

知能そのものを保存するのではなく、知能を成立させる構造と規則を保存する。

これをORIGAMI v0.5の中心的な追加思想としたい。