# 구현 결정 및 변경 내역

## 원래 설계 / 적용 구현 / 이유

| 원래 설계 | 적용 구현 | 이유 |
|---|---|---|
| Industrial Amazon 2023와 기존 전처리·CLIP 재사용 | Industrial 기본값과 smoke는 저장소의 5-core v2 JSONL 및 aligned CLIP NPZ를 사용한다. 세 JSONL을 합친 뒤 최종 시간 분할을 적용한다. 원본 JSONL 및 full CLIP도 경로 설정으로 연결할 수 있다. | 배포된 실제 상호작용 및 임베딩을 바로 재사용하면서 최종 cold·fit·U split을 독립적으로 만든다. 이 경우 cold 기준 시각은 5-core 입력 전체의 시각 범위다. |
| RCH의 기존 P1/P2 Q_B | 기존 weighted Newman modularity 수식을 `teacher/modularity.py`로 옮겼다. 같은 co-purchase weight (count / sqrt(deg_i deg_j))를 각 parent의 U1/U2 train에 적용한다. | 기존 계산을 유지하면서 discrete-MI 실험 모듈과 의존성을 제거한다. |
| 최소 λ 선택 및 depth별 Holm | 같은 depth에서 평가한 모든 parent × λ의 permutation p값을 함께 Holm 보정한다. 이후 보정 p값과 R을 모두 통과한 최소 λ를 선택한다. | λ 후보를 여러 번 검정하므로 depth별 보정 범위에 후보 전체를 포함한다. |
| 최대 10회 argmax 재배정 | 동일 라벨, 최소 child 크기 미달, 또는 새 OOF 점수로 계산한 (J_λ) 비증가에서 반복을 종료하고 직전 라벨을 유지한다. U1 관측이 없는 val 아이템은 R 표본에서 제외한다. | 재배정이 목적함수를 항상 증가시키지는 않는다. 관측 없는 val 아이템은 행동만으로 centroid 라벨을 정할 근거가 없다. |
| 기존 quantizer 재사용 | 이전 residual 양자화 및 순차 K-means 초기화 구조를 따르고, 새 MLP branch·Euclidean codebook/commitment·STE·pre-quantization residual loss를 구현했다. | 기존 `ResidualVQ`는 cosine 정규화·post-quantization hard code 예측과 결합되어 있다. |
| Parent 단위 배치 | Tree warmup 이후 epoch마다 parent depth를 순환하며 해당 parent의 아이템을 같은 배치에 우선 배치한다. 대상 depth가 짧은 fit 아이템 또는 item-val은 loss mask로 판별하고 reconstruction에 참여한다. | 깊이별 sibling을 함께 뽑으면서 전체 warm 아이템 reconstruction을 유지한다. |
| T5/TIGER 재사용 또는 HuggingFace T5 | 저장소에 생성 추천 T5가 없어 HuggingFace T5를 초기화하고 5-token SID와 EOS을 출력하도록 학습한다. Beam search는 trie가 허용하는 경로만 확장한다. Smoke는 1층·hidden 32를 쓴다. | 토큰 모델과 기존 코드를 분리하고 CPU smoke 비용을 줄인다. Industrial 기본값은 4층·hidden 128이다. |
| Validation NDCG@10 및 warm/cold test | 체크포인트는 warm valid 목표와 warm 후보만 사용한다. 테스트는 정적 warm+cold 전체 후보 집합에서 두 정답 그룹에 같은 방식으로 점수를 낸다. 두 평가 모두 warm train history를 사용한다. | Valid 단계에서 cold interaction을 사용하지 않고, test에서 본 warm과 cold 아이템을 한 catalog에서 경쟁시킨다. |
| Ablation | `global_negative`는 다른 parent의 아이템을 negative 후보로 추가하고 prefix 조건은 유지한다. `text_only`는 tokenizer의 vision 경로와 vision reconstruction을 제거하며 teacher는 동일하게 유지한다. | Ablation이 바꾸는 개별 요소를 고정한다. |
| 재실행 | 각 단계는 프로젝트 결과 디렉터리의 파일과 완료 표식을 확인하고 동일 설정이면 건너뛴다. 동일 run을 잠금으로 직렬화하고 상위 단계를 다시 만들면 하위 완료 표식을 지운다. | 중단된 실행과 산출물 재사용을 지원한다. |

## Smoke 피드백 반영

| 원래 설계 | 적용 구현 | 이유 |
|---|---|---|
| CLIP 입력과 K-means 초기화 | Text/image 행별 L2 정규화를 학습과 SID 생성에 공유한다. 누락 이미지의 zero vector는 그대로 유지한다. Tokenizer lr은 0.0001로 낮췄다. | 기존 CLIP은 이미 단위 노름에 가까웠고, 이전 smoke에서 학습 후 codebook 붕괴를 확인했다. |
| Codebook 사용률 유지 | 매 epoch 마지막 encoder로 warm 아이템을 다시 인코딩한다. 각 level의 미사용 코드만 현재 residual로 교체하고 해당 코드의 AdamW 모멘트를 초기화한다. 앞 level을 교체한 뒤의 residual로 다음 level을 검사한다. | 학습 도중 여러 가중치 상태에서 모은 code usage만으로 저장 시점의 dead code를 판별할 수 없다. |
| Depth별 Holm, permutation 200회 | Permutation 10,000회, Holm family는 유지한다. | 최대 depth 3에서 parent×λ 후보가 최대 `8²×4 = 256`개다. 최소 p값 `1/10001`은 가장 엄격한 기준 `0.05/256`보다 작다. |
| 전체 warm valid의 epoch별 평가 | 최대 3,000명을 한 번 seed로 샘플링하고 첫·마지막 및 매 2 epoch 평가에 같은 표본을 사용한다. | 평가 비용을 제한하면서 체크포인트의 NDCG@10을 같은 사용자 표본에서 비교한다. 최종 test는 전수 평가한다. |

## Teacher 품질 보완 (v3)

| 문제 (v2) | 적용 구현 | 이유 |
|---|---|---|
| Raw 이진 U–I SVD + eigengap → root가 거의 항상 k=2, 인기도 축으로 분할 | 차수 정규화 U–I SVD(spectral co-clustering)와 NJW 행 정규화. 정규화 spectrum에서 eigengap. Root는 k 4–8, 하위는 2–8 범위. | 사전실험(P1)에서 통과한 split은 정규화 co-purchase spectral 분할이었고 root k=4였다. 실제 Industrial 상호작용에서 root U2 Q_B가 0.24(k=2) → 0.29(k=5)로 올랐다. |
| Content classifier가 표준화 없이 C=1 | Content를 L2 정규화 후 warm 아이템으로 fit한 PCA 128차원으로 줄이고, StandardScaler + logistic regression. C는 parent마다 {0.01, 0.1, 1}에서 inner split으로 선택. 확률은 1e-6 smoothing, prior는 Laplace smoothing. | 정규화된 CLIP은 값이 작아 C=1에서 과도하게 규제되어 R이 낮아진다. smoothing 없이 R이 −216처럼 발산하는 경우를 확인했다. |
| R > 0, p_holm만으로 채택 → Q_B 0.027짜리 약한 split도 채택 | Q_B ≥ 0.02, R ≥ 0.02, R bootstrap 95% 하한 > 0을 함께 요구. | 효과 크기 없는 split이 tree를 깊게만 만들고 guidance 품질을 낮춘다. 사전실험 depth 3의 R(≈0.035)이 기준을 통과할 수 있는 수준이다. |
| U1 행동이 없는 fit 아이템이 K-means에서 임의 군집 | 해당 아이템은 behavior 군집 학습에서 빼고 content classifier 예측 라벨을 부여. | 행동 근거 없는 아이템이 split 품질을 흐리지 않게 한다. |
| Permutation 10,000회 전수 계산 | p가 α를 넘는 것이 확정되면 조기 종료. | 통과할 수 없는 후보의 계산을 줄인다. 통과 후보는 10,000회 전수 계산. |
| Tokenizer batch가 parent로만 묶여 level 2–3 anchor가 거의 없음 | 직전 epoch의 hard code로 (parent path, prefix c_<l)를 묶어 batch를 구성하고, 그룹을 쪼개지 않게 packing. Tree loss의 parent depth 순환은 실제 tree 깊이까지만. | Level l 비교 대상은 같은 parent이면서 같은 prefix인 아이템뿐이므로, 같은 batch에 모여야 anchor가 생긴다. |

## 변경 파일

- 실행 코드를 추가한 경로는 `data/`, `teacher/`, `tokenizer/`, `sid/`, `recommender/`, `scripts/`.
- 설정 및 검증을 추가한 경로는 `configs/`, `tests/test_pipeline.py`, `tests/check_smoke.py`.
- 변경한 저장소 파일은 `.gitignore`, `requirements.txt`, `README.md`, `DECISIONS.md`.
- 기존 전처리, CLIP 생성 및 NPZ 로더는 루트 및 `embeddings/`에서 재사용한다.

## legacy 이동

- 이동한 디렉터리는 `analysis/`, `experiments/`, `graph/`, `hierarchy/`, 기존 `tests/`.
- 이동한 루트 파일은 `audit_industrial_split.py`, `audit_musical_split.py`, `build_shared_graph_v2.py`,
  `evidence.py`, `main.py`, `prepare_strict_cold_split.py`, `run_adaptive_diagnostics.py`,
  `run_graph_hierarchy.py`, `run_macrec_adaptive_diagnostics.py`, `run_relation_diagnostics.py`,
  `run_toys_behavior.py`, `run_toys_multimodal.py`, `toy_demo.py`,
  `requirements-diagnostics.txt`, `requirements-hierarchy.txt`.
- 기존 실험 내부의 실행 경로는 보관 당시 형태다. 과거 실험을 재현해야 하면
  이동 전 커밋에서 실행한다.
