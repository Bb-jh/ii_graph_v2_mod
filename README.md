# RCH 기반 멀티모달 생성 추천

드림학기제 최종 보고서 재현용 파이프라인이다. Amazon Reviews 2023
Industrial_and_Scientific의 timestamp와 사전 추출한 CLIP text/image 임베딩을 사용한다.
별도 연구 실험은 `legacy/`에 보관한다.

## 실행

Python 3.12 및 Linux에서 검증했다. 저장소 루트에서 실행한다.

```bash
git lfs install
git lfs pull --include="shared_data/Industrial_and_Scientific/5core_v2/*.npz"
python -m pip install -r requirements.txt
scripts/run_all.sh --foreground --config configs/smoke.yaml
python tests/check_smoke.py
python -m unittest discover -s tests -v
```

Smoke 설정은 실제 Industrial 5-core의 2,000명 사용자, 최대 teacher depth 2,
tokenizer 2 epoch, T5 1 epoch를 사용한다. CPU 실행 시간을 줄이기 위해
smoke의 T5만 1층·hidden 32로 축소했다. 모든 smoke 지표는 실행 검증용이다.

### glis2 실행 순서

패치 첫 적용은 `d8af61d`를 기준으로 새 브랜치에서 `git am dream-semester-rch-v2.patch`를
실행한다. 이전 패치가 이미 적용된 브랜치에는 v2의 두 번째 커밋만 적용한다.

```bash
conda activate graphrec
# glis2에 맞는 CUDA PyTorch가 설치된 가상환경에서 실행
python -m pip install -r requirements.txt
git lfs pull --include="shared_data/Industrial_and_Scientific/5core_v2/*.npz"
python scripts/prepare_data.py --config configs/smoke.yaml
python scripts/build_teacher.py --config configs/smoke.yaml
python scripts/train_tokenizer.py --config configs/smoke.yaml --gpu 0
python scripts/generate_sid.py --config configs/smoke.yaml --gpu 0
python tests/check_smoke.py --sid-only
```

Smoke의 최종 4-code 통계가 level-1 perplexity > 10, prefix collision < 50%를
만족하면 Industrial teacher까지 진행한다.

```bash
python scripts/prepare_data.py --config configs/industrial.yaml
python scripts/build_teacher.py --config configs/industrial.yaml
```

`results/Industrial_and_Scientific/rch_v3/tree.json`에서 root의 `selected`를
확인한다. `selected`가 비어 있으면 후보별 `p_holm`과 `R`을 확인하고,
tree-guided 실험은 여기서 보류한다. Root가 통과하면 tokenizer를 학습한다.

```bash
python scripts/train_tokenizer.py --config configs/industrial.yaml --gpu 0
```

`tokenizer_log.json`에서 초기화 교체 뒤의 level별 perplexity·collision,
`dead_codes_reset`, warmup 이후의 `valid_anchor_ratios`를 확인한 후 SID와
추천 단계를 실행한다. Anchor 비율이 계속 0이면 tree loss가 적용된 배치가
없으므로 tree guidance의 효과 비교를 보류한다.

```bash
python scripts/generate_sid.py --config configs/industrial.yaml --gpu 0
# collisions.json에서 최종 prefix 통계와 최다 충돌 그룹 크기 확인
python scripts/train_recommender.py --config configs/industrial.yaml --gpu 0
python scripts/evaluate.py --config configs/industrial.yaml --gpu 0
```

비교표에는 같은 분할·seed·검증 표본을 쓰는 `configs/rq_only.yaml`을 사용한다.
두 번째 GPU가 있으면 `scripts/run_all.sh --config configs/rq_only.yaml --gpu 1`로
별도 실행할 수 있다. 기존 5-core baseline은 시간 분할이 달라 지표를 직접 비교할 수 없다.

`run_all.sh` 기본 모드는 `nohup`으로 실행하고 PID와
`results/logs/<config>.<id>.log` 위치를 출력한다. GPU 번호는 현재 환경에서
보이는 CUDA 인덱스를 사용한다. 각 단계는 같은 설정으로 완료된 산출물이 있으면
건너뛴다. 설정이나 입력을 바꾼 실험에는 YAML의 `run` 이름을 새 값으로 지정한다.
이번 설정은 `rch_v3`, `smoke_v3`, `rq_only_v3` 경로를 사용한다.

다른 카테고리는 `configs/industrial.yaml`을 상속하고 `dataset`,
`data.interactions`, `data.embeddings`를 지정한다. 입력 경로에는
`{dataset}` 치환을 사용할 수 있다. `data.interactions`는 기존
`train/valid/test.jsonl`을 담은 디렉터리 또는 Amazon JSONL/JSONL.GZ 파일이다.
원본 전체 시간축 기준으로 cold를 지정하려면 raw 파일과 full CLIP NPZ를 연결한다.
기존 `prepare_amazon2023_v2.py`, `generate_clip_embeddings.py`와
`align_clip_embeddings.py`도 사용할 수 있다. CLIP NPZ는 Unicode `item_ids`,
`text_embeddings`, `image_embeddings`와 선택적 `*_valid_mask`를 사용한다.
텍스트 또는 아이템 행이 빠지면 데이터 준비에서 오류를 내고, 누락 이미지는
zero vector로 저장하고 감사 파일에 기록한다.

## 단계별 입력과 출력

중간 산출물과 결과는 모두 `results/{dataset}/{run}/` 아래에 저장한다.
`config.yaml`은 상속을 해석한 전체 설정과 seed다.

| 단계 | 입력 | 출력 |
|---|---|---|
| 데이터 준비 | Amazon JSONL 및 CLIP NPZ | `events.json`의 인덱스 배열과 `[user,item,timestamp]` 이벤트, `content.npz`의 text/image 행렬, `data_audit.json` |
| RCH teacher | warm train, U1/U2, fit/val, CLIP | `tree.json`의 후보·채택 통계, `item_paths.json`의 fit 아이템별 path/depth, `teacher_summary.json`의 depth·통과 통계 |
| Tokenizer | warm CLIP, fit 경로 | `tokenizer.pt` state dict, `tokenizer_log.json`의 reconstruction·anchor 비율·perplexity·collision·dead-code 교체 수 |
| SID | CLIP, tokenizer, 최초 시각 및 cold 플래그 | `item2sid.json`의 아이템별 5개 정수, `collisions.json` |
| T5 | warm train history, SID, warm valid | `recommender.pt` best state dict, `recommender_log.json` |
| 평가 | checkpoint, SID, warm train history, test | `metrics.json`의 warm/cold HR·Recall·NDCG, test count, teacher 요약과 collision 통계 |

사용자별 이벤트를 시간순 leave-one-out으로 분리한 뒤 train에서 cold를 삭제한다.
동일 timestamp는 item ID로 정렬한다. U1은 SVD·초기 분할·refinement에,
U2는 modularity 및 permutation 검증에 사용한다. Behavior embedding은 parent 내부 U1 행렬을 차수 정규화(D_u^{-1/2} A D_i^{-1/2})한 SVD이며, 인기도 방향에 끌려가지 않도록 아이템 벡터를 행 정규화한다. Val 아이템 라벨은 U1 행동의
SVD 투영으로 만든다. 두 검증을 통과한 parent만 자식으로 내려간다.
`teacher_summary.json`의 사용량은 이진 user–item pair 수다.

Tokenizer의 신경망 입력은 CLIP text/image 두 배열이다. Fit 경로는 loss의
positive/negative 마스크에서만 사용한다. Warm 아이템 모두 reconstruction에
참여하고 cold 아이템은 SID를 추론할 때만 입력한다. 네 codebook 인덱스로
prefix를 만들고, 같은 prefix 안에서 warm을 등장 시각순으로 먼저 배정한 뒤
cold에 다음 dedup 번호를 부여한다. 새 아이템의 prefix는 CLIP에서 바로 만들 수
있고, 다섯 번째 토큰은 현재 catalog의 prefix별 다음 빈 번호를 사용한다.

T5는 warm train의 다음 아이템 예제를 사용한다. 체크포인트 검증은 seed로 고정한 최대 3,000명의 warm valid 사용자에 대해 첫·마지막 및 매 2 epoch에 수행한다. 검증은 warm 후보 catalog,
테스트는 warm과 cold를 합친 후보 catalog에서 동일한 trie beam search를 쓴다.
Valid와 test 모두 warm train history를 입력한다. 테스트 지표의 warm/cold
구분은 정답 아이템 기준이며, 단일 정답이므로 HR과 Recall은 같다. 결과가
없는 그룹의 지표는 JSON `null`이다.

## 하이퍼파라미터

| 부분 | Industrial 설정 | Smoke 변경값 |
|---|---|---|
| 데이터 | seed 42, cold 마지막 10%, U1/U2/U3 60/20/20, warm fit/val 80/20 | 사용자 2,000명 |
| Teacher | depth 3, 정규화 U–I SVD rank ≤64(NJW 행 정규화), eigengap k (root 4–8, 이하 2–8), 최소 child 20, λ 0/0.1/0.3/1, 5-fold OOF, content PCA 128 + 표준화 logistic(C∈{0.01,0.1,1}), 최대 10회, permutation 10,000회(조기 종료), Holm α 0.05, 채택: Q_B ≥ 0.02 · R ≥ 0.02 · R bootstrap 하한 > 0 | depth 2 |
| Tokenizer | branch 128, hidden 256, 4×256 codes, commitment 0.25, batch 512, lr 0.0001, 30 epochs | hidden 128, batch 256, K-means 표본 2,048, 2 epochs |
| Tree loss | τ 0.1, level weights 0.1/0.5/0.5, anchor 분모 하한 8, entropy weight 0.01, warmup 20% | 동일 |
| T5 | encoder/decoder 각 4층, hidden 128, history 20, beam 20, batch 128, lr 0.001, 15 epochs, valid 최대 3,000명·2 epoch 간격 | 각 1층, hidden 32, FF 64, dropout 0, 1 epoch |
| 평가 | HR/Recall/NDCG @5/10/20 | 동일 |

Ablation은 `configs/{rq_only,teacher_behavior_only,flat_teacher,global_negative,no_prefix_condition,text_only}.yaml`에 있다. 설계 선택 및 legacy 이동은 [DECISIONS.md](DECISIONS.md)에 정리했다.
