# G16 — MovieLens 100K Top-10 영화 추천: Item-based CF vs. k-means vs. Apriori

SCE331 Data Mining 팀 프로젝트 (Team G16)

## Overview
MovieLens 100K 평점 데이터로 사용자별 Top-10 영화 추천을 만들고, 수업에서 배운 서로 다른 세 algorithm을
동일한 held-out protocol로 비교함. Baseline은 인기순 추천.

| # | Algorithm | 수업 주제 | 역할 |
|---|---|---|---|
| 1 | Item-based collaborative filtering (cosine) | Recommender Systems | 사용자가 평가한 영화와 유사한 영화 추천 |
| 2 | k-means clustering (사용자) | Clustering | 취향이 비슷한 사용자 그룹 안에서 인기 영화 추천 |
| 3 | Apriori + association rules (confidence) | Frequent Itemsets & Association Rules | "A를 좋아하면 B도 좋아함" 규칙으로 추천 |

## Team
- Team G16: 김정훈 (201720759), 이윤규 (201720744)

## Repository layout
```
run_experiment.py   # 데이터 다운로드, 전처리, 3개 algorithm + baseline, 평가, 그림 생성 (전부 팀 작성 코드)
requirements.txt    # 사용 library version
results/            # metrics.csv, by_activity.csv, summary.json, example_user.txt
figures/            # metrics.png, by_activity.png, tuning.png, rating_dist.png
```

## Environment / setup
Python 3.14.8 (macOS). 다른 Python 3.10+ 에서도 동작할 것으로 예상.
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data sources and acquisition
- MovieLens 100K, GroupLens Research, https://files.grouplens.org/datasets/movielens/ml-100k.zip (접근일 2026-12-01)
- `run_experiment.py`가 `data/ml-100k/`에 없으면 자동 다운로드함. MovieLens license상 재배포가 제한되므로 데이터는 repository에 포함하지 않음.

## Reproducing results
```bash
python run_experiment.py
```
모든 표(`results/`)와 그림(`figures/`)이 재생성됨. Random seed = 42 (split), 43 (validation split), k-means `random_state=42`.
첫 실행은 데이터 다운로드 포함 약 1분, 이후 약 5초. 정확도 수치는 매번 동일하며, `metrics.csv`의 `Time(s)` 열만 실행 환경에 따라 달라짐.

| 보고서 | 생성 파일 |
|---|---|
| 표 1, 그림 1 (데이터 통계, 평점 분포) | `results/summary.json` (`data`), `figures/rating_dist.png` |
| 그림 2 (hyperparameter 선택) | `results/summary.json` (`tuning`), `figures/tuning.png` |
| 표 2, 그림 3 (test 성능) | `results/metrics.csv`, `figures/metrics.png` |
| 표 3, 그림 4 (활동량별 성능) | `results/by_activity.csv`, `figures/by_activity.png` |
| 표 4 (사례 분석) | `results/example_user.txt` |

## Preprocessing
- user/item id를 0부터 시작하는 index로 변환. 평점 4 이상 = 선호(relevant).
- 사용자별로 평점 20%를 test, 나머지 train의 20%를 validation으로 분리 (`split()`).
- train 평점으로 943×1682 사용자-영화 행렬 구성 (`matrix()`). 결측 평점 행 없음.

## Algorithms (`run_experiment.py`)
- `popularity()`: baseline, train에서 4점 이상 받은 횟수 순.
- `item_cf()`: 영화 열 벡터 cosine similarity, score(u,i) = Σ_j r_uj · sim(j,i).
- `kmeans_rec()`: L2 정규화한 사용자 평점 벡터로 k-means, 같은 군집에서 4점 이상 받은 횟수 순. k ∈ {5,10,20,30,50} 중 validation으로 선택 (k=10).
- `apriori_rec()`: 사용자별 선호 영화 basket에 Apriori (max_len=2), 규칙 A→B의 confidence 합으로 점수. min_support ∈ {0.05,0.08,0.10,0.15,0.20} 중 validation으로 선택 (0.05). 규칙으로 10편을 못 채우면 인기순으로 보충.

## Evaluation (`evaluate()`)
- 사용자가 train에서 평가한 영화는 추천 후보에서 제외하고 Top-10 추천.
- Precision@10, Recall@10, NDCG@10 (사용자별 평균), catalog coverage, 사용자 활동량별 Precision@10.
- Hyperparameter는 validation에서만 선택하고, test set은 최종 평가에 한 번만 사용.

## Main results (test set)
| Method | Precision@10 | Recall@10 | NDCG@10 | Coverage |
|---|---|---|---|---|
| Popularity (baseline) | 0.1339 | 0.1244 | 0.1793 | 0.0303 |
| Item-based CF | **0.2161** | **0.2309** | **0.3005** | 0.1141 |
| k-means clustering (k=10) | 0.2122 | 0.2241 | 0.2959 | **0.1225** |
| Apriori rules (min_support=0.05) | 0.1787 | 0.1642 | 0.2392 | 0.0470 |

## References and external code
- 외부 code 재사용 없음. Libraries: NumPy, pandas, scikit-learn (KMeans), mlxtend (apriori, association_rules), matplotlib.
- F. M. Harper and J. A. Konstan, "The MovieLens Datasets: History and Context," ACM TiiS, 5(4), 2015.

## AI-use statement
2026-12-01에 Anthropic Claude (Claude Code, model claude-opus-5-5)를 사용하여 실험 code(`run_experiment.py`), README,
보고서 초안을 작성함. 팀은 code를 직접 실행하여 표와 그림의 수치를 확인함. 제출물에 대한 책임은 팀에 있음.
