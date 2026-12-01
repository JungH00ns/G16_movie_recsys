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

## Preprocessing / experiment settings
- 평점 4 이상 = 선호(relevant). 사용자별로 평점 20%를 test, 나머지 train의 20%를 validation으로 분리.
- k-means의 k ∈ {5,10,20,30,50}, Apriori min_support ∈ {0.05,0.08,0.10,0.15,0.20}를 validation Precision@10으로 선택 (test 미사용).
- 평가: Precision@10, Recall@10, NDCG@10, catalog coverage, 사용자 활동량별 Precision@10.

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
