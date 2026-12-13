# Final quality review — first three workstreams

1. EDA: fixed plotting compatibility by explicitly setting colors for seaborn plots. Executed notebook successfully; 10 image outputs and five evidence-based recommendations. Original notebook preserved in previous archive.
2. Predictive models: held-out-fold permutation importance for all four existing pipelines, five folds, three permutations per feature. Fixed previously selected hyperparameters, so exploratory rather than nested CV. Early sensitivity experiments removed absences or six demographic/context columns; neither improved mean CV score. Existing models retained; no new test-set tuning. Absence timing remains a limitation for genuinely early prediction.
3. Clustering: 18 additional training-only experiments using range-normalized Manhattan (Gower-style) distance on nine numeric/ordinal behavioral features, log absences, average and complete linkage, k=2..10. Average k=2 silhouette 0.4073 but smallest cluster only 3 of 519; complete k=2 silhouette 0.2345, smallest cluster 80. Silhouette values across different distance metrics are not directly comparable. No stability or out-of-sample validation of these alternatives; retain existing KMeans (silhouette 0.1958, prior ARI 0.9101) and existing assignments. These experiments do not establish a better model.

No deployment or full end-to-end revalidation performed in this review. Other notebooks not rerun. Existing model artifacts unchanged. Historical test set is not independent external validation.

Reproduce: from project root run `python quality_review.py`; EDA notebook can be run in Jupyter. Results and charts in quality/.
