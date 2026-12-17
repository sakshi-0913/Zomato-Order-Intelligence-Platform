import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist

# Load customer data
customers = pd.read_csv("data/customers.csv")

# Select behavioural features
features = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]

X = customers[features]

print("Dataset shape:", X.shape)
print("\nMissing values:")
print(X.isnull().sum())

print("\nFirst five rows:")
print(X.head())

# ============================================================
# TASK 1: STANDARDISATION
# ============================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nStandardisation completed!")
print("Scaled shape:", X_scaled.shape)


# ============================================================
# TASK 2: K-MEANS FOR K = 2 TO 7
# ============================================================

results = []

for k in range(2, 8):

    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)

    labels = kmeans.fit_predict(X_scaled)

    # WCSS
    wcss = kmeans.inertia_

    # Dunn Index
    distances = cdist(X_scaled, X_scaled)

    min_intercluster = np.inf
    max_intracluster = 0

    for i in range(k):

        cluster_i = np.where(labels == i)[0]

        # Maximum distance within cluster
        if len(cluster_i) > 1:
            within = distances[np.ix_(cluster_i, cluster_i)]
            max_intracluster = max(max_intracluster, within.max())

        # Minimum distance between clusters
        for j in range(i + 1, k):

            cluster_j = np.where(labels == j)[0]

            between = distances[np.ix_(cluster_i, cluster_j)]

            min_intercluster = min(min_intercluster, between.min())

    dunn_index = min_intercluster / max_intracluster

    results.append({"K": k, "WCSS": wcss, "Dunn_Index": dunn_index})

# Display results
results_df = pd.DataFrame(results)

print("\nK-MEANS EVALUATION")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv("reports/partC_kmeans_results.csv", index=False)

# ============================================================
# TASK 2: CUSTOMER SEGMENT PROFILES
# ============================================================

BEST_K = 3

final_kmeans = KMeans(n_clusters=BEST_K, n_init=10, random_state=42)

customers["segment"] = final_kmeans.fit_predict(X_scaled)

# Calculate segment sizes and original feature means
profile = (
    customers.groupby("segment")
    .agg(
        customer_count=("segment", "size"),
        monthly_orders=("monthly_orders", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        promo_share=("promo_share", "mean"),
        late_night_share=("late_night_share", "mean"),
    )
    .round(3)
)

print("\nCUSTOMER SEGMENT PROFILES")
print(profile)

# Save profiles
profile.to_csv("reports/partC_segment_profiles.csv")

# Save customer segment assignments
customers.to_csv("data/customers_segmented.csv", index=False)


# ============================================================
# TASK 3: PCA
# ============================================================

from sklearn.decomposition import PCA

pca = PCA()
X_pca = pca.fit_transform(X_scaled)

print("\nPCA EXPLAINED VARIANCE RATIO")
print(pca.explained_variance_ratio_)

cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

components_95 = np.argmax(cumulative_variance >= 0.95) + 1

print("\nComponents required for 95% variance:", components_95)

# PCA coordinates of cluster centroids
centroids_scaled = final_kmeans.cluster_centers_

centroids_pca = pca.transform(centroids_scaled)

centroid_df = pd.DataFrame(
    {"segment": range(BEST_K), "PC1": centroids_pca[:, 0], "PC2": centroids_pca[:, 1]}
)

print("\nPCA CLUSTER CENTROIDS")
print(centroid_df.round(4))

centroid_df.to_csv("reports/partC_pca_centroids.csv", index=False)
