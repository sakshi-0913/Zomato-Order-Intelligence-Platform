from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Load interactions
interactions = pd.read_csv("data/interactions.csv")

print("Dataset shape:", interactions.shape)

print("\nColumns:")
print(interactions.columns.tolist())

print("\nFirst 10 records:")
print(interactions.head(10))

print("\nMissing values:")
print(interactions.isnull().sum())

print("\nUnique users:", interactions["user_id"].nunique())

print("Unique restaurants:", interactions["restaurant_id"].nunique())

# ==========================================
# TASK 5.1: MATRIX SPARSITY
# ==========================================

total_users = interactions["user_id"].nunique()
total_restaurants = interactions["restaurant_id"].nunique()

total_possible_ratings = total_users * total_restaurants

observed_ratings = interactions[["user_id", "restaurant_id"]].drop_duplicates().shape[0]

sparsity = (1 - observed_ratings / total_possible_ratings) * 100

print("\nMATRIX SPARSITY")
print("-------------------------")
print("Total possible ratings:", total_possible_ratings)
print("Observed ratings:", observed_ratings)
print("Matrix sparsity:", round(sparsity, 4), "%")

# ==========================================
# TASK 5.2: TRAIN TEST SPLIT
# ==========================================

from sklearn.model_selection import train_test_split

train_ratings, test_ratings = train_test_split(
    interactions, test_size=0.20, random_state=42
)

print("\nTRAIN TEST SPLIT")
print("-------------------------")
print("Training ratings:", len(train_ratings))
print("Testing ratings:", len(test_ratings))

print("Training global mean:", train_ratings["rating"].mean())

print("Testing dataset shape:", test_ratings.shape)
# ==========================================
# TASK 5.3: ITEM-BASED COLLABORATIVE FILTERING
# ==========================================

# Create User-Restaurant Rating Matrix
train_matrix = train_ratings.pivot_table(
    index="user_id", columns="restaurant_id", values="rating", aggfunc="mean"
)

print("\nTRAIN MATRIX SHAPE:")
print(train_matrix.shape)

# Calculate User Average Ratings
user_means = train_matrix.mean(axis=1)

# Mean Centering
centered_matrix = train_matrix.sub(user_means, axis=0)

# Replace missing values with 0
centered_matrix = centered_matrix.fillna(0)

# Calculate Restaurant Similarity
item_similarity = cosine_similarity(centered_matrix.T)

# Convert Similarity into DataFrame
similarity_df = pd.DataFrame(
    item_similarity, index=train_matrix.columns, columns=train_matrix.columns
)

print("\nRESTAURANT SIMILARITY MATRIX:")
print(similarity_df.shape)

print("\nFIRST FIVE RESTAURANTS SIMILARITY:")
print(similarity_df.iloc[:5, :5].round(3))
# ==========================================
# TASK 5.4: RATING PREDICTION
# ==========================================


def predict_rating(user_id, restaurant_id):

    global_mean = train_ratings["rating"].mean()

    if user_id not in train_matrix.index:
        return global_mean

    if restaurant_id not in similarity_df.columns:
        return global_mean

    user_mean = user_means.loc[user_id]

    user_ratings = train_matrix.loc[user_id].dropna()

    # Exclude the target restaurant
    user_ratings = user_ratings.drop(labels=[restaurant_id], errors="ignore")

    if user_ratings.empty:
        return user_mean

    # Get similarities with restaurants rated by this user
    similarities = similarity_df.loc[restaurant_id, user_ratings.index]

    # Keep only positive similarities
    similarities = similarities[similarities > 0]

    # Sort by similarity descending, restaurant ID ascending
    similarities = similarities.rename_axis("restaurant_id")
    similarities = similarities.reset_index(name="similarity")

    similarities = similarities.sort_values(
        by=["similarity", "restaurant_id"], ascending=[False, True]
    ).head(10)

    if similarities.empty:
        return user_mean

    neighbour_ids = similarities["restaurant_id"].values
    similarity_values = similarities["similarity"].values

    # Mean-centred ratings
    centred_ratings = centered_matrix.loc[user_id, neighbour_ids].values

    prediction = user_mean + (
        np.dot(similarity_values, centred_ratings) / np.abs(similarity_values).sum()
    )

    return prediction


# Generate predictions for test data

test_ratings = test_ratings.copy()

test_ratings["predicted_rating"] = test_ratings.apply(
    lambda row: predict_rating(row["user_id"], row["restaurant_id"]), axis=1
)

# Evaluate model

rmse = np.sqrt(
    mean_squared_error(test_ratings["rating"], test_ratings["predicted_rating"])
)

mae = mean_absolute_error(test_ratings["rating"], test_ratings["predicted_rating"])
# Global mean baseline
global_mean = train_ratings["rating"].mean()

global_predictions = np.full(len(test_ratings), global_mean)

global_rmse = np.sqrt(mean_squared_error(test_ratings["rating"], global_predictions))

print("GLOBAL MEAN BASELINE RMSE:", round(global_rmse, 4))
print("\nCOLLABORATIVE FILTERING EVALUATION")
print("RMSE:", round(rmse, 4))
print("MAE:", round(mae, 4))

print("\nACTUAL VS PREDICTED RATINGS")
print(test_ratings.head(10))
# ==========================================
# TASK 5.5: FINAL TOP-5 RECOMMENDATIONS
# REFIT USING ALL INTERACTIONS
# ==========================================

# Build the full user-restaurant matrix
all_matrix = interactions.pivot_table(
    index="user_id", columns="restaurant_id", values="rating", aggfunc="mean"
)

# Calculate user means using all interactions
all_user_means = all_matrix.mean(axis=1)

# Mean-center ratings
all_centered_matrix = all_matrix.sub(all_user_means, axis=0).fillna(0)

# Calculate item-item cosine similarity using all interactions
all_item_similarity = cosine_similarity(all_centered_matrix.T)

all_similarity_df = pd.DataFrame(
    all_item_similarity, index=all_matrix.columns, columns=all_matrix.columns
)

all_global_mean = interactions["rating"].mean()


def predict_final_rating(user_id, restaurant_id):

    if user_id not in all_matrix.index:
        return all_global_mean

    if restaurant_id not in all_similarity_df.columns:
        return all_global_mean

    user_mean = all_user_means.loc[user_id]

    user_ratings = all_matrix.loc[user_id].dropna()

    # Exclude the target restaurant
    user_ratings = user_ratings.drop(labels=[restaurant_id], errors="ignore")

    if user_ratings.empty:
        return user_mean

    # Similarity with restaurants rated by this user
    similarities = all_similarity_df.loc[restaurant_id, user_ratings.index]

    # Keep only positive similarities
    similarities = similarities[similarities > 0]

    # Highest similarity first; smaller restaurant ID breaks ties
    similarities = similarities.rename_axis("restaurant_id")
    similarities = similarities.reset_index(name="similarity")

    similarities = similarities.sort_values(
        by=["similarity", "restaurant_id"], ascending=[False, True]
    ).head(10)

    if similarities.empty:
        return user_mean

    neighbour_ids = similarities["restaurant_id"].values
    similarity_values = similarities["similarity"].values

    centred_ratings = all_centered_matrix.loc[user_id, neighbour_ids].values

    prediction = user_mean + (
        np.dot(similarity_values, centred_ratings) / np.abs(similarity_values).sum()
    )

    return prediction


# Generate recommendations for users 1, 2 and 3
all_restaurants = sorted(interactions["restaurant_id"].unique())

recommendation_rows = []

for user_id in [1, 2, 3]:

    # Exclude every restaurant already rated by this user
    already_rated = set(
        interactions.loc[interactions["user_id"] == user_id, "restaurant_id"]
    )

    candidate_restaurants = [
        restaurant_id
        for restaurant_id in all_restaurants
        if restaurant_id not in already_rated
    ]

    user_recommendations = []

    for restaurant_id in candidate_restaurants:

        predicted_rating = predict_final_rating(user_id, restaurant_id)

        user_recommendations.append(
            {
                "user_id": user_id,
                "restaurant_id": restaurant_id,
                "predicted_rating": round(float(predicted_rating), 6),
            }
        )

    recommendations_df = pd.DataFrame(user_recommendations)

    recommendations_df = recommendations_df.sort_values(
        by=["predicted_rating", "restaurant_id"], ascending=[False, True]
    ).head(5)

    recommendation_rows.extend(recommendations_df.to_dict("records"))

# Final recommendation table
final_recommendations = pd.DataFrame(recommendation_rows)

print("\nFINAL TOP-5 RECOMMENDATIONS")
print("--------------------------------")
print(final_recommendations.to_string(index=False))

# Save recommendations
final_recommendations.to_csv("reports/partC_recommendations.csv", index=False)

print("\nRecommendations saved successfully.")
