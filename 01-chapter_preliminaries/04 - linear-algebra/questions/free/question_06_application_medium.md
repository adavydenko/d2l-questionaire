# Question 6 - Application (Medium)

## Question Details
- **Question Number:** 6
- **Difficulty Level:** Medium
- **Question Type:** Practical Problem with Multiple Solutions
- **Learning Objective:** Apply dot product concepts to real-world similarity and recommendation scenarios
- **Estimated Time:** 6 minutes

## Question

You are building a movie recommendation system where users and movies are represented as vectors in a high-dimensional space. You have the following data:

- **User vectors**: Each user is represented by a 50-dimensional preference vector
- **Movie vectors**: Each movie is represented by a 50-dimensional feature vector
- **Current scenario**: 
  - User Alice has preference vector $\mathbf{u}_{Alice} = [0.8, -0.3, 0.5, ..., 0.2]$ (50 dimensions)
  - Three movies with vectors:
    - Movie A: $\mathbf{m}_A = [0.9, -0.2, 0.4, ..., 0.3]$
    - Movie B: $\mathbf{m}_B = [-0.1, 0.8, -0.6, ..., -0.4]$  
    - Movie C: $\mathbf{m}_C = [0.7, -0.4, 0.6, ..., 0.1]$

**Your tasks:**

1. **Similarity calculation**: What mathematical operation would you use to measure similarity between Alice and each movie? Explain your choice.

2. **Normalization necessity**: Why might you need to normalize the vectors before computing similarity? What could go wrong without normalization?

3. **Batch computation**: If you have 1000 users and 5000 movies, how would you efficiently compute all user-movie similarities? What would be the shape of the resulting similarity matrix?

4. **Weighted recommendations**: Suppose Alice has rated some movies and you want to predict her rating for unwatched movies using a weighted average of similar users' ratings. How would you use dot products in this scenario?

5. **Threshold-based filtering**: If you only want to recommend movies with similarity score above 0.7, how would you implement this efficiently using tensor operations?

## Correct Answer

### 1. Similarity Calculation

**Mathematical operation**: **Cosine similarity** using normalized dot product

**Formula**: 
$$\text{similarity}(\mathbf{u}, \mathbf{m}) = \frac{\mathbf{u}^\top \mathbf{m}}{\|\mathbf{u}\|_2 \|\mathbf{m}\|_2} = \frac{\sum_{i=1}^{50} u_i m_i}{\sqrt{\sum_{i=1}^{50} u_i^2} \sqrt{\sum_{i=1}^{50} m_i^2}}$$

**Why cosine similarity**:
- **Scale invariant**: Focuses on direction, not magnitude
- **Range [-1, 1]**: Easy to interpret (1=perfect match, 0=orthogonal, -1=opposite)
- **Geometric interpretation**: Measures angle between vectors
- **Robust**: Less sensitive to vector magnitude differences

**Step-by-step calculation**:
```python
# Normalize vectors to unit length
u_norm = u_alice / ||u_alice||_2
m_norm = m_movie / ||m_movie||_2

# Compute cosine similarity
similarity = u_norm @ m_norm  # This is the dot product of normalized vectors
```

### 2. Normalization Necessity

**Why normalize**:
1. **Magnitude bias**: Without normalization, users/movies with larger vector magnitudes would dominate similarity scores
2. **Unfair comparison**: A user who rates everything highly (large magnitude) vs. selective rater (small magnitude)
3. **Scale differences**: Different features might have different scales

**What goes wrong without normalization**:
- **Raw dot product**: $\mathbf{u}^\top \mathbf{m}$ depends on both angle AND magnitude
- **Bias toward active users**: Users who rate many movies get higher similarity scores
- **Feature scale dominance**: Features with larger values dominate the similarity
- **Poor recommendations**: System recommends based on rating volume, not preference alignment

**Example**:
```
User 1: [10, 10, 10]  (rates everything 10)
User 2: [1, 1, 1]     (rates everything 1, but same preferences)
Movie:  [5, 5, 5]

Raw dot product:
- User 1: 10×5 + 10×5 + 10×5 = 150
- User 2: 1×5 + 1×5 + 1×5 = 15

Cosine similarity:
- User 1: 150/(√300 × √75) = 1.0
- User 2: 15/(√3 × √75) = 1.0  (Same preferences!)
```

### 3. Batch Computation

**Efficient approach**: Matrix multiplication

**Setup**:
- User matrix: $\mathbf{U} \in \mathbb{R}^{1000 \times 50}$ (each row is a user)
- Movie matrix: $\mathbf{M} \in \mathbb{R}^{5000 \times 50}$ (each row is a movie)

**Computation**:
```python
# Normalize all vectors
U_norm = U / ||U||_2  # Row-wise normalization
M_norm = M / ||M||_2  # Row-wise normalization

# Compute all similarities at once
Similarity_matrix = U_norm @ M_norm.T  # Matrix multiplication
```

**Resulting shape**: $(1000, 5000)$
- Each element $(i,j)$ = similarity between user $i$ and movie $j$
- Single matrix operation instead of 5,000,000 individual dot products

**Computational complexity**: $O(1000 \times 5000 \times 50) = O(250M)$ operations

### 4. Weighted Recommendations

**Scenario**: Predict Alice's rating for unseen movies using similar users

**Mathematical approach**:
1. **Find similar users**: Compute user-user similarities
2. **Weight by similarity**: Use similarity scores as weights
3. **Aggregate ratings**: Weighted average of similar users' ratings

**Formula**:
$$\hat{r}_{Alice,movie} = \frac{\sum_{u \in \text{similar users}} \text{similarity}(Alice, u) \times r_{u,movie}}{\sum_{u \in \text{similar users}} |\text{similarity}(Alice, u)|}$$

**Using dot products**:
```python
# Step 1: Compute user similarities
user_similarities = alice_vector @ other_users.T  # Shape: (num_other_users,)

# Step 2: Get ratings for target movie from similar users
ratings = user_ratings[:, movie_index]  # Shape: (num_other_users,)

# Step 3: Weighted average using dot product
weighted_sum = user_similarities @ ratings  # Dot product = weighted sum
weight_sum = user_similarities.sum()
predicted_rating = weighted_sum / weight_sum
```

### 5. Threshold-based Filtering

**Efficient implementation** using tensor operations:

```python
# Compute similarity matrix (1000 users × 5000 movies)
similarity_matrix = U_norm @ M_norm.T

# Create boolean mask for similarities > 0.7
high_similarity_mask = similarity_matrix > 0.7

# Method 1: Get indices of high-similarity pairs
high_sim_users, high_sim_movies = torch.where(high_similarity_mask)

# Method 2: Filter similarity scores
filtered_similarities = similarity_matrix * high_similarity_mask
# Zero out similarities below threshold

# Method 3: For each user, get top-K movies above threshold
for user_idx in range(1000):
    user_similarities = similarity_matrix[user_idx]
    valid_movies = user_similarities > 0.7
    recommended_movies = torch.where(valid_movies)[0]
    top_recommendations = recommended_movies[torch.argsort(user_similarities[valid_movies], descending=True)]
```

**Advantages of vectorized approach**:
- **Single comparison**: `> 0.7` applied to entire matrix at once
- **Boolean indexing**: Efficient filtering without loops
- **GPU acceleration**: All operations are parallelizable
- **Memory efficient**: Avoid creating intermediate lists

## Related Concepts
- **Information retrieval**: TF-IDF vectors and document similarity
- **Collaborative filtering**: User-based and item-based recommendations
- **Neural embeddings**: Word2Vec, user/item embeddings
- **Distance metrics**: Euclidean vs cosine vs Jaccard similarity
- **Matrix factorization**: SVD, NMF for recommendation systems