# Question 14: Industry Application - Recommendation Systems

**Question Type**: Real-world Scenario Analysis  
**Difficulty Level**: Medium  
**Learning Objective**: Apply weight decay concepts to recommendation system challenges

## Question Text

You're working at a streaming company building a movie recommendation system. The system uses collaborative filtering with the following characteristics:

- **Users**: 10 million active users
- **Movies**: 50,000 movies in catalog
- **User-movie matrix**: Extremely sparse (< 0.1% filled)
- **Model**: Matrix factorization with user embeddings (U) and movie embeddings (V)
- **Challenge**: New movies have very few ratings, leading to poor recommendations

**Current approach**: Standard L2 regularization with λ = 0.01 for both U and V
**Observed issue**: New movies get poorly calibrated embeddings

**Part A**: Why is weight decay particularly challenging in this sparse data scenario?

**Part B**: Design a custom regularization strategy to address the new movie problem.

**Part C**: How would you handle the business constraint that new movie recommendations must appear in user feeds (can't wait for enough data)?

## Correct Answers

**Part A**: Weight decay challenges in sparse recommendation data:

**Sparsity-induced problems**:
1. **Uneven training signal**: Popular movies have thousands of ratings, new movies have few or none
2. **Regularization bias**: Equal weight decay penalizes all embeddings equally, regardless of available training data
3. **Cold start amplification**: New items get pushed toward zero by regularization before learning meaningful representations
4. **Imbalanced optimization**: Popular items can "afford" the regularization penalty, new items cannot

**Mathematical insight**:
```
Loss = Σ(ratings_error) + λ(‖U‖² + ‖V‖²)

For movie i with n_i ratings:
- Popular movie (n_i = 1000): Strong signal overcomes regularization
- New movie (n_i = 5): Regularization dominates, embeddings stay near zero
```

**Business impact**:
- **Poor new movie recommendations**: Users miss discovering new content
- **Feedback loop**: New movies get fewer recommendations → fewer ratings → worse embeddings
- **Revenue impact**: New content investments don't pay off

**Part B**: Custom regularization strategy:

**Adaptive weight decay by popularity**:
```python
class AdaptiveRegularizationLoss:
    def __init__(self, base_lambda=0.01, min_interactions=10):
        self.base_lambda = base_lambda
        self.min_interactions = min_interactions
    
    def get_movie_regularization(self, movie_id, interaction_count):
        """Reduce regularization for movies with few interactions"""
        if interaction_count < self.min_interactions:
            # Strong reduction for new movies
            factor = interaction_count / self.min_interactions
            return self.base_lambda * (factor ** 0.5)  # Square root scaling
        return self.base_lambda
    
    def compute_loss(self, predictions, targets, user_embeds, movie_embeds, 
                     movie_interaction_counts):
        # Standard reconstruction loss
        recon_loss = F.mse_loss(predictions, targets)
        
        # Standard user regularization (users interact with many movies)
        user_reg = self.base_lambda * torch.sum(user_embeds ** 2)
        
        # Adaptive movie regularization
        movie_reg = 0
        for movie_id, embed in enumerate(movie_embeds):
            count = movie_interaction_counts[movie_id]
            reg_weight = self.get_movie_regularization(movie_id, count)
            movie_reg += reg_weight * torch.sum(embed ** 2)
        
        return recon_loss + user_reg + movie_reg
```

**Alternative approach - Group regularization**:
```python
# Separate new movies into different regularization group
optimizer = torch.optim.AdamW([
    {'params': user_embeddings, 'weight_decay': 0.01},
    {'params': popular_movie_embeddings, 'weight_decay': 0.01},
    {'params': new_movie_embeddings, 'weight_decay': 0.001}  # 10x less
])
```

**Content-based initialization**:
```python
# Initialize new movie embeddings using content features
def init_new_movie_embedding(movie_features):
    # Use genre, director, cast to create initial embedding
    content_embed = content_model(movie_features)
    # Add small random noise
    noise = torch.randn_like(content_embed) * 0.1
    return content_embed + noise
```

**Part C**: Business constraint solutions:

**Multi-stage recommendation strategy**:

**Stage 1: Content-based warm start**
```python
# For movies with < 20 ratings, use content-based similarity
def get_new_movie_candidates(user_history, new_movies):
    user_genre_pref = extract_genre_preferences(user_history)
    scored_movies = []
    
    for movie in new_movies:
        content_score = compute_content_similarity(movie, user_genre_pref)
        uncertainty_bonus = 0.1  # Exploration bonus
        final_score = content_score + uncertainty_bonus
        scored_movies.append((movie, final_score))
    
    return sorted(scored_movies, key=lambda x: x[1], reverse=True)
```

**Stage 2: Hybrid approach**
```python
# Blend collaborative filtering with content-based
def hybrid_recommendation_score(user_id, movie_id):
    cf_score = collaborative_filtering_score(user_id, movie_id)
    content_score = content_based_score(user_id, movie_id)
    interaction_count = get_movie_interaction_count(movie_id)
    
    # Weight based on available data
    if interaction_count < 50:
        # Heavy content weighting for new movies
        final_score = 0.3 * cf_score + 0.7 * content_score
    elif interaction_count < 200:
        # Balanced weighting
        final_score = 0.6 * cf_score + 0.4 * content_score
    else:
        # Mostly collaborative filtering for popular movies
        final_score = 0.9 * cf_score + 0.1 * content_score
    
    return final_score
```

**Stage 3: Active learning for new movies**
```python
# Strategic user selection for new movie ratings
def select_users_for_new_movie_promotion(movie_id, num_users=1000):
    # Target users who:
    # 1. Have similar taste to early adopters
    # 2. Are active raters (provide feedback)
    # 3. Have diverse preferences (better signal)
    
    early_raters = get_early_raters(movie_id)
    similar_users = find_similar_users(early_raters, top_k=5000)
    active_raters = filter_active_users(similar_users)
    diverse_users = select_diverse_subset(active_raters, num_users)
    
    return diverse_users
```

## Performance Monitoring

**Key metrics to track**:
```python
metrics = {
    'new_movie_click_rate': new_movie_clicks / new_movie_impressions,
    'new_movie_rating_collection': new_ratings_per_day,
    'embedding_quality': measure_embedding_variance(),
    'cold_start_performance': evaluate_movies_with_few_ratings(),
    'business_kpi': new_content_revenue / total_revenue
}
```

**A/B testing framework**:
```python
# Test different regularization strategies
test_groups = {
    'control': StandardRegularization(lambda=0.01),
    'adaptive': AdaptiveRegularization(base_lambda=0.01),
    'hybrid': HybridRecommendation(cf_weight=0.6)
}

# Measure long-term user engagement
success_metrics = ['retention_rate', 'content_diversity', 'new_movie_adoption']
```

**Expected outcomes**:
- **New movie recommendation rate**: 20-30% increase
- **User content diversity**: 15-25% improvement
- **New movie rating collection**: 40-60% faster
- **Overall user satisfaction**: 5-10% improvement

## Estimated Time
20-25 minutes

## Related Concepts
- Collaborative filtering
- Cold start problem
- Matrix factorization
- Embedding regularization
- Recommendation system evaluation
- A/B testing in production
- Content-based filtering
- Hybrid recommendation systems
- Active learning
- Business metrics in ML