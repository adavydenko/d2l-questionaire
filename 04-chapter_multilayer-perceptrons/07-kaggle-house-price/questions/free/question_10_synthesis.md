# Question 10: Synthesis & Analysis - Architecture Design Trade-offs

## Difficulty Level: Hard

## Learning Objective
Test deep understanding of model architecture decisions, their trade-offs, and ability to design appropriate solutions for different scenarios.

## Question
You are consulting for three different real estate companies, each with different requirements for house price prediction. Design and justify appropriate model architectures for each scenario, considering the lessons learned from the Kaggle competition.

**Company A - Regional Broker (Limited Data):**
- Dataset: 500 houses from single metropolitan area
- Features: 25 basic features (no missing values)
- Priority: Reliable predictions, avoid overfitting
- Constraint: Limited computational resources

**Company B - National Platform (Big Data):**
- Dataset: 100,000 houses from 50+ cities
- Features: 200+ features including text descriptions, images
- Priority: Highest possible accuracy
- Constraint: Can afford complex models and extensive hyperparameter tuning

**Company C - Real-time Valuation (Production):**
- Dataset: 10,000 houses, updated monthly
- Features: 80 features, 10% missing values typical
- Priority: Fast inference (<100ms), stable predictions
- Constraint: Model must handle missing data gracefully

**For each company, provide:**
1. **Model Architecture** (detailed specification)
2. **Preprocessing Strategy** (specific to their constraints)
3. **Validation Approach** (appropriate for their data size/scenario)
4. **Key Risks** and mitigation strategies
5. **Success Metrics** beyond just RMSE

**Integration Question:** How would you modify the D2L chapter's approach to handle Company B's text descriptions and images? Outline a multi-modal architecture.

## Suggested Answer Framework

## Company A - Regional Broker (Limited Data)

**1. Model Architecture:**
- **Core Model:** Simple MLP with 1-2 hidden layers (64-128 neurons)
- **Regularization:** Strong L2 regularization (λ=0.1), dropout (0.3-0.5)
- **Activation:** ReLU with batch normalization
- **Output:** Single regression head with log-scale prediction

**2. Preprocessing Strategy:**
- **Minimal feature engineering:** Basic standardization only
- **No complex transformations:** Risk of overfitting with limited data
- **Simple categorical encoding:** Binary encoding for low-cardinality features
- **Feature selection:** Use correlation-based selection to reduce dimensions

**3. Validation Approach:**
- **Leave-one-out or 10-fold CV:** Maximize use of limited training data
- **Stratified sampling:** Ensure price range representation in each fold
- **Bootstrap validation:** Additional robustness assessment

**4. Key Risks & Mitigation:**
- **Risk:** Overfitting due to small dataset
- **Mitigation:** Conservative architecture, strong regularization, ensemble of simple models
- **Risk:** Limited generalization to other regions
- **Mitigation:** Regular model retraining, uncertainty quantification

**5. Success Metrics:**
- Prediction intervals coverage (80%, 95%)
- Performance across different price ranges
- Temporal stability over 6-month periods

## Company B - National Platform (Big Data)

**1. Model Architecture:**
- **Core Model:** Deep MLP (4-6 layers, 512-1024 neurons)
- **Advanced regularization:** Dropout, batch norm, gradient clipping
- **Ensemble:** Multiple architectures (MLP, XGBoost, TabNet)
- **Multi-modal fusion:** Separate branches for different data types

**2. Preprocessing Strategy:**
- **Aggressive feature engineering:** Polynomial features, interactions
- **Advanced categorical handling:** Target encoding with CV, embeddings
- **Text processing:** TF-IDF or embeddings for descriptions
- **Image processing:** Pre-trained CNN features (ResNet/EfficientNet)

**3. Validation Approach:**
- **Temporal split:** Train on older data, validate on recent
- **Geographic stratification:** Ensure all regions represented
- **Hold-out test set:** 20% for final evaluation

**4. Key Risks & Mitigation:**
- **Risk:** Distribution shift across regions/time
- **Mitigation:** Domain adaptation techniques, regular retraining
- **Risk:** Feature importance instability
- **Mitigation:** Feature selection stability analysis, ensemble methods

**5. Success Metrics:**
- Regional performance breakdown
- Price segment accuracy analysis
- Feature attribution stability
- Business impact metrics (user satisfaction, transaction completion)

## Company C - Real-time Valuation (Production)

**1. Model Architecture:**
- **Core Model:** Moderate MLP (2-3 layers, 256 neurons)
- **Efficient design:** No batch normalization (inference complexity)
- **Missing value handling:** Learned embeddings for missing indicators
- **Quantization:** Use INT8 for faster inference

**2. Preprocessing Strategy:**
- **Robust imputation:** Model-based imputation with uncertainty
- **Online normalization:** Running statistics for streaming data
- **Feature caching:** Pre-compute stable features
- **Graceful degradation:** Fallback strategies for extreme missing data

**3. Validation Approach:**
- **Time series CV:** Rolling window validation
- **A/B testing framework:** Production performance monitoring
- **Shadow mode testing:** New models alongside production

**4. Key Risks & Mitigation:**
- **Risk:** Inference latency spikes
- **Mitigation:** Model distillation, feature importance-based pruning
- **Risk:** Concept drift over time
- **Mitigation:** Online learning updates, drift detection systems

**5. Success Metrics:**
- Inference latency percentiles (p50, p95, p99)
- Prediction stability over time
- Robustness to missing data patterns
- System uptime and error rates

## Multi-Modal Architecture for Company B

**Text Processing Branch:**
```
Text Description → Tokenization → BERT/RoBERTa Embeddings → Dense(256) → Dropout
```

**Image Processing Branch:**
```
House Images → Pre-trained CNN (ResNet-50) → Global Average Pooling → Dense(256) → Dropout
```

**Tabular Processing Branch:**
```
Structured Features → Embedding Layers (categorical) + Dense (numerical) → Dense(512) → Dropout
```

**Fusion Strategy:**
```
All Branches → Concatenation → Dense(512) → Dropout → Dense(256) → Output
```

**Training Strategy:**
- Multi-task learning with auxiliary tasks (property type classification)
- Attention mechanisms to weight modality importance
- Progressive training: Start with tabular, add text, then images

## Detailed Explanation

This question tests synthesis of multiple concepts from the chapter:
- **Data size impact:** How dataset size influences architecture complexity
- **Domain constraints:** Real-world considerations beyond accuracy
- **Preprocessing adaptation:** Tailoring techniques to specific scenarios
- **Validation design:** Choosing appropriate evaluation strategies
- **Production considerations:** Inference speed, robustness, monitoring

**Key insights:**
- Larger datasets support more complex models
- Production systems require different optimization than competitions
- Multi-modal learning extends basic tabular approaches
- Business constraints often override pure technical considerations

## Estimated Time to Answer
25-30 minutes

## Related Concepts/Topics
- Model architecture design
- Production ML considerations
- Multi-modal learning
- Overfitting prevention
- Real-time inference optimization
- Business constraint integration