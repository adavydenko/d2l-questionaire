# Question 8: Synthesis & Analysis (Hard)

## Question Type
**Complex Design and Integration Problem**

## Difficulty Level
**Hard**

## Learning Objective
Students will be able to synthesize knowledge from multiple concepts to design a comprehensive solution that addresses real-world constraints and requirements.

## Estimated Time
**20-25 minutes**

## Question Text
You are the lead ML engineer for a renewable energy startup that needs to predict solar panel power output based on weather conditions. The system must meet several complex requirements:

**Business Requirements:**
- Real-time predictions (< 100ms latency)
- Handle missing sensor data gracefully
- Work across different geographic regions with varying scales
- Deployable on edge devices with limited computational resources
- Maintain accuracy across seasonal variations

**Technical Constraints:**
- Input features: temperature, humidity, wind_speed, cloud_cover, solar_irradiance
- Some sensors may occasionally fail (missing data)
- Different regions have different measurement units and scales
- Model size must be < 1MB for edge deployment
- Training data varies significantly by region (100 samples to 100,000 samples)

**Part A (8 points):** Design a complete linear regression solution that addresses these requirements. Your design should include:
1. Data preprocessing strategy for multi-region deployment
2. Missing data handling approach
3. Model architecture decisions and justification
4. Training strategy for variable data sizes

**Part B (4 points):** Compare your high-level API approach with a from-scratch implementation for this specific use case. What are the trade-offs, and when might you choose each approach?

**Part C (3 points):** The startup wants to expand beyond linear regression to more complex models. How would your current design facilitate this transition, and what architectural decisions support scalability?

## Expected Answer

### Part A (8 points)

**Complete Linear Regression Solution Design:**

#### 1. Data Preprocessing Strategy (2 points)

**Multi-Region Normalization Pipeline:**
```python
class RegionAwarePreprocessor:
    def __init__(self):
        self.region_scalers = {}  # Store scalers per region
        self.feature_ranges = {
            'temperature': (-40, 50),    # Celsius
            'humidity': (0, 100),        # Percentage
            'wind_speed': (0, 50),       # m/s
            'cloud_cover': (0, 100),     # Percentage
            'solar_irradiance': (0, 1200) # W/m²
        }
    
    def fit_transform_region(self, data, region_id):
        # Robust scaling per region
        scaler = RobustScaler()  # Less sensitive to outliers
        normalized_data = scaler.fit_transform(data)
        self.region_scalers[region_id] = scaler
        return normalized_data
```

**Justification:**
- **RobustScaler:** Uses median/IQR instead of mean/std, robust to outliers
- **Per-region scaling:** Handles different measurement units and climate ranges
- **Persistent scalers:** Enables consistent preprocessing for new data

#### 2. Missing Data Handling (2 points)

**Hierarchical Imputation Strategy:**
```python
class MissingDataHandler:
    def __init__(self):
        self.feature_medians = {}  # Fallback values
        self.correlation_matrix = None
        
    def handle_missing(self, X, feature_names):
        # Strategy 1: Forward fill for time series
        X_filled = X.fillna(method='ffill', limit=3)
        
        # Strategy 2: Predictive imputation for correlated features
        for col in X_filled.columns:
            mask = X_filled[col].isnull()
            if mask.any():
                # Use other features to predict missing values
                predictor = LinearRegression()
                available_features = X_filled.loc[~mask, 
                                   X_filled.columns != col]
                target = X_filled.loc[~mask, col]
                
                if len(available_features) > 10:  # Enough data
                    predictor.fit(available_features, target)
                    predicted = predictor.predict(
                        X_filled.loc[mask, X_filled.columns != col])
                    X_filled.loc[mask, col] = predicted
                else:
                    # Strategy 3: Fallback to median
                    X_filled[col].fillna(self.feature_medians[col], 
                                        inplace=True)
        
        return X_filled
```

#### 3. Model Architecture Decisions (2 points)

**Lightweight, Modular Design:**
```python
class CompactLinearRegression(nn.Module):
    def __init__(self, input_dim=5, use_dropout=True):
        super().__init__()
        # Single linear layer for minimal size
        self.net = nn.Linear(input_dim, 1)
        self.dropout = nn.Dropout(0.1) if use_dropout else None
        
        # Custom weight initialization for stability
        nn.init.xavier_normal_(self.net.weight)
        nn.init.zeros_(self.net.bias)
        
    def forward(self, x, training=True):
        if self.dropout and training:
            x = self.dropout(x)
        return self.net(x)
    
    def get_model_size(self):
        """Calculate model size in bytes"""
        param_size = sum(p.numel() * 4 for p in self.parameters())  # 4 bytes per float32
        return param_size  # Should be << 1MB
```

**Architecture Justification:**
- **Single linear layer:** Minimal parameters for edge deployment
- **Optional dropout:** Regularization for regions with limited data
- **Xavier initialization:** Stable gradients across different input scales
- **Size monitoring:** Ensures deployment constraints are met

#### 4. Training Strategy for Variable Data Sizes (2 points)

**Adaptive Training Pipeline:**
```python
class AdaptiveTrainer:
    def __init__(self):
        self.training_strategies = {
            'large': self.large_data_strategy,    # >10k samples
            'medium': self.medium_data_strategy,  # 1k-10k samples
            'small': self.small_data_strategy     # <1k samples
        }
    
    def large_data_strategy(self, model, data):
        # Standard training with validation split
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = StepLR(optimizer, step_size=10, gamma=0.5)
        return self.train_with_validation(model, data, optimizer, scheduler)
    
    def medium_data_strategy(self, model, data):
        # Cross-validation + early stopping
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, 
                                   weight_decay=1e-4)  # Regularization
        return self.k_fold_train(model, data, optimizer, k=5)
    
    def small_data_strategy(self, model, data):
        # Heavy regularization + data augmentation
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, 
                                  weight_decay=1e-2)  # Strong regularization
        # Simple noise-based augmentation
        augmented_data = self.add_gaussian_noise(data, std=0.01)
        return self.train_with_augmentation(model, augmented_data, optimizer)
```

### Part B (4 points)

**High-Level API vs From-Scratch Comparison:**

**High-Level API Advantages for This Use Case:**
- **Rapid development:** Framework optimizations handle edge cases automatically
- **Reliability:** Tested implementations reduce bugs in production
- **Maintenance:** Easier updates and debugging
- **Performance:** Built-in optimizations for different hardware
- **Integration:** Better ecosystem support for deployment tools

**From-Scratch Advantages:**
- **Model size control:** Can optimize exactly for 1MB constraint
- **Custom optimizations:** Specific optimizations for solar prediction patterns
- **Dependency reduction:** Fewer external dependencies for edge deployment
- **Domain-specific features:** Custom loss functions for solar prediction accuracy

**Trade-off Analysis:**

| Aspect | High-Level API | From-Scratch |
|--------|----------------|-------------|
| Development time | Fast | Slow |
| Model size | ~50KB (with framework overhead) | ~10KB (optimized) |
| Deployment complexity | Higher (framework dependencies) | Lower (standalone) |
| Maintainability | High | Medium |
| Performance optimization | Automatic | Manual |
| Debugging difficulty | Easy | Hard |

**Recommendation for This Use Case:**
Start with high-level API for rapid prototyping and validation. Move to from-scratch implementation only if:
1. Framework overhead exceeds edge device constraints
2. Custom optimizations provide significant accuracy gains
3. Deployment environment cannot support framework dependencies

### Part C (3 points)

**Scalability and Extensibility Design:**

**1. Modular Architecture Supporting Model Evolution:**
```python
class ModelFactory:
    """Factory pattern for easy model switching"""
    @staticmethod
    def create_model(model_type, input_dim, **kwargs):
        if model_type == 'linear':
            return CompactLinearRegression(input_dim, **kwargs)
        elif model_type == 'polynomial':
            return PolynomialRegression(input_dim, degree=kwargs.get('degree', 2))
        elif model_type == 'neural_net':
            return CompactNeuralNet(input_dim, 
                                  hidden_dims=kwargs.get('hidden_dims', [10]))
        else:
            raise ValueError(f"Unknown model type: {model_type}")

class UnifiedPipeline:
    """Unified interface for any model type"""
    def __init__(self, model_type='linear'):
        self.preprocessor = RegionAwarePreprocessor()
        self.missing_handler = MissingDataHandler()
        self.model = ModelFactory.create_model(model_type, input_dim=5)
        self.trainer = AdaptiveTrainer()
    
    def train(self, data, region_id):
        # Same preprocessing pipeline regardless of model
        processed_data = self.preprocessor.fit_transform_region(data, region_id)
        clean_data = self.missing_handler.handle_missing(processed_data)
        return self.trainer.train(self.model, clean_data)
```

**2. Key Architectural Decisions Supporting Scalability:**

**a) Interface Consistency:**
- All models implement same interface (forward, train, predict)
- Preprocessing pipeline remains unchanged
- Deployment code doesn't need modification

**b) Configuration-Driven Design:**
```python
# Easy A/B testing and model comparison
model_configs = {
    'baseline': {'type': 'linear', 'dropout': 0.1},
    'enhanced': {'type': 'neural_net', 'hidden_dims': [16, 8]},
    'polynomial': {'type': 'polynomial', 'degree': 3}
}
```

**c) Gradual Complexity Introduction:**
- Start with linear regression baseline
- Add polynomial features for non-linearity
- Progress to neural networks for complex patterns
- Maintain same preprocessing and deployment pipeline

**Benefits for Future Expansion:**
1. **Risk mitigation:** Can fall back to simpler models if complex ones fail
2. **A/B testing:** Easy comparison between model architectures
3. **Resource scaling:** Choose model complexity based on available compute
4. **Knowledge transfer:** Preprocessing and domain knowledge remain valuable

## Grading Rubric

**Part A (8 points):**
- 2 points each for four solution components
- Evaluation criteria: Technical correctness, practical applicability, constraint satisfaction

**Part B (4 points):**
- 2 points: Accurate comparison of approaches
- 2 points: Well-reasoned trade-off analysis with specific examples

**Part C (3 points):**
- 1.5 points: Scalable architecture design
- 1.5 points: Clear explanation of extensibility benefits

## Related Concepts
- System design for ML applications
- Edge computing constraints
- Data preprocessing pipelines
- Model architecture design
- Software engineering best practices
- Deployment considerations
- Scalable ML systems

## Reference to Material
Integrates concepts from section 3.5 with real-world system design considerations, extending the basic linear regression implementation to production-ready applications.
