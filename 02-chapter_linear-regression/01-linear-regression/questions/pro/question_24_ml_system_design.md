# Question 24: Complete ML System Design

**Question Type**: System Design Essay  
**Difficulty Level**: Hard  
**Learning Objective**: Integrate linear regression concepts into a complete production machine learning system  
**Estimated Time**: 60+ minutes (bonus/project scope; in-exam focus on Parts A-B only: ~15 minutes)  
**Related Concepts**: System Architecture, MLOps, Production Deployment, End-to-End Pipeline

**Scope note:** Advanced synthesis question drawing on material beyond this chapter (Apache Kafka, Kubernetes, Redis feature stores, MLflow model registries, blue-green deployment, SQL partitioning, Kubernetes HPA). These are production MLOps and distributed systems topics not covered in the d2l linear regression chapter. Intended as bonus/project work rather than a timed exam item. Students should focus conceptually on how linear regression properties (fast inference, interpretability, online learning) motivate its use, rather than on production infrastructure specifics.

## Question:

You are the lead ML engineer tasked with designing a complete machine learning system for a ride-sharing company. The system must predict ride demand across different city zones to optimize driver allocation and pricing.

**Business Requirements:**
- **Scale**: 100,000+ ride requests per hour across 500+ city zones
- **Latency**: Predictions needed within 200ms for real-time pricing
- **Accuracy**: Prediction errors directly impact revenue and customer satisfaction
- **Reliability**: 99.9% uptime required, system must handle traffic spikes
- **Adaptability**: Must adapt to changing patterns (events, weather, holidays)

**Available Data:**
- Historical ride data (2 years): timestamps, locations, prices, demand
- Weather data: real-time and forecasted weather conditions
- Event data: concerts, sports events, conferences with attendance estimates
- Economic indicators: local employment rates, average income by zone
- Real-time data: current ride requests, driver locations, traffic conditions

**Design Challenge:**
Create a comprehensive ML system using linear regression as the core prediction algorithm. Address:

**Part A: System Architecture (4 points)**
Design the overall system architecture including data pipeline, model serving, and integration points. Justify why linear regression is appropriate despite the scale and complexity.

**Part B: Feature Engineering Pipeline (3 points)**
Detail the feature engineering pipeline needed to transform raw data into model inputs. Address temporal aspects, categorical encodings, and real-time feature computation.

**Part C: Model Training and Deployment (3 points)**
Explain the training infrastructure, model versioning, A/B testing framework, and deployment strategy. Include monitoring and alerting systems.

**Part D: Scaling and Performance (3 points)**
Analyze scaling challenges and solutions. Address computational efficiency, data storage, real-time inference, and handling of traffic spikes.

**Part E: Business Integration and Validation (2 points)**
Describe how the system integrates with business operations and how you would validate that the ML system provides business value.

## Correct Answer:

**Part A: System Architecture**

**High-Level Architecture:**

```
[Data Sources] → [Feature Store] → [Model Training] → [Model Registry]
       ↓                  ↑                          ↓
[Real-time Pipeline] → [Prediction Service] ← [Model Serving]
       ↓                  ↓
[Business Systems] ← [API Gateway] → [Monitoring/Alerting]
```

**Component Details:**

**1. Data Infrastructure:**
- **Streaming**: Apache Kafka for real-time ride requests, GPS data
- **Batch processing**: Apache Spark for historical analysis and feature computation
- **Feature Store**: Redis/DynamoDB for real-time features, S3/BigQuery for batch features
- **Data warehouse**: Snowflake/BigQuery for analytical queries and model training data

**2. ML Infrastructure:**
- **Training**: Kubernetes jobs with auto-scaling for batch model training
- **Serving**: High-throughput prediction service with load balancing
- **Model Registry**: MLflow/Kubeflow for model versioning and metadata
- **Experiment Tracking**: Integration with business metrics and A/B testing framework

**3. Integration Points:**
- **Pricing Engine**: Real-time API calls for dynamic pricing decisions
- **Driver Allocation**: Batch predictions for strategic driver positioning
- **Dashboard Systems**: Real-time monitoring for operations teams

**Why Linear Regression is Appropriate:**

**Scalability Benefits:**
- **Fast inference**: O(d) computation per prediction, sub-millisecond latency
- **Memory efficient**: Small model size, can cache in memory
- **Parallelizable**: Easy to distribute across multiple prediction servers

**Business Alignment:**
- **Interpretability**: Operations teams can understand feature impacts
- **Regulatory compliance**: Explainable pricing decisions
- **Debugging**: Clear understanding of why predictions change

**Technical Advantages:**
- **Stable training**: Convex optimization, reliable convergence
- **Online learning**: Can update model incrementally with new data
- **Robustness**: Less prone to catastrophic failures than complex models

**Part B: Feature Engineering Pipeline**

**1. Temporal Features:**

**Time-based Features:**
```python
# Cyclical encoding for temporal patterns
hour_sin = sin(2π * hour / 24)
hour_cos = cos(2π * hour / 24)
day_of_week_sin = sin(2π * day_of_week / 7)
day_of_week_cos = cos(2π * day_of_week / 7)
month_sin = sin(2π * month / 12)
month_cos = cos(2π * month / 12)
```

**Lagged Features:**
- **Historical demand**: Demand 1h ago, 24h ago, 1 week ago
- **Moving averages**: 3-hour, 24-hour, 7-day moving averages
- **Trend indicators**: Rate of change in demand over different time windows

**2. Geospatial Features:**

**Zone Characteristics:**
- **Zone type**: Business district, residential, entertainment (one-hot encoded)
- **Population density**: Normalized by area
- **Economic indicators**: Average income, employment rate (standardized)

**Location Interactions:**
- **Distance to airports/stations**: Travel time to major transportation hubs
- **Nearby zones**: Weighted average demand from adjacent zones
- **Zone connectivity**: Network-based features from road/transit data

**3. Real-time Dynamic Features:**

**Weather Integration:**
```python
# Weather impact on demand
weather_demand_modifier = {
    'rain': 1.3,      # Increased demand
    'snow': 1.8,      # High demand increase
    'clear': 1.0,     # Baseline
    'extreme_heat': 1.2  # Moderate increase
}
```

**Event Features:**
- **Event proximity**: Distance to events, expected attendance
- **Event type impact**: Historical multipliers for different event types
- **Event timing**: Before, during, after event phases

**Supply-Demand Balance:**
- **Driver density**: Current drivers per zone
- **Wait times**: Average pickup time in zone
- **Surge pricing**: Current pricing multiplier

**4. Feature Engineering Pipeline:**

**Batch Processing (Airflow DAGs):**
```python
# Daily feature computation
def compute_historical_features():
    # 7-day moving averages
    # Seasonal decomposition
    # Zone-level aggregations
    return historical_features

def update_zone_characteristics():
    # Economic indicators
    # Population changes
    # Infrastructure updates
    return zone_features
```

**Real-time Processing (Kafka Streams):**
```python
# Real-time feature computation
def enrich_prediction_request(request):
    zone_id = request['zone_id']
    timestamp = request['timestamp']
    
    # Get cached historical features
    hist_features = feature_store.get(f"zone_{zone_id}")
    
    # Compute real-time features
    current_weather = weather_api.get_current(zone_id)
    nearby_demand = get_nearby_demand(zone_id)
    driver_count = get_current_drivers(zone_id)
    
    return combine_features(hist_features, real_time_features)
```

**Part C: Model Training and Deployment**

**1. Training Infrastructure:**

**Data Pipeline:**
```python
# Training data preparation
class TrainingDataPipeline:
    def __init__(self):
        self.feature_store = FeatureStore()
        self.data_validator = DataValidator()
    
    def prepare_training_data(self, start_date, end_date):
        # Extract features and labels
        data = self.feature_store.get_training_data(start_date, end_date)
        
        # Data quality checks
        self.data_validator.validate_schema(data)
        self.data_validator.check_distributions(data)
        
        # Feature preprocessing
        return self.preprocess_features(data)
```

**Model Training:**
```python
# Distributed training with validation
class DemandPredictor:
    def train(self, training_data, validation_data):
        # Feature scaling
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Model training with regularization
        self.model = Ridge(alpha=self.hyperparams['alpha'])
        self.model.fit(X_train_scaled, y_train)
        
        # Validation
        val_predictions = self.predict(X_val)
        val_metrics = self.compute_metrics(y_val, val_predictions)
        
        return val_metrics
```

**2. Model Versioning and Registry:**

**MLflow Integration:**
```python
# Model versioning
with mlflow.start_run():
    # Log parameters
    mlflow.log_params(hyperparams)
    
    # Train model
    model = train_model(training_data)
    
    # Log metrics
    mlflow.log_metrics(validation_metrics)
    
    # Register model
    mlflow.sklearn.log_model(model, "demand_predictor")
    
    # Production promotion
    if validation_metrics['rmse'] < threshold:
        mlflow.register_model(model_uri, "demand_predictor_prod")
```

**3. A/B Testing Framework:**

**Experimentation Setup:**
```python
class ABTestFramework:
    def __init__(self):
        self.experiment_tracker = ExperimentTracker()
    
    def route_prediction_request(self, request):
        user_id = request['user_id']
        experiment_assignment = self.get_experiment_assignment(user_id)
        
        if experiment_assignment == 'control':
            return self.model_v1.predict(request)
        else:
            return self.model_v2.predict(request)
    
    def track_business_metrics(self, prediction, actual_outcome):
        # Track both ML metrics and business metrics
        self.experiment_tracker.log_outcome(
            prediction_error=abs(prediction - actual_outcome),
            business_impact=self.calculate_revenue_impact(prediction, actual_outcome)
        )
```

**4. Deployment Strategy:**

**Blue-Green Deployment:**
- **Blue environment**: Current production model
- **Green environment**: New model version
- **Traffic shifting**: Gradual traffic migration with rollback capability

**Canary Releases:**
- **Canary traffic**: 5% traffic to new model
- **Monitoring period**: 24-48 hours of observation
- **Automated rollback**: If error rates exceed thresholds

**Part D: Scaling and Performance**

**1. Computational Efficiency:**

**Model Optimization:**
```python
# Optimized prediction service
class OptimizedPredictor:
    def __init__(self):
        # Pre-compute and cache static features
        self.zone_features = self.preload_zone_features()
        
        # Vectorized operations for batch predictions
        self.batch_predictor = VectorizedLinearModel()
    
    def predict_batch(self, requests):
        # Batch feature computation
        features = self.compute_features_batch(requests)
        
        # Vectorized prediction
        predictions = self.batch_predictor.predict(features)
        
        return predictions
```

**Caching Strategy:**
- **Feature caching**: Redis for frequently accessed features
- **Prediction caching**: Cache predictions for identical requests
- **Model caching**: Keep models in memory across prediction servers

**2. Data Storage Architecture:**

**Hot/Warm/Cold Storage:**
- **Hot (Redis)**: Real-time features, current predictions
- **Warm (PostgreSQL)**: Recent historical data, model features
- **Cold (S3/BigQuery)**: Long-term storage, model training data

**Data Partitioning:**
```sql
-- Partition by zone and time for efficient queries
CREATE TABLE demand_data (
    zone_id INT,
    timestamp TIMESTAMP,
    demand_count INT,
    features JSONB
) PARTITION BY RANGE (timestamp), HASH (zone_id);
```

**3. Real-time Inference Scaling:**

**Auto-scaling Configuration:**
```yaml
# Kubernetes HPA for prediction service
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: demand-predictor-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: demand-predictor
  minReplicas: 10
  maxReplicas: 100
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Pods
    pods:
      metric:
        name: requests_per_second
      target:
        type: AverageValue
        averageValue: "1000"
```

**Load Balancing:**
- **Geographic routing**: Route requests to nearest data center
- **Zone-based sharding**: Distribute zones across prediction servers
- **Circuit breakers**: Prevent cascade failures during high load

**4. Traffic Spike Handling:**

**Predictive Auto-scaling:**
```python
# Pre-scale based on predicted demand
class PredictiveScaler:
    def scale_for_event(self, event_info):
        expected_demand_increase = self.estimate_event_impact(event_info)
        required_capacity = self.current_capacity * expected_demand_increase
        
        # Pre-scale infrastructure
        self.infrastructure.scale_to(required_capacity)
        
        # Pre-warm caches
        self.cache_manager.pre_warm_event_zones(event_info.zones)
```

**Graceful Degradation:**
- **Fallback predictions**: Use simple heuristics when ML service is overloaded
- **Cache-first**: Serve cached predictions when possible
- **Load shedding**: Drop non-critical requests during extreme load

**Part E: Business Integration and Validation**

**1. Business System Integration:**

**Pricing Engine Integration:**
```python
class DynamicPricingEngine:
    def __init__(self):
        self.demand_predictor = DemandPredictor()
        self.pricing_model = PricingModel()
    
    def calculate_price(self, ride_request):
        # Get demand prediction
        predicted_demand = self.demand_predictor.predict(ride_request)
        
        # Calculate supply-demand ratio
        current_supply = self.get_available_drivers(ride_request.zone)
        supply_demand_ratio = current_supply / predicted_demand
        
        # Dynamic pricing
        base_price = self.get_base_price(ride_request)
        surge_multiplier = self.pricing_model.calculate_surge(supply_demand_ratio)
        
        return base_price * surge_multiplier
```

**Driver Allocation System:**
```python
# Strategic driver positioning
class DriverAllocationOptimizer:
    def optimize_driver_positions(self):
        # Get predictions for all zones
        zone_predictions = self.get_zone_demand_predictions()
        
        # Current driver distribution
        current_distribution = self.get_current_driver_locations()
        
        # Optimize allocation
        optimal_allocation = self.solve_allocation_problem(
            predicted_demand=zone_predictions,
            current_supply=current_distribution,
            constraints=self.get_business_constraints()
        )
        
        return optimal_allocation
```

**2. Business Value Validation:**

**Revenue Impact Tracking:**
```python
class BusinessMetricsTracker:
    def measure_ml_impact(self):
        # Revenue metrics
        revenue_lift = self.calculate_revenue_lift()
        conversion_improvement = self.measure_conversion_rates()
        customer_satisfaction = self.track_satisfaction_scores()
        
        # Operational metrics
        driver_utilization = self.measure_driver_efficiency()
        wait_time_reduction = self.track_customer_wait_times()
        
        # Cost metrics
        operational_cost_savings = self.calculate_cost_savings()
        
        return {
            'revenue_impact': revenue_lift,
            'customer_metrics': {
                'satisfaction': customer_satisfaction,
                'wait_times': wait_time_reduction
            },
            'operational_metrics': {
                'driver_utilization': driver_utilization,
                'cost_savings': operational_cost_savings
            }
        }
```

**A/B Testing for Business Metrics:**
- **Control group**: Original demand prediction system
- **Treatment group**: New linear regression system
- **Business KPIs**: Revenue per ride, customer satisfaction, driver earnings
- **Statistical testing**: Confidence intervals, significance testing

**Stakeholder Reporting:**
```python
# Automated business reports
class BusinessReporting:
    def generate_weekly_report(self):
        return {
            'prediction_accuracy': self.calculate_mape(),
            'business_impact': {
                'revenue_change': self.revenue_impact(),
                'cost_savings': self.operational_savings(),
                'customer_satisfaction': self.satisfaction_scores()
            },
            'operational_insights': {
                'top_performing_zones': self.get_best_zones(),
                'improvement_opportunities': self.identify_weak_zones()
            }
        }
```

## Explanation:

**System Design Principles:**

1. **Scalability by Design**: Every component designed to handle 10x current load
2. **Reliability First**: Multiple failure modes addressed with graceful degradation
3. **Business Value Focus**: Technical decisions driven by business impact
4. **Observability**: Comprehensive monitoring and alerting throughout
5. **Iterative Improvement**: A/B testing and experimentation built-in

**Key Success Factors:**
- **Simple Model, Complex System**: Linear regression enables reliable, scalable predictions
- **Feature Engineering**: Most value comes from domain-specific feature engineering
- **Real-time Architecture**: Streaming data processing enables responsive predictions
- **Business Integration**: Deep integration with pricing and allocation systems
- **Continuous Validation**: Ongoing measurement of both ML and business metrics

**Assessment Criteria:**
- **Technical depth**: Understanding of production ML challenges
- **Business alignment**: Recognition that ML serves business objectives
- **Scalability awareness**: Realistic assessment of scale requirements
- **Integration thinking**: Understanding of ML as part of larger system
- **Practical focus**: Emphasis on what works in production vs. theoretical optimality
