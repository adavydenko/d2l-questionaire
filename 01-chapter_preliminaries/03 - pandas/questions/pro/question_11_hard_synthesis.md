# Question 11 - Synthesis & Analysis (Hard)

## **Question Details**
- **Question Number:** 11
- **Question Type:** Design Problem
- **Difficulty Level:** Hard
- **Learning Objective:** Integrate multiple preprocessing concepts to design a comprehensive data pipeline
- **Estimated Time:** 25 minutes

**Scope note:** Advanced synthesis question drawing on material well beyond this pandas tutorial chapter (real-time sensor fusion, Kalman filtering, autonomous-vehicle safety engineering, multimodal deep-learning architectures, edge computing). Intended as a bonus or project-work item rather than a timed in-class exam question.

## **Question Text**
You are the lead data scientist for a autonomous vehicle company. Your team needs to process sensor data from multiple sources for a deep learning model that predicts driving decisions. The data challenges include:

**Data Sources:**
- **Camera feeds**: RGB values, sometimes corrupted (missing pixels)
- **LiDAR**: Distance measurements, occasional sensor failures (entire missing scans)
- **GPS**: Latitude/longitude, intermittent signal loss in tunnels/urban canyons
- **Weather sensors**: Temperature, humidity, visibility (missing during maintenance)
- **Traffic data**: Speed limits, road conditions (varies by region, sometimes unavailable)

**Constraints:**
- Real-time processing required (low latency)
- Safety-critical application (high reliability)
- Multiple deep learning frameworks used by different teams (PyTorch, TensorFlow)
- Data must be standardized across global deployments

**Design Task:**
Create a comprehensive preprocessing strategy that addresses:
1. **Missing value handling** for each data type with safety considerations
2. **Integration approach** for combining multiple data modalities
3. **Framework compatibility** ensuring consistent tensor outputs
4. **Validation pipeline** to detect preprocessing failures
5. **Scalability** for real-time deployment

Justify your design decisions considering the safety-critical nature and the preprocessing principles from the tutorial.

## **Answer**
**Expected Answer:**

A comprehensive design should address:

**1. Missing Value Handling Strategy:**

**Camera Data (RGB values):**
- **Strategy**: Spatial interpolation for isolated missing pixels, fallback to last valid frame for corrupted regions
- **Justification**: Visual continuity is crucial for object detection; mean imputation would create artifacts
- **Safety**: Implement corruption detection; switch to LiDAR-primary mode if >10% corruption

**LiDAR Data (Distance measurements):**
- **Strategy**: No imputation for missing scans; use temporal interpolation from previous valid scan
- **Justification**: False distance data could cause collisions; better to rely on slightly outdated accurate data
- **Safety**: Immediate fallback to conservative driving mode if consecutive scans fail

**GPS Data (Location coordinates):**
- **Strategy**: Kalman filtering with inertial measurement unit (IMU) integration
- **Justification**: Location accuracy is safety-critical; sophisticated prediction better than simple mean imputation
- **Safety**: Switch to manual/assisted mode if GPS unavailable >30 seconds

**Weather/Traffic Data (Categorical/Numerical):**
- **Strategy**: Use `dummy_na=True` for categorical weather conditions, conservative defaults for missing traffic data
- **Justification**: Missing weather data indicates "unknown conditions" (meaningful); traffic data gets conservative speed limits
- **Safety**: Default to worst-case scenarios when data unavailable

**2. Integration Approach:**

```python
class AutonomousVehiclePreprocessor:
    def __init__(self):
        self.safety_thresholds = {
            'camera_corruption_limit': 0.10,
            'lidar_failure_timeout': 0.1,  # 100ms
            'gps_loss_timeout': 30.0  # 30 seconds
        }
    
    def preprocess_multimodal(self, sensor_data):
        # 1. Individual sensor preprocessing
        camera_processed = self.preprocess_camera(sensor_data['camera'])
        lidar_processed = self.preprocess_lidar(sensor_data['lidar'])
        gps_processed = self.preprocess_gps(sensor_data['gps'])
        weather_processed = self.preprocess_weather(sensor_data['weather'])
        
        # 2. Safety validation
        safety_status = self.validate_safety_conditions(
            camera_processed, lidar_processed, gps_processed
        )
        
        # 3. Feature fusion
        integrated_features = self.fuse_modalities(
            camera_processed, lidar_processed, gps_processed, weather_processed
        )
        
        return integrated_features, safety_status
    
    def preprocess_weather(self, weather_data):
        # Handle categorical weather with meaningful NaN
        weather_encoded = pd.get_dummies(weather_data, dummy_na=True)
        # Conservative imputation for numerical weather
        weather_encoded = weather_encoded.fillna(weather_encoded.quantile(0.25))  # Use 25th percentile (conservative)
        return weather_encoded
```

**3. Framework Compatibility:**

```python
def convert_to_framework(data, framework='pytorch'):
    """Convert preprocessed data to framework-specific tensors"""
    numpy_data = data.to_numpy(dtype=np.float32)  # Consistent precision
    
    if framework == 'pytorch':
        return torch.tensor(numpy_data, dtype=torch.float32)
    elif framework == 'tensorflow':
        return tf.constant(numpy_data, dtype=tf.float32)
    elif framework == 'jax':
        return jnp.array(numpy_data, dtype=jnp.float32)
    else:
        raise ValueError(f"Unsupported framework: {framework}")
```

**4. Validation Pipeline:**

```python
class PreprocessingValidator:
    def validate_pipeline(self, input_data, processed_data):
        checks = {
            'shape_consistency': self.check_tensor_shapes(processed_data),
            'value_ranges': self.check_value_ranges(processed_data),
            'missing_data_ratio': self.check_missing_ratios(input_data),
            'temporal_continuity': self.check_temporal_gaps(input_data),
            'safety_violations': self.check_safety_conditions(processed_data)
        }
        return all(checks.values()), checks
```

**5. Scalability Considerations:**

- **Caching**: Pre-compute weather/traffic encodings for regions
- **Parallel Processing**: Use multiprocessing for independent sensor streams
- **Memory Management**: Sliding window approach for temporal data
- **Edge Computing**: Deploy lightweight preprocessing on vehicle hardware

**Key Design Principles:**

1. **Safety First**: When in doubt, choose conservative approaches over optimal performance
2. **Graceful Degradation**: System should continue operating with reduced capability rather than failing
3. **Transparency**: All preprocessing decisions should be logged for safety audits
4. **Validation**: Continuous monitoring of preprocessing quality and safety metrics
5. **Domain Knowledge**: Leverage automotive expertise rather than generic statistical methods

**Critical Differences from Tutorial Approach:**
- Safety overrides statistical optimality
- Domain-specific imputation strategies
- Real-time constraints limit complex imputation methods
- Conservative defaults instead of mean imputation
- Integrated validation and fallback systems

## **Related Concepts/Topics**
- Multimodal data fusion
- Safety-critical system design
- Real-time data processing
- Automotive sensor technologies
- Fault-tolerant system architecture
- Edge computing constraints

## **Industry Application**
This comprehensive approach reflects real-world challenges in autonomous vehicle development, where preprocessing decisions directly impact passenger safety and system reliability.