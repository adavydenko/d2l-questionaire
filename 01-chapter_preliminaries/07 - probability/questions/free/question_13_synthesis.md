# Question 13: Designing a Probabilistic System for Autonomous Vehicles

**Difficulty Level:** Hard  
**Question Type:** Complex Design Problem  \n**Learning Objective:** Integrate multiple probability concepts to design a real-world system  \n**Estimated Time:** 20 minutes  

## Question

You're designing the decision-making system for an autonomous vehicle that must handle uncertainty in multiple contexts. The system needs to integrate information from various sensors and make safe driving decisions.

**System Components:**
- **Sensor inputs:** Camera, LiDAR, GPS (each with different reliability)
- **Environmental factors:** Weather, traffic density, road conditions  
- **Decision outputs:** Speed, lane changes, braking intensity

**Your Tasks:**

### Part A: Uncertainty Modeling (8 points)
1. Identify and categorize the types of uncertainty in this system (aleatoric vs epistemic)
2. For each sensor type, explain how you would model measurement uncertainty
3. How would you handle the temporal aspect of uncertainty (predictions about future states)?

### Part B: Probabilistic Inference Framework (7 points)  
1. Design a probabilistic model that combines multiple sensor inputs using Bayes' theorem
2. Explain how you would handle conditional independence assumptions between sensors
3. Describe how you would update beliefs about the environment as new sensor data arrives

### Part C: Decision Making Under Uncertainty (5 points)
1. How would you use expected value calculations to choose between different driving actions?
2. Explain how you would balance safety (avoiding accidents) vs efficiency (reaching destination quickly)
3. Describe how your system would handle "edge cases" with high uncertainty

## Model Answer

### Part A: Uncertainty Modeling

#### 1. Uncertainty Categories

**Aleatoric (Irreducible) Uncertainty:**
- **Sensor noise:** Fundamental physical limitations of cameras, LiDAR
- **Environmental randomness:** Unpredictable human driver behavior, weather fluctuations
- **Measurement precision:** Quantum limitations in GPS signals
- **Physical dynamics:** Road surface variations, tire-road interaction

**Epistemic (Reducible) Uncertainty:**
- **Model uncertainty:** Limited training data for rare scenarios
- **Sensor calibration uncertainty:** Unknown systematic biases
- **Map accuracy:** Outdated or incomplete road information  
- **Algorithm limitations:** CNN accuracy on unseen object types

#### 2. Sensor Uncertainty Modeling

**Camera System:**
```
P(observed_object | true_object, conditions) ~ N(μ_camera, Σ_camera)
```
- **Aleatoric component:** Weather-dependent noise, lighting variations
- **Epistemic component:** Training data limitations for new object types
- **Modeling approach:** Bayesian CNN with Monte Carlo Dropout

**LiDAR System:**
```
P(distance_measurement | true_distance, conditions) ~ N(d_true, σ²_lidar)
```
- **Distance uncertainty:** Gaussian with variance dependent on range and reflectivity
- **Occlusion probability:** Discrete event modeling for blocked measurements
- **Resolution effects:** Spatial discretization uncertainty

**GPS System:**
```
P(position | true_position, satellite_config) ~ N(pos_true, Σ_gps)
```
- **Multipath effects:** Non-Gaussian error distributions in urban canyons
- **Satellite geometry:** Time-varying uncertainty based on HDOP
- **Integration with inertial navigation:** Kalman filtering approach

#### 3. Temporal Uncertainty

**Prediction Model:**
```
P(state_t+Δt | state_t, action_t) = ∫ P(state_t+Δt | hidden_dynamics) P(hidden_dynamics | history) d(hidden_dynamics)
```

**Approaches:**
- **Kalman filtering:** For linear dynamics with Gaussian uncertainty
- **Particle filtering:** For non-linear dynamics and complex uncertainty
- **Temporal Bayesian networks:** For modeling dependencies across time
- **Uncertainty propagation:** Monte Carlo simulation of future trajectories

### Part B: Probabilistic Inference Framework

#### 1. Multi-sensor Bayesian Fusion

**Hierarchical Model:**
```
P(environment_state | all_sensors) ∝ P(environment_state) × ∏ᵢ P(sensor_i | environment_state)
```

**Prior:** P(environment_state) based on:
- Historical traffic patterns
- Road geometry and rules
- Weather forecast information

**Likelihood for each sensor:**
- Camera: P(image | objects, weather, lighting)
- LiDAR: P(point_cloud | objects, atmospheric_conditions)  
- GPS: P(position_measurement | true_position, satellite_geometry)

**Posterior inference:**
- Variational Bayes for computational efficiency
- Particle filter for complex, multi-modal posteriors
- Expectation propagation for factorized approximations

#### 2. Conditional Independence Assumptions

**Reasonable Assumptions:**
- Sensor noise is independent across sensors (different physical principles)
- Measurements are conditionally independent given true environment state
- Temporal independence of sensor noise (no correlation across time steps)

**Dependencies to Model:**
- **Weather effects:** Rain affects both camera and LiDAR simultaneously
- **Vibration:** Vehicle dynamics affect all sensors coherently
- **Systematic biases:** Calibration errors may be correlated

**Handling Violations:**
- Copula models for non-independent sensor errors
- Hierarchical structure to capture common cause variations
- Robust inference methods when independence assumptions fail

#### 3. Sequential Belief Updates

**Recursive Bayesian Estimation:**
```
P(state_t | data_1:t) = η P(data_t | state_t) ∫ P(state_t | state_t-1) P(state_t-1 | data_1:t-1) d(state_t-1)
```

**Implementation:**
- **Extended Kalman Filter:** For approximately linear dynamics
- **Unscented Kalman Filter:** For moderate non-linearities
- **Particle Filter:** For arbitrary non-linearities and multimodal posteriors

**Adaptive Learning:**
- Online parameter estimation for sensor reliability
- Change point detection for varying environmental conditions
- Meta-learning for rapid adaptation to new scenarios

### Part C: Decision Making Under Uncertainty

#### 1. Expected Value Decision Framework

**Utility Function Design:**
```
U(action, outcome) = w_safety × Safety(outcome) + w_efficiency × Efficiency(outcome) + w_comfort × Comfort(outcome)
```

**Expected Utility Calculation:**
```
EU(action) = ∫ U(action, outcome) P(outcome | action, current_beliefs) d(outcome)
```

**Action Space:**
- Continuous: steering angle, acceleration/braking
- Discrete: lane change decisions, route choices
- Hybrid: maneuver selection with continuous parameter tuning

#### 2. Safety vs Efficiency Trade-off

**Multi-objective Optimization:**
- **Risk-averse utility:** Exponential penalty for accident probability
- **Conditional Value at Risk (CVaR):** Focus on worst-case scenarios
- **Pareto optimal solutions:** Trade-off frontier between safety and speed

**Dynamic Weight Adjustment:**
```
w_safety(uncertainty_level) = base_weight × (1 + α × uncertainty_measure)
```

**Context-sensitive priorities:**
- School zones: Higher safety weights
- Highway: Efficiency-focused with safety constraints
- Emergency scenarios: Safety-only mode

#### 3. High-Uncertainty Edge Cases

**Uncertainty Quantification:**
- **Entropy measures:** H(P(environment | sensors)) for decision uncertainty  
- **Mutual information:** Between sensors for information value
- **Predictive variance:** For outcome uncertainty

**Edge Case Strategies:**
- **Conservative defaults:** Default to safest action when uncertainty exceeds threshold
- **Information gathering:** Active sensing to reduce critical uncertainties
- **Human handoff:** Transfer control when system uncertainty is too high
- **Safe stopping:** Gradual deceleration to safe state when options are unclear

**Threshold Management:**
```
if max_uncertainty > safety_threshold:
    action = conservative_policy(current_state)
elif prediction_confidence < efficiency_threshold:
    action = information_gathering_policy(current_state)  
else:
    action = optimal_policy(current_beliefs)
```

### Integration and System Architecture

**Hierarchical Decision Structure:**
1. **Perception layer:** Sensor fusion with uncertainty quantification
2. **Prediction layer:** Future state estimation with confidence bounds
3. **Planning layer:** Multi-objective optimization under uncertainty
4. **Control layer:** Robust control with uncertainty propagation

**Real-time Constraints:**
- Anytime algorithms for decision-making under time pressure
- Approximate inference methods for computational efficiency
- Precomputed decision trees for common scenarios
- Fail-safe mechanisms for system overload

## Related Concepts
- Sensor fusion and Kalman filtering  
- Decision theory and utility maximization
- Robust control under uncertainty
- Real-time probabilistic inference
- Safety-critical system design
- Multi-agent systems (other vehicles)

## Assessment Criteria
- Technical depth and accuracy (40%)
- Integration of probability concepts (25%)
- Practical feasibility considerations (20%)
- Innovation and creativity (15%)