# Question 23: Temporal Distribution Shift in Time Series

**Type:** Complex Integration Problem  
**Difficulty:** Hard  
**Learning Objective:** Synthesize temporal modeling with distribution shift concepts  
**Estimated Time:** 30 minutes

**Scope note:** Advanced synthesis question drawing on material beyond d2l chapter 3.7 (specifically: CUSUM and HMM-based change-point detection from signal processing/econometrics, PELT algorithm from the `ruptures` library, Chow test for structural breaks, and hierarchical temporal neural architectures). Intended as bonus/project work rather than a timed exam item.

## Question

You're developing a financial forecasting system that must handle multiple types of temporal distribution shift:

1. **Regime changes:** Market conditions shift abruptly (bull ↔ bear markets)
2. **Seasonal drift:** Patterns evolve gradually over time
3. **Structural breaks:** Fundamental relationships change due to external events
4. **Concept evolution:** The meaning of financial indicators changes

**Challenge:** Design a unified framework that can:
- Detect different types of temporal shift
- Adapt predictions appropriately for each type
- Maintain performance across multiple time horizons
- Provide uncertainty estimates that reflect shift uncertainty

**Your solution should address:**
1. **Detection mechanisms** for each shift type
2. **Adaptation strategies** tailored to shift characteristics  
3. **Model architecture** that supports temporal adaptation
4. **Evaluation methodology** for temporal shift robustness

## Answer

**Correct Answer:**

**Unified Temporal Shift Framework (UTSF)**

**1. Detection Mechanisms:**

**A. Regime Change Detection:**
```python
# pip install hmmlearn
from hmmlearn.hmm import GaussianHMM
import numpy as np

class RegimeDetector:
    def __init__(self):
        self.hmm_model = GaussianHMM(n_components=3, covariance_type="diag",
                                     n_iter=100)  # Bull/Bear/Neutral
        self._cusum_threshold = 3.0  # standard-deviation units
        self._cusum_state = 0.0
        
    def _cusum_detect(self, series: np.ndarray) -> float:
        """One-sided CUSUM on z-scored series; returns cumulative sum."""
        z = (series - series.mean()) / (series.std() + 1e-9)
        s = 0.0
        for val in z:
            s = max(0.0, s + val - 0.5)
        return s

    def detect_regime_change(self, returns: np.ndarray,
                             volatility: np.ndarray) -> bool:
        # Multi-signal approach
        obs = np.column_stack([returns, volatility])
        self.hmm_model.fit(obs)
        states = self.hmm_model.predict(obs)
        # Regime change flagged when the most recent state differs from prior
        hmm_signal = int(states[-1] != states[-2]) if len(states) > 1 else 0
        cusum_signal = self._cusum_detect(volatility)
        regime_score = 0.5 * hmm_signal + 0.5 * (cusum_signal /
                                                    self._cusum_threshold)
        return regime_score > 1.0
```

**B. Seasonal Drift Detection:**
```python
class SeasonalDriftDetector:
    def detect_drift(self, time_series, window_size=252):  # 1 year
        seasonal_components = []
        for i in range(len(time_series) - window_size):
            window = time_series[i:i+window_size]
            seasonal = extract_seasonal_component(window)
            seasonal_components.append(seasonal)
        
        # Detect gradual changes in seasonal patterns
        drift_score = calculate_seasonal_divergence(seasonal_components)
        return drift_score
```

**C. Structural Break Detection:**
```python
# pip install ruptures
import ruptures as rpt

class StructuralBreakDetector:
    def __init__(self, n_breaks: int = 3, penalty: float = 10.0):
        self.n_breaks = n_breaks   # expected maximum number of breakpoints
        self.penalty = penalty     # PELT penalty (BIC-like)
        
    def detect_breaks(self, features, targets, external_events):
        # Statistical detection via PELT (Pruned Exact Linear Time)
        signal = np.asarray(targets).reshape(-1, 1)
        algo = rpt.Pelt(model="rbf").fit(signal)
        statistical_breaks = algo.predict(pen=self.penalty)  # list of break indices
        
        # Event-driven analysis
        event_breaks = self.analyze_event_impact(external_events, targets)
        
        return self.combine_break_signals(statistical_breaks, event_breaks)
```

**D. Concept Evolution Detection:**
```python
class ConceptEvolutionDetector:
    def detect_concept_drift(self, feature_importance, model_performance):
        # Track changes in feature importance over time
        importance_drift = self.track_importance_changes(feature_importance)
        
        # Monitor prediction accuracy patterns
        performance_drift = self.analyze_performance_degradation(model_performance)
        
        return importance_drift, performance_drift
```

**2. Adaptation Strategies:**

**A. Regime-Specific Adaptation:**
```python
class RegimeAdaptiveModel:
    def __init__(self):
        self.regime_models = {
            'bull': BullMarketModel(),
            'bear': BearMarketModel(), 
            'neutral': NeutralMarketModel()
        }
        self.regime_detector = RegimeDetector()
        
    def predict(self, features):
        current_regime = self.regime_detector.current_regime
        return self.regime_models[current_regime].predict(features)
```

**B. Gradual Adaptation for Seasonal Drift:**
```python
class AdaptiveSeasonalModel:
    def update_seasonal_components(self, new_data, learning_rate=0.01):
        # Exponential moving average for seasonal patterns
        new_seasonal = extract_seasonal_component(new_data)
        self.seasonal_pattern = (
            (1 - learning_rate) * self.seasonal_pattern + 
            learning_rate * new_seasonal
        )
```

**C. Structural Break Response:**
```python
class StructuralAdaptiveModel:
    def handle_structural_break(self, break_point, break_type):
        if break_type == 'parameter_change':
            # Retrain with post-break data
            self.retrain_from_breakpoint(break_point)
        elif break_type == 'relationship_change':
            # Update model architecture
            self.update_feature_relationships()
        elif break_type == 'fundamental_change':
            # Complete model replacement
            self.initialize_new_model()
```

**3. Model Architecture:**

**Hierarchical Temporal Architecture:**
```python
import torch
import torch.nn as nn

class TemporalAdaptiveNet(nn.Module):
    def __init__(self):
        # Multi-scale temporal processing
        self.short_term_lstm = nn.LSTM(input_size=64, hidden_size=128, num_layers=2, batch_first=True)
        self.medium_term_gru = nn.GRU(input_size=64, hidden_size=64, num_layers=1, batch_first=True)
        encoder_layer = nn.TransformerEncoderLayer(d_model=256, nhead=8, batch_first=True)
        self.long_term_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # Adaptive components
        self.regime_attention = RegimeAttention()
        self.temporal_adapter = TemporalAdapter()
        self.uncertainty_estimator = UncertaintyNet()
        
    def forward(self, x, temporal_context):
        # Multi-scale feature extraction
        short_features = self.short_term_lstm(x[:, -30:])  # Last 30 days
        medium_features = self.medium_term_gru(x[:, -252:])  # Last year
        long_features = self.long_term_transformer(x)  # Full history
        
        # Temporal adaptation
        adapted_features = self.temporal_adapter(
            short_features, medium_features, long_features, temporal_context
        )
        
        # Regime-aware prediction
        regime_weights = self.regime_attention(temporal_context)
        prediction = self.predict_with_regime_weights(adapted_features, regime_weights)
        
        # Uncertainty estimation
        uncertainty = self.uncertainty_estimator(adapted_features, temporal_context)
        
        return prediction, uncertainty
```

**4. Evaluation Methodology:**

**A. Temporal Cross-Validation:**
```python
class TemporalCrossValidator:
    def __init__(self, shift_types=['regime', 'seasonal', 'structural', 'concept']):
        self.shift_types = shift_types
        
    def evaluate_shift_robustness(self, model, data, shifts):
        results = {}
        
        for shift_type in self.shift_types:
            # Create synthetic shifts of each type
            shifted_data = self.generate_synthetic_shift(data, shift_type)
            
            # Evaluate adaptation performance
            adaptation_score = self.test_adaptation(model, shifted_data)
            results[shift_type] = adaptation_score
            
        return results
```

**B. Shift-Aware Metrics:**
```python
class ShiftAwareMetrics:
    def calculate_shift_adjusted_performance(self, predictions, targets, shift_indicators, uncertainty_estimates):
        metrics = {}
        
        # Standard performance metrics
        metrics['mse'] = mean_squared_error(predictions, targets)
        metrics['mae'] = mean_absolute_error(predictions, targets)
        
        # Shift-specific metrics
        for shift_type in ['regime', 'seasonal', 'structural', 'concept']:
            shift_mask = shift_indicators[shift_type]
            metrics[f'{shift_type}_mse'] = mean_squared_error(
                predictions[shift_mask], targets[shift_mask]
            )
            
        # Adaptation speed metrics
        metrics['adaptation_lag'] = self.calculate_adaptation_lag(predictions, targets)
        
        # Uncertainty calibration
        metrics['uncertainty_calibration'] = self.evaluate_uncertainty_calibration(
            predictions, targets, uncertainty_estimates
        )
        
        return metrics
```

## Key Innovations

**1. Unified Detection:** Single framework handles multiple shift types
**2. Context-Aware Adaptation:** Different strategies for different shifts
**3. Uncertainty Quantification:** Shift uncertainty incorporated into predictions
**4. Hierarchical Processing:** Multiple time scales handled simultaneously

## Theoretical Contributions

**Temporal Invariance Principle:** Some patterns are invariant across time scales
**Adaptive Capacity:** Model's ability to handle different adaptation requirements
**Shift Taxonomy:** Systematic classification of temporal distribution shifts

## Related Concepts
- Time Series Analysis
- Change Point Detection
- Regime Switching Models
- Concept Drift
- Temporal Neural Networks