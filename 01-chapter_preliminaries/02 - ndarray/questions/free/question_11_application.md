# Question 11: Logical Operations and Filtering

**Question Type:** Applied Problem  
**Difficulty Level:** Medium  
**Learning Objective:** Students can use logical tensor operations for data filtering and analysis  
**Estimated Time:** 5 minutes  

## Question Text

You have sensor data from IoT devices stored in a tensor `temperature_data` with shape (24, 100), representing 24 hours of temperature readings from 100 sensors (values in Celsius).

Using tensor logical operations, solve these tasks:

**Part A:** Create a boolean mask identifying all readings above 35°C (overheating condition)  
**Part B:** Count how many sensors experienced overheating in each hour  
**Part C:** Find which sensors had at least one overheating reading during the day  
**Part D:** Calculate the percentage of total readings that indicate overheating  

## Expected Answer

**Part A: Boolean mask for overheating**
```python
overheating_mask = temperature_data > 35  # Shape: (24, 100)
# This creates a tensor of True/False values
```

**Part B: Count overheating sensors per hour**
```python
overheating_per_hour = (temperature_data > 35).sum(dim=1)  # Shape: (24,)
# Sums True values (1s) along the sensor dimension for each hour
```

**Part C: Sensors with any overheating during the day**
```python
sensors_with_overheating = (temperature_data > 35).any(dim=0)  # Shape: (100,)
# OR to get indices:
overheating_sensor_indices = torch.where(sensors_with_overheating)[0]
```

**Part D: Percentage of overheating readings**
```python
total_readings = temperature_data.numel()  # 24 * 100 = 2400
overheating_count = (temperature_data > 35).sum()
overheating_percentage = (overheating_count / total_readings) * 100
# OR more concisely:
overheating_percentage = (temperature_data > 35).float().mean() * 100
```

## Detailed Explanation

**Logical Operations Principles:**

1. **Boolean Tensors:** Comparisons like `>`, `<`, `==` create boolean tensors with True/False values
2. **Arithmetic with Booleans:** In aggregation, True=1 and False=0, enabling counting
3. **Dimension-wise Operations:** `.any()` and `.all()` can operate along specific dimensions
4. **Boolean Indexing:** Boolean masks can be used to filter data

**Advanced Applications:**
```python
# Find sensors that were consistently hot (>30°C all day)
consistently_hot = (temperature_data > 30).all(dim=0)

# Get actual temperature values for overheating cases
overheating_temps = temperature_data[temperature_data > 35]

# Find the hour with most overheating incidents
worst_hour = (temperature_data > 35).sum(dim=1).argmax()
```

**Memory Efficiency:**
Boolean operations are memory-efficient as they create 1-bit per element rather than full floating-point values.

**Real-world Context:**
- IoT sensor monitoring
- Anomaly detection in time series
- Quality control in manufacturing
- Environmental monitoring systems

## Related Concepts/Topics
- Boolean tensor operations
- Logical comparisons and filtering
- Aggregation with boolean values
- Conditional data analysis
- Time series anomaly detection

## References
Section 2.1.3 "Operations" - Logical statements and binary tensor creation