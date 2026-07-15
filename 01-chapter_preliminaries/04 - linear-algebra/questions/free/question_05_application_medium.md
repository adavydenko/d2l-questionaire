# Question 5 - Application (Medium)

## Question Details
- **Question Number:** 5
- **Difficulty Level:** Medium
- **Question Type:** Problem Solving with Analysis
- **Learning Objective:** Apply tensor reduction operations and understand broadcasting in practical data analysis
- **Estimated Time:** 6 minutes

## Question

You are working with a dataset containing daily temperature readings from weather stations across different cities. The data is stored in a 3D tensor with dimensions representing:
- **Axis 0**: Cities (5 cities)
- **Axis 1**: Days (30 days)
- **Axis 2**: Measurements per day (24 hourly readings)

So your tensor `temperature_data` has shape `(5, 30, 24)`.

**Your tasks:**

1. **Calculate the overall mean temperature** for each city, averaged across all days and all hourly readings (i.e., collapse both the days axis and the hours axis). What operation would you use, and what would be the resulting tensor shape?

2. **Find the maximum temperature recorded in each city** during the entire month. What operation and resulting shape?

3. **Compute the temperature variance for each hour of the day** across all cities and all days. What operation and resulting shape?

4. **Create a normalized version** where each city's temperatures are normalized by subtracting that city's mean temperature and dividing by its standard deviation. Explain the broadcasting behavior.

5. **Calculate the city-to-city temperature covariance** by computing the dot product of daily average temperatures. What preprocessing is needed?

## Correct Answer

### 1. Overall Mean Temperature per City

**Operation**: Mean over days (axis 1) and hours (axis 2), collapsing both axes to produce one scalar per city

**Mathematical expression**: 
```python
daily_avg_per_city = temperature_data.mean(axis=[1, 2])
# OR equivalently:
daily_avg_per_city = temperature_data.sum(axis=[1, 2]) / (30 * 24)
```

**Resulting shape**: `(5,)` - one average temperature per city

**Interpretation**: Each of the 5 scalar values represents the single overall mean temperature for one city, averaged across all 30 days and all 24 hourly readings (720 measurements per city).

### 2. Maximum Temperature per City

**Operation**: Take maximum over days (axis 1) and hours (axis 2)

**Mathematical expression**:
```python
max_temp_per_city = temperature_data.max(axis=[1, 2])
# OR using nested operations:
max_temp_per_city = temperature_data.max(axis=1).max(axis=1)
```

**Resulting shape**: `(5,)` - one maximum temperature per city

**Interpretation**: The highest temperature recorded in each city during the entire month.

### 3. Temperature Variance per Hour

**Operation**: Compute variance over cities (axis 0) and days (axis 1)

**Mathematical expression**:
```python
hourly_variance = temperature_data.var(axis=[0, 1])
# OR step by step:
hourly_mean = temperature_data.mean(axis=[0, 1])  # Shape: (24,)
hourly_variance = ((temperature_data - hourly_mean) ** 2).mean(axis=[0, 1])
```

**Resulting shape**: `(24,)` - one variance value per hour of the day

**Interpretation**: Shows which hours of the day have more variable temperatures across all cities and days (e.g., midday might have higher variance).

### 4. City-wise Normalization (Z-score)

**Operation**: Subtract mean and divide by standard deviation for each city

**Mathematical expression**:
```python
# Calculate city-wise statistics
city_means = temperature_data.mean(axis=[1, 2], keepdims=True)  # Shape: (5, 1, 1)
city_stds = temperature_data.std(axis=[1, 2], keepdims=True)    # Shape: (5, 1, 1)

# Normalize
normalized_data = (temperature_data - city_means) / city_stds
```

**Broadcasting behavior**:
- `city_means` shape `(5, 1, 1)` broadcasts to `(5, 30, 24)`
- `city_stds` shape `(5, 1, 1)` broadcasts to `(5, 30, 24)`
- Each city's data is normalized using only that city's statistics
- Result shape: `(5, 30, 24)` (same as original)

**Resulting interpretation**: Each city now has mean=0 and std=1, making cities comparable despite different climate conditions.

### 5. City-to-City Temperature Covariance

**Preprocessing needed**:
1. Calculate daily averages for each city: shape `(5, 30)`
2. Center the data (subtract mean) for each city
3. Compute dot products between city pairs

**Mathematical expression**:
```python
# Step 1: Daily averages per city
daily_temps = temperature_data.mean(axis=2)  # Shape: (5, 30)

# Step 2: Center the data
centered_temps = daily_temps - daily_temps.mean(axis=1, keepdims=True)

# Step 3: Sample covariance matrix via dot product
covariance_matrix = centered_temps @ centered_temps.T / 29  # Shape: (5, 5)
# Divide by (n-1) for unbiased sample covariance
```

**Resulting shape**: `(5, 5)` - covariance matrix between all city pairs

**Interpretation**: Element (i,j) shows the sample covariance between city i and city j's daily average temperatures. Diagonal entries are each city's sample variance.

## Detailed Explanation

### Key Tensor Operations Used

1. **Reduction with axis specification**: `mean(axis=[1, 2])` reduces along multiple axes
2. **keepdims parameter**: Maintains tensor structure for broadcasting
3. **Broadcasting**: Automatic expansion of smaller tensors
4. **Matrix multiplication**: `@` operator for covariance computation

### Broadcasting Rules Demonstrated

When normalizing with city-wise statistics:
- Original: `(5, 30, 24)`
- City means: `(5, 1, 1)` → broadcasts to `(5, 30, 24)`
- The `1` dimensions are expanded by copying values along those axes
- Each city's 720 measurements (30×24) use that city's single mean/std values

### Real-World Applications

These operations are common in:
- **Climate data analysis**: Temperature, precipitation patterns
- **Financial data**: Stock prices across time and companies
- **Medical data**: Patient vital signs over time
- **Computer vision**: Image processing with height×width×channels

### Performance Considerations

- **Vectorized operations**: Much faster than nested loops
- **Memory efficiency**: In-place operations when possible
- **GPU acceleration**: These operations are highly parallelizable
- **Numerical stability**: Use `keepdims=True` for safer broadcasting

## Related Concepts
- **Data normalization**: Z-score, min-max scaling
- **Statistical analysis**: Covariance, correlation, variance, aggregation
- **Dimensionality reduction**: PCA often uses similar operations
- **Time series analysis**: Rolling windows, seasonal decomposition