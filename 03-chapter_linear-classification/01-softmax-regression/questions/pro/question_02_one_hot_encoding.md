# Question 2: One-Hot Encoding Representation

## Question Details
- **Question Number**: 2
- **Question Type**: Fill-in-the-blank
- **Difficulty Level**: Easy
- **Learning Objective**: Students can correctly represent categorical labels using one-hot encoding vectors.
- **Estimated Time**: 3 minutes
- **Related Concepts**: Label representation, categorical data encoding, vector representation

## Question Text

Consider a classification problem with four animal categories: {cat, dog, rabbit, bird}.

Assign positions **in the order the categories are listed above** (left to right): position 0 → cat, position 1 → dog, position 2 → rabbit, position 3 → bird.

Using one-hot encoding with this fixed ordering, complete the vector representations for each category:

- cat: **[___, ___, ___, ___]**
- dog: **[___, ___, ___, ___]**
- rabbit: **[___, ___, ___, ___]**
- bird: **[___, ___, ___, ___]**

Fill in each blank with either **0** or **1**.

## Correct Answer

- cat: **[1, 0, 0, 0]**
- dog: **[0, 1, 0, 0]**
- rabbit: **[0, 0, 1, 0]**
- bird: **[0, 0, 0, 1]**

## Detailed Explanation

### One-Hot Encoding Principles

One-hot encoding represents categorical data as binary vectors where:
1. **Vector length**: Equals the number of categories (4 categories = 4-dimensional vectors)
2. **Single active element**: Exactly one element is 1, all others are 0
3. **Position significance**: Each position corresponds to a specific category
4. **Mutual exclusivity**: Only one category can be active at a time

### Step-by-Step Construction

**Given categories**: {cat, dog, rabbit, bird}
**Assign positions**: 
- Position 0: cat
- Position 1: dog  
- Position 2: rabbit
- Position 3: bird

**Vector construction**:
- **cat**: Activate position 0 → [1, 0, 0, 0]
- **dog**: Activate position 1 → [0, 1, 0, 0]
- **rabbit**: Activate position 2 → [0, 0, 1, 0]
- **bird**: Activate position 3 → [0, 0, 0, 1]

### Key Properties

1. **Orthogonality**: All vectors are orthogonal to each other
2. **Unit norm**: Each vector has L2 norm = 1
3. **Sparsity**: Each vector is sparse (mostly zeros)
4. **Uniqueness**: Each category has a unique representation

### Note on Ordering Convention

The specific ordering of categories is arbitrary in general, but **this question fixes the ordering to match the list sequence** (cat→0, dog→1, rabbit→2, bird→3). In practice, any consistent ordering is valid as long as it is applied uniformly throughout the model. For example, an alternative system might assign:
- dog: [1, 0, 0, 0]
- cat: [0, 1, 0, 0]
- bird: [0, 0, 1, 0]
- rabbit: [0, 0, 0, 1]

What matters is **consistency** throughout the model; the answer above is the unique correct answer for this question because the ordering is specified in the question stem.

### Comparison with Chapter Example

The chapter uses {dog, cat, chicken} with:
- cat: (1, 0, 0)
- chicken: (0, 1, 0)  
- dog: (0, 0, 1)

This follows the same principle with 3 categories instead of 4.

### Why One-Hot Encoding?

1. **No ordinal assumptions**: Prevents the model from assuming false ordering between categories
2. **Equal treatment**: All categories are equidistant from each other
3. **Mathematical compatibility**: Works well with linear operations and gradient descent
4. **Clear interpretation**: Easy to understand which category is predicted

**Reference**: Chapter section on "Label Representation" introduces one-hot encoding with the {dog, cat, chicken} example.