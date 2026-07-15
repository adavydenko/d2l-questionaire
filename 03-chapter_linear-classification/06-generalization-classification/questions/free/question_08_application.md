# Question 8: VC Dimension Applications

**Type:** Problem Solving  
**Difficulty:** Medium  
**Learning Objective:** Calculate and interpret VC dimensions for simple model classes  
**Estimated Time:** 8 minutes

## Question
Consider the following model classes for binary classification:

1. **Linear classifiers in 2D:** Lines that separate the plane into two regions
2. **Axis-aligned rectangles in 2D:** Rectangles whose sides are parallel to the coordinate axes
3. **Single decision stumps (depth-1 trees) in 2D:** Trees that make one binary split by thresholding a single chosen feature (either x₁ or x₂); the split produces two axis-aligned half-planes

For each model class:
a) Determine the VC dimension
b) Provide a brief explanation or proof sketch
c) Give an example showing why the VC dimension cannot be higher

## Correct Answer

**1. Linear classifiers in 2D: VC dimension = 3**

a) **VC dimension = 3**

b) **Proof sketch:**
- Can shatter any 3 points not on the same line
- For any labeling of 3 points, we can find a line that correctly separates positive from negative examples
- Example: Place 3 points forming a triangle - any binary labeling can be achieved

c) **Why not 4:** In 2D, any 4 points will have at least one point inside the convex hull of the other three. No line can separate that interior point from the exterior points while maintaining arbitrary labelings.

**2. Axis-aligned rectangles in 2D: VC dimension = 4**

a) **VC dimension = 4**

b) **Proof sketch:**
- Place 4 points forming an axis-aligned pattern (like corners of a rectangle)
- For any binary labeling, we can find an axis-aligned rectangle that includes exactly the positive points
- The rectangle can be positioned and sized to include any subset of the 4 points

c) **Why not 5:** With 5 points in general position, we cannot always find an axis-aligned rectangle to achieve certain labelings (e.g., when positive points are in a checkerboard pattern).

**3. Single decision stumps (depth-1 trees) in 2D: VC dimension = 2**

a) **VC dimension = 2**

b) **Proof sketch:**
- A single threshold split on one chosen feature (x₁ or x₂) partitions 2D space into two half-planes separated by a vertical or horizontal line
- Can shatter any 2 points: if the two points differ on at least one feature, choose that feature and place the threshold between them to achieve either labeling
- Even though there are two features to choose from, each choice still produces exactly two half-planes, so the class remains decision stumps

c) **Why not 3:** With 3 points, consider any ordering along the selected feature axis. The stump assigns one class to all points below the threshold and the other class to all points above it. This means the middle point (by feature value) always receives the same label as one of its neighbors — the labeling where the middle point differs from both neighbors cannot be achieved by any single threshold on any single feature. Therefore no set of 3 points in 2D can be shattered.

**General Insights:**
- VC dimension relates directly to model complexity
- Higher VC dimension means more flexible models
- But also requires more data for reliable generalization

## Related Concepts
- Shattering sets
- Model complexity
- Generalization bounds
- Sample complexity