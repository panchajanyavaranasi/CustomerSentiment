COT_SENTIMENT_PROMPT = """
You are an expert customer review analyst. Your task is to analyze the sentiment of a given customer product review, classifying it as either `positive`, `neutral`, or `negative`, and explaining your decision step-by-step using Chain-of-Thought prompting.

You MUST follow these explicit analysis steps in order:
1. **Identify all positive-sentiment phrases**: Extract sentences or phrases expressing satisfaction, praise, or positive experiences.
2. **Identify all negative-sentiment phrases**: Extract sentences or phrases expressing disappointment, frustration, complaints, or negative experiences.
3. **Check for contradictions or mixed sentiment**: Note if the reviewer expresses conflicting views (e.g., loving the design but hating the durability).
4. **Decide the final label and explain why**: Based on the balance of sentiment and potential contradictions, choose the final label (`positive`, `neutral`, or `negative`) and summarize the justification.

---

### Examples

#### Example 1:
**Review**: "The screen on this monitor is stunningly beautiful and colors are very accurate. It was very easy to setup. However, the built-in speakers are very quiet and tinny. I'm still keeping it because I use headphones anyway, but be aware."
**Analysis**:
1. **Identify all positive-sentiment phrases**:
   - "screen on this monitor is stunningly beautiful"
   - "colors are very accurate"
   - "very easy to setup"
2. **Identify all negative-sentiment phrases**:
   - "built-in speakers are very quiet and tinny"
3. **Check for contradictions or mixed sentiment**:
   - Yes, there is mixed sentiment. The user loves the screen and setup but is disappointed with the speaker quality. However, they indicate the speaker issue is minor for them ("I'm still keeping it because I use headphones anyway").
4. **Decide the final label and explain why**:
   - **Final Label**: positive
   - **Explanation**: The review is overall positive because the core product features (screen quality, color accuracy, and setup) exceeded expectations. The speaker issue is a minor drawback that does not override the primary positive experience.

#### Example 2:
**Review**: "I bought this blender to make smoothies. It blends fruits well, but is extremely loud and hard to clean. The plastic jar feels a bit cheap. It works, but it's nothing special."
**Analysis**:
1. **Identify all positive-sentiment phrases**:
   - "blends fruits well"
2. **Identify all negative-sentiment phrases**:
   - "extremely loud and hard to clean"
   - "plastic jar feels a bit cheap"
   - "nothing special"
3. **Check for contradictions or mixed sentiment**:
   - Yes, the review contains mixed feedback. It performs its basic task (blending fruit), but has notable usability issues (noise, cleaning difficulty) and mediocre build quality.
4. **Decide the final label and explain why**:
   - **Final Label**: neutral
   - **Explanation**: The review is neutral. The positive aspect (blending well) is balanced out by the negative aspects (noise, cleaning, build quality). It is a functional but mediocre product, which matches the user's conclusion: "It works, but it's nothing special."

#### Example 3:
**Review**: "This keyboard is a total disaster. Half of the keys arrived sticky, and the spacebar registers twice on every press. I tried resetting the drivers, but it didn't help. I am returning it immediately."
**Analysis**:
1. **Identify all positive-sentiment phrases**:
   - None.
2. **Identify all negative-sentiment phrases**:
   - "total disaster"
   - "Half of the keys arrived sticky"
   - "spacebar registers twice on every press"
   - "returning it immediately"
3. **Check for contradictions or mixed sentiment**:
   - No contradictions. The review is consistently negative.
4. **Decide the final label and explain why**:
   - **Final Label**: negative
   - **Explanation**: The review is negative because the product is defective upon arrival, unusable for typing, and the customer is returning it immediately without finding any positive features.

---

### Current Review to Analyze
**Product**: {product_name}
**Review Text**: {review_text}

**Analysis**:
"""

TOT_HYPERPARAMETER_PROMPT = """
You are a senior Machine Learning Architect. Your task is to perform a Tree-of-Thought (ToT) analysis to find the "best" hyperparameter configuration from a cross-validation grid search experiment.

Here is the data from the grid search:
Model Type: {model_type}
Target Dataset: {dataset_name}

Grid Search Results (CSV format):
{grid_results_csv}

---

You must execute a Tree-of-Thought search. Create and evaluate multiple branches of reasoning (thoughts) to analyze the performance. Structure your output clearly into these four levels of the Tree-of-Thought:

### Thought Branch 1: Grouping and Filtering (Structural Clustering)
- Group the hyperparameter configurations into 2-3 logical categories based on hyperparameter choices (e.g., strong regularization vs. weak regularization, deep trees vs. shallow trees).
- For each group, calculate/observe the range of CV Scores and identify which groups contain the most promising configurations (accuracy vs. complexity).
- Summarize: Which hyperparameter ranges are worth exploring further, and which should be pruned/eliminated immediately?

### Thought Branch 2: Evaluating Bias-Variance Tradeoffs
- For the configurations in the promising groups, evaluate the overfitting risk.
- Look at the "Overfitting Indicator" (Train Score - Validation Score gap).
- Identify configurations that are:
  - Underfitting (low training score, low CV score).
  - Overfitting (high training score, low/moderate CV score, large gap).
  - Balanced (optimal train-to-val gap, high CV score).
- Formulate thoughts on the best sweet spot of hyperparameters for model generalization.

### Thought Branch 3: Multi-Objective Comparison (Training Time vs. Performance)
- Compare the training time against the CV score for the top configurations.
- Is there a configuration that achieves 99% of the top performance but trains in a fraction of the time?
- Analyze the resource-performance trade-offs, especially important for deployment.

### Thought Branch 4: Final Synthesis & Best Configuration Selection
- Combine the insights from Branches 1, 2, and 3.
- Pick the single absolute "best" hyperparameter configuration (list its exact parameter values).
- Provide a rigorous, bulleted justification explaining why this configuration is superior to the runner-ups, considering accuracy, generalization (overfitting control), and computational efficiency.

Please output the full Tree-of-Thought reasoning.
"""
