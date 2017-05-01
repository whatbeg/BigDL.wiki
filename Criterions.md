### Classification Criterions:
* [`BCECriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/BCECriterion.scala) binary cross-entropy for Sigmoid (two-class version of ClassNLLCriterion);
* [`ClassNLLCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/ClassNLLCriterion.scala) negative log-likelihood for LogSoftMax (multi-class);
* [`CrossEntropyCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/CrossEntropyCriterion.scala) combines LogSoftMax and ClassNLLCriterion;
* [`ClassSimplexCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/ClassSimplexCriterion.scala) A simplex embedding criterion for classification.
* [`MarginCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/MarginCriterion.scala) two class margin-based loss;
* [`SoftMarginCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/SoftMarginCriterion.scala) two class softmargin-based loss;
* [`MultiLabelMarginCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/MultiLabelMarginCriterion.scala) multi-class multi-classification margin-based loss;
* [`MultiLabelSoftMarginCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/MultiLabelSoftMarginCriterion.scala) multi-class multi-classification loss based on binary cross-entropy;
* [`MultiMarginCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/MultiMarginCriterion.scala) multi-class margin-based loss;

### Regression Criterions:
* [`AbsCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/AbsCriterion.scala) measures the mean absolute value of the element-wise difference between input;
* [`SmoothL1Criterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/SmoothL1Criterion.scala) a smooth version of the AbsCriterion;
* [`SmoothL1CriterionWithWeights`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/SmoothL1CriterionWithWeights.scala) SmoothL1Criterion with weights
* [`MSECriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/L1HingeEmbeddingCriterion.scala) mean square error (a classic);
* [`DistKLDivCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/DistKLDivCriterion.scala) Kullback–Leibler divergence (for fitting continuous probability distributions);

### Embedding criterions (measuring whether two inputs are similar or dissimilar):
* [`HingeEmbeddingCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/DistKLDivCriterion.scala) takes a distance as input;
* [`L1HingeEmbeddingCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/L1HingeEmbeddingCriterion.scala) L1 distance between two inputs;
* [`CosineEmbeddingCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/CosineEmbeddingCriterion.scala) cosine distance between two inputs;

### Miscelaneus criterions:
* [`MultiCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/MultiCriterion.scala) a weighted sum of other criterions each applied to the same input and target;
* [`ParallelCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/ParallelCriterion.scala) a weighted sum of other criterions each applied to a different input and target;
* [`MarginRankingCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/MarginRankingCriterion.scala) ranks two inputs;
* [`CriterionTable`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/CriterionTable.scala) accept a table of inputs.
* [`SoftmaxWithCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/SoftmaxWithCriterion.scala) combines Softmax and MultinomialLogisticLoss. 
* [`TimeDistributedCriterion`](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn/TimeDistributedCriterion.scala) apply supplied criterion to every temporal slice of an input


