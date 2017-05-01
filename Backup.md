## Overview
Before starting the programming guide, you may have finished the [Getting Started](https://github.com/intel-analytics/BigDL/wiki/Getting-Started). This section will introduce some usage of the main packages of BigDL. To construct pipelines to train neural networks, we need several components. In the beginning the data need to be loaded and go through some pre-processing steps locally or in distributed mode by Spark. The classes in [dataset](#dataset) package would take the functionalities. And the data flows in the neural network is in a format of tensors or tables of [tensors](#tensor). Neural Networks can be created by a sequence or graph of modules in the [nn](#nn) package including many useful modules(layers) and criterion(cost functions). In terms of optimization, [optimizers](#optimizer) in optim package can be used to train the neural networks with different optimisation algorithms. In this page, we introduce the usage of these main components, and at the end a simple example will be given.

- Useful Packages Introduction
  - [Tensor](#tensor)
  - [NN](#nn)
    - [Module](#module)
    - [Forward Pass](#forward-pass)
    - [Batching](#batching)
    - [Container Modules](#container-modules)
    - [Backward Pass](#backward-pass)
    - [Criterion](#criterion)
  - [DataSet](#dataset)
  - [Optimizer](#optimizer)

- Creating Models
  - [Setting Global Numeric Type](#setting-global-numeric-type)
  - [A Model Example](#a-model-example)


## Tensor
`Tensor` is the main data structure storing the data and flows forward and backward through the networks. If you want to use tensors, you need add code `import com.intel.analytics.bigdl.tensor.Tensor` first. 
Next let's go through some simple usage of tensors on interactive console by typing `scala -cp bigdl_0.1-0.1.0-SNAPSHOT-jar-with-dependencies.jar`. 

```scala
scala> import com.intel.analytics.bigdl.tensor.Tensor
import com.intel.analytics.bigdl.tensor.Tensor
```

You can create a tensor with given dimension sizes. For example, if you want to create a two-dimensional tensor with size 2 and 3 respectively, you can program as follows:

```scala
scala> val tensor = Tensor[Double](2, 3)
tensor: com.intel.analytics.bigdl.tensor.Tensor[Double] =
0.0     0.0     0.0
0.0     0.0     0.0
[com.intel.analytics.bigdl.tensor.DenseTensor of size 2x3]
```
where the `Double` means the numeric type of the elements in the tensor, which can also be declared as `Float`. To date, only double and float numeric type are supported.
 
You can fill the tensor with specific contents, such as fill all elements to 1

```scala
scala> tensor.fill(1)
res1: com.intel.analytics.bigdl.tensor.Tensor[Double] =
1.0     1.0     1.0
1.0     1.0     1.0
[com.intel.analytics.bigdl.tensor.DenseTensor of size 2x3]

scala> tensor
res2: com.intel.analytics.bigdl.tensor.Tensor[Double] =
1.0     1.0     1.0
1.0     1.0     1.0
[com.intel.analytics.bigdl.tensor.DenseTensor of size 2x3]
```

You may find that after the fill method was called, the contents of the tensor has been changed rather than returning a new tensor. There are also many other constructors to create tensors, for more details, please refer to [Tensor Page](https://github.com/intel-analytics/BigDL/tree/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/tensor).

The input type of a module typically is `Tensor`, but sometimes it can be `Table` of `Tensor`. Table is a data structure widely used in BigDL, defined in `package com.intel.analytics.bigdl.utils`. It contains key-value pairs. If the key is omitted, the default key will be the index of the elements. For the detailed methods of Table, please refer to [Table Documentation](). There is a syntax sugar to create a `Table` with `T()` constructor. 

For instance, you can create a table containing embedded float tensors as follows:

```scala
scala> import com.intel.analytics.bigdl.utils.T
import com.intel.analytics.bigdl.utils.T

scala> T(Tensor[Float](2,2), Tensor[Float](2,2))
res2: com.intel.analytics.bigdl.utils.Table =
 {
        2: 0.0  0.0
           0.0  0.0
           [com.intel.analytics.bigdl.tensor.DenseTensor of size 2x2]
        1: 0.0  0.0
           0.0  0.0
           [com.intel.analytics.bigdl.tensor.DenseTensor of size 2x2]
 }

```

Tensor as the main data structure in our neural network graph, it has many operations. If your development need to use some more tensor operations you do not know please refer to [Tensor Page](https://github.com/intel-analytics/BigDL/tree/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/tensor) 

## NN
NN is the abbreviation of neural networks, which is the most important concept in BigDL. It consists of two main parts, one is `Module` and the other one is `Criterion`. Modules can be used to created as the layer of the neural networks, and the criterion as the objective function to evaluate the networks. They are in the `com.intel.analytics.bigdl.nn` package. A simple example is given here.

### Module
We will use nn.Linear as our first example of a module.
```
f = Linear(inputSize, outputSize)
```
creates a module that computes the function f: **ℝ^{size_in} -> ℝ^{size_out)** defined by `f(x)= Wx + b`, where **W** is a `size_out * size_in` matrix as function's parameters, which `nn` will automatically initialize to something reasonable.

Numeric type declaration can be replaced by importing a tensor numeric, see [Setting Global Numeric Type](#setting-global-numeric-type).

We can create a linear module as follows:

```scala
scala> import com.intel.analytics.bigdl.numeric.NumericFloat // import global float tensor numeric type
import com.intel.analytics.bigdl.numeric.NumericFloat

scala> import com.intel.analytics.bigdl.nn._
import com.intel.analytics.bigdl.nn._

scala> val f = Linear(3,4) // create the module
mlp: com.intel.analytics.bigdl.nn.Linear[Float] = nn.Linear(3 -> 4)
```

If you see some warnings, you may need to set the environment variable introduced in [environment setting section](https://github.com/intel-analytics/BigDL/wiki/Build-Page#setting-environment-variables)

### Forward Pass
Users can calculate the output of a module by a forward pass of the input with calling `forward` method, as follows:

```scala
scala> import com.intel.analytics.bigdl.tensor.Tensor
import com.intel.analytics.bigdl.tensor.Tensor

scala> val input = Tensor(3).rand() // will input this into the module
input: com.intel.analytics.bigdl.tensor.Tensor[Float] =
0.81259125
0.47825485
0.7637864
[com.intel.analytics.bigdl.tensor.DenseTensor$mcF$sp of size 3]

// let's see what f's parameters were initialized to. ('nn' always inits to something reasonable)
scala> f.weight
res5: com.intel.analytics.bigdl.tensor.Tensor[Float] =
-0.008662592    0.543819        -0.028795477
-0.30469555     -0.3909278      -0.10871882
0.114964925     0.1411745       0.35646403
-0.16590376     -0.19962183     -0.18782845
[com.intel.analytics.bigdl.tensor.DenseTensor of size 4x3]

// to apply f to an input, print the output
scala> f.forward(input) 
res6: com.intel.analytics.bigdl.tensor.Tensor[Float] =
-0.33441877
-1.0523229
0.19579667
-0.43637234
[com.intel.analytics.bigdl.tensor.DenseTensor of size 4]
```

### Batching
Most modules allow batching of inputs along the first dimension. If your module expects inputs **x ∈ ℝ^{size}**, you can give it an input **x ∈ ℝ^{N * size}**, and it will apply itself to each x along the first dimension of **x**

```scala
scala> input.view(1,3).expand(Array(3, 3)) // let's batch calls to f
res7: com.intel.analytics.bigdl.tensor.Tensor[Float] =
0.81259125      0.47825485      0.7637864
0.81259125      0.47825485      0.7637864
0.81259125      0.47825485      0.7637864
[com.intel.analytics.bigdl.tensor.DenseTensor of size 3x3]

scala> f.forward(input)
res8: com.intel.analytics.bigdl.tensor.Tensor[Float] =
-0.33441877
-1.0523229
0.19579667
-0.43637234
[com.intel.analytics.bigdl.tensor.DenseTensor of size 4]
// whenever you can, you should batch; it'll be much faster
```

### Container Modules
Individual modules can be combined using **Container** modules to compute more complicated functions. For instance, the modules `g` and `f` can be composed to get `g(f())` using

```scala
nn.Sequential()
```

```scala
scala> val g = Sum()
g: com.intel.analytics.bigdl.nn.Sum[Float] = nn.Sum

scala> val mlp = Sequential().add(f).add(g)
mlp: com.intel.analytics.bigdl.nn.Sequential[Float] =
nn.Sequential {
  [input -> (1) -> (2) -> output]
  (1): nn.Linear(3 -> 4)
  (2): nn.Sum
}

scala> mlp.forward(input)
res9: com.intel.analytics.bigdl.nn.abstractnn.Activity =
-1.6273172
[com.intel.analytics.bigdl.tensor.DenseTensor of size 1]
```
where `g` is a sum layer of summing the output of `f` together. 

For more detailed modules and criterion, please look at the [NN page](https://github.com/intel-analytics/BigDL/tree/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/nn)

### Backward Pass
Suppose we have an function `h` that computes the **z** = h(**x**), and then whose output is passed to a loss function L(**z**). For a particular input **z ∈ ℝ^n** of `h`, the output is **z ∈ ℝ^m**. The whole function can be defined as:

      y = L(h(x))

By the chain rule, the gradient of `L` with respect to x is:

      ∂L/∂x = (∂L/∂z)^T * (∂z/∂x)

Each module in `nn` package knows how to compute the gradient of its output with respect its input -- ∂**z**/∂**x** implicitly.  ∂L/∂**x** can also be calculated given ∂L/∂**z**. By the same token, assume the module has some parameters such as ***θ***, ∂**z**/∂***θ*** can also be calculated implicitly, and ∂L/∂***θ*** given ∂L/∂**z**.

The terminology of the gradient of `nn` modules listed below:
* ∂L/∂**x** is called **gradInput** in nn, which means the gradient of the loss with respect to the input **x** of a module
* ∂L/∂**z** is called **gradOutput** in nn, which means the gradient of the loss with respect to the output(or the input of previous layer) of a module
* ∂L/∂***θ*** is called either **gradWeight** or **gradBias** in nn, which means the gradient of the loss with respect to either the weight or bias of a module

Given the **gradOuput**(gradInput of the last layer) ∂L/∂**z** , the **gradInput** ∂L/∂**x** will is calculated during the `backward` method of the module is called.

```scala
scala> val gradOutput = Tensor(1).rand() // randomly generate a gradInput of mlp -- dL/dz
gradOutput: com.intel.analytics.bigdl.tensor.Tensor[Float] =
0.45318696
[com.intel.analytics.bigdl.tensor.DenseTensor$mcF$sp of size 1]

// Let's compute the gradInput of mlp
// The 'forward' method must be called before calling backward, moreover the 
// provided input for backward must be same as the input of forward
scala> mlp.backward(input, gradOutput) 
res10: com.intel.analytics.bigdl.nn.abstractnn.Activity =
-0.16509464
0.04280074
0.014103759
[com.intel.analytics.bigdl.tensor.DenseTensor of size 3]
```

Besides gardInput ∂L/∂**x**, the `backward` also computes the grad **gradWeight** and/or **gradBias** ∂L/∂***θ***. Simultaneously the gradients with respect the weight and bias are accumulated on **gradWeight** and **gradBias** respectively.

### Criterion
Objective functions / cost functions corresponds to the `Criterion` in BigDL. It also has `output` and `gradInput` as core member, and forward and backward methods. The difference is that the forward method has two parameters, the first one is **input** and the other one is **target*, which corresponds to prediction/score and labels/true score respectively. 

```scala
scala> val mse = MSECriterion() // mean square error lost, usually used for regression loss
mse: com.intel.analytics.bigdl.nn.MSECriterion[Float] = com.intel.analytics.bigdl.nn.MSECriterion@0

scala> val target = Tensor(3).rand() // create a target tensor randomly
target: com.intel.analytics.bigdl.tensor.Tensor[Float] =
0.33631626
0.2535103
0.94784033
[com.intel.analytics.bigdl.tensor.DenseTensor$mcF$sp of size 3]

scala> val prediction = Tensor(3).rand() // create a predicted tensor randomly
prediction: com.intel.analytics.bigdl.tensor.Tensor[Float] =
0.91918194
0.6019384
0.38315287
[com.intel.analytics.bigdl.tensor.DenseTensor$mcF$sp of size 3]

scala> mse.forward(prediction, target) // use mse to get the loss, returns 1/n sum_i (yhat_i - t_i)^2
res11: Float = 0.2600022

```
If you do not want to get the average over the size which means remove the 1/n factor, the sizeAverage parameter of the criterion can be set to false.
```scala
scala> mse.sizeAverage = false
mse.sizeAverage: Boolean = false

scala> mse.forward(prediction, target)
res13: Float = 0.7800066
```

## DataSet
DataSet is useful when you want to load real data from a folder or do some transformation to the data, which located in `package com.intel.analytics.bigdl.dataset`. Next, we will see an example that shows how to load images and do some transformations. Assume you have an *img* folder, which contains two sub-folders, one is named cat, and the other one is named the dog. The two folders contain images which belong to the corresponding categories. If you want to load the images to tensors with corresponding labels, you can do something as follows:

First import the useful packages:
```scala
scala> import java.nio.file.Paths
import java.nio.file.Paths

scala> import com.intel.analytics.bigdl.dataset.DataSet
import com.intel.analytics.bigdl.dataset.DataSet
```

Next can use `DataSet` object to load images in the *img* folder to `LocalDataSet`.
```scala
scala> val ds = DataSet.ImageFolder.paths(Paths.get("img"))
Start to read directories img
Find class cat -> 1
Find class dog -> 2
ds: com.intel.analytics.bigdl.dataset.LocalDataSet[com.intel.analytics.bigdl.dataset.image.LabeledImageLocalPath] = com.intel.analytics.bigdl.dataset.LocalArrayDataSet@343f4d3d
```

As the output of console, the images in the *cat* folder were given label `1`, and the images in the *dog* folder were given the label `2`. The images in the sub-folders will be given the labels according to the alphabetical order of names of the folders. For instance, the 'cat' > 'dog' in alphabetical order, so the image in *cat* folder were given `1`.

Then you may want to transform the `LabeledImageLocalPath` to a Tensor with labels which is defined as a `Bath` class. During that process, some other processing methods maybe needed. We use `Transformers` to do these processes, which can be linked with `->` operators. Assume we need a pipeline which load the images in the path and horizontally flip the input images, finally to a `Batch`(A pair of a Tensor with a Label). This proposal can be achieved as follows:

```scala
scala> import com.intel.analytics.bigdl.dataset.image._
import com.intel.analytics.bigdl.dataset.image._

scala> val pipeline = (LocalImgReader(RGBImage.NO_SCALE)
     |         -> HFlip()
     |         -> RGBImgCropper(10,10)
     |         -> RGBImgToBatch(1))
pipeline: com.intel.analytics.bigdl.dataset.Transformer[com.intel.analytics.bigdl.dataset.image.LabeledImageLocalPath,com.intel.analytics.bigdl.dataset.Batch[Float]] = com.intel.analytics.bigdl.dataset.ChainedTransformer@7a791e8b
```

Dataset and Transformer pipeline can be linked, as follows:
```scala
val labledData = (ds -> pipeline).data(looped = false)
```

Where false means the transformer will not iterate infinitely. The type of `labeledImage` is an `Iterator[Batch[Float]]` which means that it is an iterator of `Batch`es which containing a pair of tensor and label in float numeric form.

The label of the first image can be obtained by: 
```scala
val result = labledData.next().labels
```

The data in tensor format of the first image can be obtained by: 
```scala
val result = labledData.next().data
```
For more details, see [DataSet Page](https://github.com/intel-analytics/BigDL/tree/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/dataset).

## Optimizer
BigDL allows user to train the data set automatically locally or in distributed mode on Spark. In order to train data set conveniently, an important component `optimizer`s are provided, which are in `package com.intel.analytics.bigdl.optim`. The user need to pass the model, dataset and criterion to the optimizer and then set some training configuration.

```scala
scala> import com.intel.analytics.bigdl.optim._
import com.intel.analytics.bigdl.optim._

scala> val optimizer = new LocalOptimizer(
     |       model = Sequential()
     |         .add(Select(2, 1))  // Select the 1 layer of image, which is the 1 index in second dimension
     |         .add(Select(2, 1))  // Select the 1 row of the layer, which is the 1 index in second dimension
     |         .add(Linear(10, 10))
     |         .add(SoftMax()),
     |       dataset = ds -> pipeline, // the ds and pipeline are defined in the DataSet section
     |       criterion = ClassNLLCriterion[Float]())
```

We can set some configuration for optimizers, such as learning rate, optimization methods, when to end and so on. For more configuration settings, please refer to the [Optimizer Page](https://github.com/intel-analytics/BigDL/tree/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/optim)

```scala
scala> (optimizer
     |       .setState(T("learningRate" -> 0.01)) // set learning rate
     |       .setOptimMethod(new Adagrad[Float]())) // set optimization methods, default is SGD(stochastic gradient descendent)
```

To run the optimizer, just call the optimize() function as follows:
```scala
val result = optimizer.optimize()
```

For more details, see [Optimizer Page](https://github.com/intel-analytics/BigDL/tree/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/optim)

## Setting Global Numeric Type
We have shown that we can declare a numeric type with explicit type declaration.
For example, We can create a tensor with `Double` numeric type, which means the elements in the tensor are double numbers, by `val tensor = Tensor[Double]()`. We can also declare a module which pass double tensors by `val m = Linear[Double]()`. 

Instead, we can declare a global numeric type for a file by adding code `import com.intel.analytics.bigdl.numeric.NumericDouble` or `import com.intel.analytics.bigdl.numeric.NumericFloat` to define the global double or float numeric type. Then the imported numeric type will be assigned to all the objects implicitly, which means we can create a tensor by `val tensor = Tensor()` and a module by `val m = Linear()`.

## A Model Example 
In a module file, we expect the user import `com.intel.analytics.bigdl._` at the top of the file to make some implicit magic works.

In this section, LeNet will be as an example to show how to create and train a module. LetNet can programed with BigDL as follows:

```scala
import com.intel.analytics.bigdl._
import com.intel.analytics.bigdl.numeric.NumericFloat
import com.intel.analytics.bigdl.nn._

object LeNet5 {
  def apply(classNum: Int): Module[Float] = {
    val model = Sequential()
    model.add(Reshape(Array(1, 28, 28)))
      .add(SpatialConvolution(1, 6, 5, 5))
      .add(Tanh())
      .add(SpatialMaxPooling(2, 2, 2, 2))
      .add(Tanh())
      .add(SpatialConvolution(6, 12, 5, 5))
      .add(SpatialMaxPooling(2, 2, 2, 2))
      .add(Reshape(Array(12 * 4 * 4)))
      .add(Linear(12 * 4 * 4, 100))
      .add(Tanh())
      .add(Linear(100, classNum))
      .add(LogSoftMax())
  }
}
```

In order to train a model, the data set should be loaded first. As presented before, we `DataSet` to load the data and transformers to transform the data into the format we want. 

 
```scala
// get the path of data
val trainData = Paths.get(param.folder, "/train-images.idx3-ubyte")
val trainLabel = Paths.get(param.folder, "/train-labels.idx1-ubyte")
val validationData = Paths.get(param.folder, "/t10k-images.idx3-ubyte")
val validationLabel = Paths.get(param.folder, "/t10k-labels.idx1-ubyte")

// load the data and transform them to Image
val trainSet = (DataSet.array(load(trainData, trainLabel))
          -> SampleToGreyImg(28, 28))
val validationSet = (DataSet.array(load(validationData, validationLabel))
          -> SampleToGreyImg(28, 28))
```
where the `load` function is designed for the specific *MINIST* data set, which can be found in object `com.intel.analytics.bigdl.models.lenet.Utils`.

Next we need to create the model and set the learning rate

```scala
val model = LeNet5(classNum = 10) // create the LeNet5 model and set class number to 10
val state = T("learningRate" -> param.learningRate) // set the learning rate
```

An optimizer is used to train the data set automatically locally or in distributed mode on Spark.

```scala
      Engine.setCoreNumber(param.coreNumber) // set the core number used to train the model

      // create an optimizer to train the model
      val optimizer = new LocalOptimizer(
        model = model,
        // train set need to be transformed to the specific tensor format we need by transformers
        dataset = (trainSet
          -> GreyImgNormalizer(trainSet) // normalize the grey image
          -> GreyImgToBatch(param.batchSize)), // image to (tensors, labels)
        criterion = ClassNLLCriterion[Float]())

     // set some configurations for optimizer 
     optimizer
        // set validation set
        .setValidation(
          trigger = Trigger.everyEpoch,  // validation triggered once for each epoch
          // validation set need to be transformed to the specific tensor format we need by transformers
          dataset = (validationSet 
            -> GreyImgNormalizer(validationSet)
            -> GreyImgToBatch(param.batchSize)),
          vMethods = Array(new Top1Accuracy))
        // set state which means some training parameters and configuration such as learning rate
        .setState(state) 
        .setEndWhen(Trigger.maxEpoch(param.maxEpoch)) // the training stops when it is up ot the maxEpoch
        .optimize()
```
To see the complete, please refer to `package com.intel.analytics.bigdl.models.lenet`.