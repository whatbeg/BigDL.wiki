## Overview
We support below optimization methods in BigDL. Use below links to jump to the section you're interested. 
* [Adadelta](#adadelta)
* [Adgrad](#adgrad)
* [Adam](#adam)
* [Adamax](#adamax) 
* [L-BFGS](#l-bfgs) 
* [RMSprop](#rmsprop) 
* [SGD](#sgd) 

## Adadelta
Adadelta optimizer. [Code](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/optim/Adadelta.scala) 
.
### Arguments
   * `learningRate`: initial learning rate
   * `learningRateDecay`: learning rate decay
   * `decayRate`: decayRate, also called interpolation parameter rho
   * `Epsilon`: for numerical stability
### Reference 
   * [ADADELTA: An Adaptive Learning Rate Method](http://arxiv.org/abs/1212.5701)
## Adgrad
Adagrad Optimizer. [Code](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/optim/Adagrad.scala) 
### Arguments
   * `learningRate`: initial learning rate
   * `learningRateDecay`: learning rate decay
   * `weightDecay`: weight decay
### Reference 
   * [Adaptive Subgradient Methods for Online Learning and Stochastic Optimization](http://jmlr.org/papers/v12/duchi11a.html)
## Adam
Adam Optimizer. [Code](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/optim/Adam.scala) 
### Arguments
   * `learningRate`: initial learning rate
   * `learningRateDecay`: learning rate decay
   * `beta1`: first moment coefficient
   * `beta2`: second moment coefficient
   * `Epsilon`: for numerical stability
### Reference
 * [Adam: a Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
## Adamax 
 Adamax optimizer from Adam paper's Section 7. It is a variant of Adam based on the infinity norm. [Code](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/optim/Adamax.scala)
### Arguments
   * `learningRate`: learning rate
   * `beta1`: first moment coefficient
   * `beta2`: second moment coefficient
   * `Epsilon`: for numerical stability
### Reference
* [Adam: a Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)
## L-BFGS
L-BFGS Optimizer. [Code](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/optim/LBFGS.scala)
### Arguments
   * `maxIter`: Maximum number of iterations allowed
   * `maxEval`: Maximum number of function evaluations
   * `tolFun`: Termination tolerance on the first-order optimality
   * `tolX`: Termination tol on progress in terms of func/param changes
   * `lineSearch`: A line search function
   * `learningRate`: If no line search provided, then a fixed step size is used
## RMSprop
RMSprop optimizer. This optimizer is usually a good choice for recurrent neural networks. [Code](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/optim/RMSprop.scala) 
### Arguments
  * `learningRate`: initial learning rate 
  * `learningRateDecay`: learning rate decay coefficient
  * `decayRate`: decay rate, also called rho
  * `Epsilon`: for numerical stability

### Reference: 
* [rmsprop: Divide the gradient by a running average of its recent magnitude ](http://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf)
## SGD
Stochastic gradient descent optimizer. [Code](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/optim/SGD.scala)
### Arguments
#### Control the Learning rate
By default, the learning rate can be controlled using below configurations
   * `learningRate`: initial learning rate 
   * `learningRateDecay`: learning rate decay coefficient

The actual learning rate is calculated using below formula (iteration starts from 1): 
```scala
learningRate / (1 + (iter-1) * learningRateDecay)
```
If the default policy above does not fit your needs, you could also specify a learning rate schedule 
   * `learningRateSchedule`: the learning rate schedule

Set a learningRateSchedule like below:
```scala
optimizer.setState(
  T(
    //...
    "learningRateSchedule" -> SGD.EpochStep(25, 0.5)
  )
)
```
If you set a learningRateSchedule, the new policy will take over the settings of learning rates. In this case, `learningRate` and `learningRateDecay` may not be part of the actual learning rate calculation or may be interpreted differently (though in many policy implementations `learningRate` is still interpreted as initial learning rate, while `learningRateDecay` is rarely used). Each policy has a different way of calculating the actual learning rate. You need to refer to the API docs of each learningRateSchedule ([code](https://github.com/intel-analytics/BigDL/blob/master/spark/dl/src/main/scala/com/intel/analytics/bigdl/optim/SGD.scala)) and see how actual learning rate is calculated. Supported learning rate schedules are as below. 
   * `SGD.Default`
   * `SGD.EpochSchedule`
   * `SGD.EpochStep`
   * `SGD.EpochDecay`
   * `SGD.MultiStep`
   * `SGD.Poly`
   * `SGD.Step`
   
#### Control weight decay
   * `weightDecay`: weight decay
#### Control momentum
   * `momentum`: momentum
   * `dampening`: dampening for momentum
   * `nesterov`: enables Nesterov momentum

