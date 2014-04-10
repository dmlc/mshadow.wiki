This page explains how mshadow works. The main trick behind mshadow is called Expression Template, we will explain how this technique is used in mshadow, and how it will affect the performance of compiled code. Expression template is the major trick behind the C++ matrix libraries such as Eigen, GSL.

##### How to write efficient C++/C update rule for machine learning
Before we start, let us think of the question above. Assume we want to write down the update rule
```
weight =  - eta * ( grad + lambda * weight )
```
When you choose C++ as your programming language, I guess the major concern is efficiency. There is one principle that is important and used in most C/C++ programs:
* Pre-allocate necessary memory, **no temporal memory allocation** during running.


#####