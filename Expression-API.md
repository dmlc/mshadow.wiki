Expression is the key concept in mshadow, a common operation of mshadow is ```tensor = some code to construct expression```, for example
```c++
weight =  - eta * ( grad + lambda * weight ); 
```
The right side ```- eta * ( grad + lambda * weight )``` construct the following (conceptually) data structure
```
BinaryOp<mul>( -eta, BinaryOp<plus>( grad, BinaryOp<mul>( lambda, weight) ) )
```
The actual execution happens when the expression is assigned to weight, so the execution is *lazy*

### Binary Operators
### Unary Operators