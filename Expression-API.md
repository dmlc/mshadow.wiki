Expression is the key concept in mshadow, a common operation of mshadow is ```tensor = some code to construct expression```, for example
```c++
weight =  - eta * ( grad + lambda * weight ); 
```
The right side ```- eta * ( grad + lambda * weight )``` construct the following (conceptually) data structure
```
BinaryOp<mul>( -eta, BinaryOp<plus>( grad, BinaryOp<mul>( lambda, weight ) ) )
```
The actual execution happens when the expression is assigned to weight, so the execution is *lazy*

List of expressions:
* [binary operators](#Element-wise Operations): +,-,* /

* [reshape](#wiki-reshape)
### Element-wise Operations
The basic binary operators are overloaded for expressions, so we can write 
```c++
weight = (-eta) * ( grad + lambda * weight ); 
```
We can also use customized binary operators, and unary operators:
```c++
struct maximum{
     MSHADOW_XINLINE static real_t Map(real_t a, real_t b) {
         return a > b ? a : b;
     }
};
template<typename xpu>
void ExampleMaximum( Tensor<xpu,2> out, const Tensor<xpu,2> &A,  const Tensor<xpu,2> &B ){
    out= 10.0f * F<maximum>( A+1.0f, B ); 
}
struct sigmoid{
     MSHADOW_XINLINE static real_t Map(real_t a) {
         return 1.0f/(1.0f+expf(-a));
     }
};
template<typename xpu>
void ExampleSigmoid( Tensor<xpu,2> out, const Tensor<xpu,2> &in ){ 
    out = F<sigmoid>( in * 2.0f ) + 1.0f;
}
```
### Matrix Multiplications
Matrix multiplications are supported by following syntax, with things brackets [] are optional
```
dst <op> [scale*] dot( lhs [.T()] , rhs [.T()] ), op can be =,+=,-=
```
Example:
```c++
template<typename xpu>
void Backprop( Tensor<xpu,2> gradin, const Tensor<xpu,2> &gradout, const Tensor<xpu,2> &netweight ){ 
    gradin = 2.0 * dot( gradout, netweight.T() );
}
```
### Other Extensions


<a name="remove" href="Expression-API#wiki-reshape">#</a> reshape

<a name="remove" href="Expression-API#wiki-reshape">#</a> broadcast
