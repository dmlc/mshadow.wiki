Expression is the key concept in mshadow, a common operation of mshadow is ```tensor = some code to construct expression```, for example
```c++
weight =  - eta * ( grad + lambda * weight ); 
```
The right side ```- eta * ( grad + lambda * weight )``` construct the following (conceptually) data structure
```
BinaryOp<mul>( -eta, BinaryOp<plus>( grad, BinaryOp<mul>( lambda, weight ) ) )
```
The actual execution happens when the expression is assigned to weight, so the execution is *lazy*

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
List of expressions:
* [reshape](#reshape), reshapes a tensor to another shape, number of content must be same
* [broadcast<?>](#broadcast), replicate a 1 dimension tensor in certain dimension
* [repmat](#repmat), special case of broadcast<0>, repeat 1d tensor over rows

======
##### reshape  
* ```reshape( src, oshape )```
* reshapes a tensor to another shape, total number of elements must be same
* parameters:
  - src: ```Tensor<xpu,dim>```, input data
  - oshape: ```Shape<dim>```, target shape
```c++
void ExampleReshape( void ){
    Tensor<cpu,2> dst = NewTensor<cpu>( Shape2(4,5) );
    Tensor<cpu,1> src = NewTensor<cpu>( Shape1(20), 1.0f ); 
    dst = reshape( src, dst.shape );
    ...
}
```
======

##### broadcast
* ```broadcast<dimcast>( src, shape )```
* replicate a 1 dimension tensor certain dimension, specified by template parameter dimcast
* parameters:
  - src: ```Tensor<xpu,1>```, input 1 dimensional tensor
  - shape: ```Shape<dimdst>```, output shape
```c++
void ExampleBroadcast( void ){
    Tensor<cpu,1> dst= NewTensor<cpu>( Shape2(2,3) );
    Tensor<cpu,1> src = NewTensor<cpu>( Shape1(2), 1.0f );
    src[0] = 2.0f; src[1] = 1.0f;
    dst = broadcast<1>( src, dst.shape );
    // dst[0][0] = 2, dst[0][1] = 2; dst[1][0]=1, dst[1][1] = 1
    ...
}
```
======
##### repmat
* ```repmat( src, nrows ) ````
* special case of broadcast<0>, repeat 1d tensor over rows
* input parameters:
  - src: ```Tensor<xpu,1>```, input vector
  - nrows: ```int```, number of rows in target
```c++
void ExampleRepmat( void ){
    Tensor<cpu,1> dst= NewTensor<cpu>( Shape2(3,2) );
    Tensor<cpu,1> src = NewTensor<cpu>( Shape1(2), 1.0f );
    src[0] = 2.0f; src[1] = 1.0f;
    dst = repmat<1>( src, 3 );
    // dst[0][0] = 2, dst[0][1] = 1; dst[1][0]=2, dst[1][1] = 1
    ...
}
```